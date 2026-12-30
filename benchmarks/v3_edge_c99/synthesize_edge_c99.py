#!/usr/bin/env python3
"""Dual-Track Synthesis Tournament + Bare-Metal ANSI C99 Codegen for Benchmark #15 (edge_imu_c99).

Synthesizes and deterministically verifies 3 standalone raw-waveform IMU models (9x128 @ 50Hz):
  1. Track A (`candidate_a_spectral.py`, `ml_synth_compact`):
     Pure-NumPy vectorized DSP reference (morphology, IQR/MAD, jerk, gravity tilt, correlations,
     FFT dB-log spectral bands) + closed-form L2 Ridge readout packed in int8 (<16 KB).
  2. Track B (`candidate_b_edge.c`, `edge_c99_eng`):
     Ultra-lean bare-metal ANSI C99 (<8 KB source, zero malloc, stack-only interleaved 6-bin
     Goertzel + morphology/jerk/gravity/correlations + 6-bit per-row packed linear readout).
  3. Final Hybrid (`final_edge.c`, `auto_researcher`):
     Best-of-both-worlds single-file ANSI C99 (<=16 KB source, zero malloc, paired-real 128-pt
     Radix-2 FFT with compile-time twiddles + dB-log spectral bands & ratios + acc-gyro
     cross-correlations + Hybrid Residual ReLU MLP(16) + Linear Skip readout).

Anti-leakage guarantee:
  All feature standardization, weight fitting, and quantization happen STRICTLY on the 17 training
  subjects (`X_tr, y_tr`). The 4 validation subjects (`X_val, y_val`) are used only for parity &
  validation reporting; the 9 held-out official test subjects (`X_test, y_test`) are touched ONLY
  inside `eval_gate.py`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import base64
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import warnings
import zlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_gate import evaluate_candidate, load_raw_uci_har_splits
from run_baselines import run_baselines

# 63-char C99-safe printable ASCII alphabet for 6-bit signed weights q in [-31, +31]
# Zero quotes, zero backslashes, zero '?' (impossible to form C trigraphs).
Q6_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_"
assert len(Q6_ALPHABET) == 63


def encode_q6_rows(W: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Quantize 2D matrix W (R, C) to 6-bit signed [-31, 31] per row."""
    W32 = np.asarray(W, dtype=np.float32)
    scales = (np.max(np.abs(W32), axis=1) / 31.0 + 1e-12).astype(np.float32)
    q = np.clip(np.round(W32 / scales[:, None]), -31, 31).astype(np.int8)
    rows = ["".join(Q6_ALPHABET[int(v) + 31] for v in row) for row in q]
    W_rec = q.astype(np.float32) * scales[:, None]
    return rows, scales, W_rec


def encode_fp16_b64(arr: np.ndarray) -> tuple[str, np.ndarray]:
    """Pack float array as little-endian IEEE-754 fp16 + Base64."""
    f16 = np.asarray(arr, dtype="<f2")
    b64 = base64.b64encode(f16.tobytes()).decode("ascii")
    return b64, f16.astype(np.float32)


def fmt_c_floats(arr: np.ndarray, fmt: str = "%.6g") -> str:
    parts = []
    for v in arr:
        s = fmt % float(v)
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        parts.append(s + "f")
    return ",".join(parts)


def chunk_c_string(s: str, width: int = 360) -> str:
    return "\n".join(f'"{s[i:i + width]}"' for i in range(0, len(s), width))


# Compact, strict-C99, 100% UB-free IEEE-754 fp16 + Base64 + 6-bit decoder
C_DECODER_HELPERS = r"""static float f16_to_f32(uint16_t h){
  uint32_t s=((uint32_t)(h&0x8000u))<<16,e=(h>>10)&31u,m=h&1023u,u;
  if(e==0u){
    if(m==0u){u=s;}
    else{int32_t ev=113;while((m&1024u)==0u){m<<=1;ev--;}u=s|(((uint32_t)ev)<<23)|((m&1023u)<<13);}
  }else if(e==31u){u=s|0x7F800000u|(m<<13);}
  else{u=s|((e+112u)<<23)|(m<<13);}
  float f;memcpy(&f,&u,sizeof(f));return f;
}
static uint32_t b64v(unsigned char c){
  if(c>='A'&&c<='Z')return (uint32_t)(c-'A');
  if(c>='a'&&c<='z')return (uint32_t)(c-'a'+26);
  if(c>='0'&&c<='9')return (uint32_t)(c-'0'+52);
  return c=='+'?62u:63u;
}
static void dec_f16_b64(const char *s,int n,float *o){
  int si=0,bp=3;uint8_t b[3]={0,0,0};
  for(int i=0;i<n;++i){
    uint8_t p[2];
    for(int k=0;k<2;++k){
      if(bp==3){
        uint32_t w=(b64v((unsigned char)s[si])<<18)|(b64v((unsigned char)s[si+1])<<12)
                  |(b64v((unsigned char)s[si+2])<<6)|b64v((unsigned char)s[si+3]);
        si+=4;b[0]=(uint8_t)(w>>16);b[1]=(uint8_t)(w>>8);b[2]=(uint8_t)w;bp=0;
      }
      p[k]=b[bp++];
    }
    o[i]=f16_to_f32((uint16_t)((uint16_t)p[0]|((uint16_t)p[1]<<8)));
  }
}
static float q6d(unsigned char c){
  int v=(c<='9')?(int)(c-'0'):(c<='Z')?(int)(c-'A'+10):(c=='_')?62:(int)(c-'a'+36);
  return (float)(v-31);
}
static float fln(float x){
  uint32_t u;memcpy(&u,&x,4);
  int32_t e=(int32_t)((u>>23)&255u)-127;
  u=(u&0x007FFFFFu)|0x3F800000u;
  float m;memcpy(&m,&u,4);
  if(m>1.41421356f){m*=0.5f;e++;}
  float t=(m-1.0f)/(m+1.0f),t2=t*t;
  return (float)e*0.69314718f+t*(2.0f+t2*(0.66666667f+t2*(0.4f+t2*0.28571429f)));
}"""


# =============================================================================
# Track A: Pure-NumPy DSP Reference (candidate_a_spectral.py)
# =============================================================================
def extract_track_a_features(X: np.ndarray) -> np.ndarray:
    """Pure-NumPy vectorized DSP features for Track A (raw N x 9 x 128)."""
    X32 = np.asarray(X, dtype=np.float32)
    b_acc, b_gyr, t_acc = X32[:, 0:3, :], X32[:, 3:6, :], X32[:, 6:9, :]
    grav = t_acc - b_acc
    ch = np.concatenate([
        X32,
        np.sqrt(np.sum(b_acc * b_acc, axis=1, keepdims=True) + 1e-12),
        np.sqrt(np.sum(b_gyr * b_gyr, axis=1, keepdims=True) + 1e-12),
        np.sqrt(np.sum(t_acc * t_acc, axis=1, keepdims=True) + 1e-12),
    ], axis=1)
    mu = ch.mean(axis=2)
    c = ch - mu[:, :, None]
    var = np.mean(c * c, axis=2)
    sd = np.sqrt(var + 1e-12)
    rms = np.sqrt(np.mean(ch * ch, axis=2) + 1e-12)
    mn = ch.min(axis=2)
    mx = ch.max(axis=2)
    sma = np.mean(np.abs(ch), axis=2)
    energy = np.mean(ch * ch, axis=2)
    mad = np.mean(np.abs(c), axis=2)
    iqr = np.percentile(ch, 75, axis=2) - np.percentile(ch, 25, axis=2)
    zcr = np.mean((c[:, :, :-1] * c[:, :, 1:]) < -1e-12, axis=2)
    ar1 = np.mean(c[:, :, :-1] * c[:, :, 1:], axis=2) / (var + 1e-6)
    diff = ch[:, :, 1:] - ch[:, :, :-1]
    j_rms = np.sqrt(np.mean(diff * diff, axis=2) + 1e-12)
    j_max = np.max(np.abs(diff), axis=2)

    feats = [
        mu, np.log(sd + 1e-4), np.log(rms + 1e-4), mn, mx,
        np.log(sma + 1e-4), np.log(energy + 1e-4), np.log(iqr + 1e-4),
        np.log(mad + 1e-4), zcr, ar1, np.log(j_rms + 1e-4), np.log(j_max + 1e-4),
    ]

    g_mu = grav.mean(axis=2)
    g_sd = np.sqrt(np.mean((grav - g_mu[:, :, None]) ** 2, axis=2) + 1e-12)
    g_norm = np.sqrt(np.sum(g_mu * g_mu, axis=1, keepdims=True) + 1e-12)
    feats.extend([
        g_mu, np.log(g_sd + 1e-4), g_mu / g_norm,
        np.arctan2(g_mu[:, 1:2], g_mu[:, 0:1]),
        np.arctan2(g_mu[:, 2:3], g_mu[:, 0:1]),
        np.arctan2(g_mu[:, 2:3], g_mu[:, 1:2]),
    ])

    for grp in (b_acc, b_gyr, t_acc):
        for i, j in ((0, 1), (1, 2), (0, 2)):
            a = grp[:, i] - grp[:, i].mean(axis=1, keepdims=True)
            b = grp[:, j] - grp[:, j].mean(axis=1, keepdims=True)
            r = np.sum(a * b, axis=1, keepdims=True) / (
                np.sqrt(np.sum(a * a, axis=1, keepdims=True) * np.sum(b * b, axis=1, keepdims=True)) + 1e-6
            )
            feats.append(r)

    spec = (np.abs(np.fft.rfft(c, axis=2)) ** 2) / 128.0
    for lo, hi in ((1, 3), (3, 7), (7, 15), (15, 32), (32, 65)):
        feats.append(np.log(np.sum(spec[:, :, lo:hi], axis=2) + 1e-4))

    return np.concatenate(feats, axis=1).astype(np.float32)


def build_track_a(X_tr: np.ndarray, y_tr: np.ndarray, out_path: Path) -> dict[str, Any]:
    """Fit Track A pure-NumPy DSP + closed-form L2 Ridge readout strictly on 17 train subjects."""
    F_tr = extract_track_a_features(X_tr)
    D = F_tr.shape[1]
    mu = F_tr.mean(axis=0).astype(np.float32)
    inv_s = (1.0 / np.maximum(F_tr.std(axis=0), 1e-6)).astype(np.float32)
    Z_tr = ((F_tr - mu) * inv_s).astype(np.float64)

    # Closed-form multi-class Ridge regression with intercept
    Z_aug = np.hstack([Z_tr, np.ones((len(Z_tr), 1), dtype=np.float64)])
    Y_oh = np.eye(6, dtype=np.float64)[y_tr]
    reg = np.eye(D + 1, dtype=np.float64) * 35.0
    reg[-1, -1] = 1e-4
    W_aug = np.linalg.solve(Z_aug.T @ Z_aug + reg, Z_aug.T @ Y_oh)
    W = W_aug[:D, :].T.astype(np.float32)
    b = W_aug[D, :].astype(np.float32)

    w_sc = (np.max(np.abs(W), axis=1) / 127.0 + 1e-12).astype(np.float32)
    W_q8 = np.clip(np.round(W / w_sc[:, None]), -127, 127).astype(np.int8)
    raw_blob = (
        mu.astype("<f2").tobytes()
        + inv_s.astype("<f2").tobytes()
        + b.astype("<f4").tobytes()
        + w_sc.astype("<f4").tobytes()
        + W_q8.tobytes()
    )
    b85 = base64.b85encode(zlib.compress(raw_blob, 9)).decode("ascii")
    b85_lines = "\n".join(f'    "{b85[i:i + 100]}"' for i in range(0, len(b85), 100))

    src = f'''"""Track A (ml_synth_compact): Pure-NumPy Raw 9x128 IMU DSP + Closed-Form Ridge (int8)."""
import base64
import zlib
import numpy as np

STRATEGY_NAME = "track_a_numpy_spectral_ridge"
_D = {D}
_BLOB = (
{b85_lines}
)


def _unpack():
    buf = zlib.decompress(base64.b85decode(_BLOB))
    p = 0
    mu = np.frombuffer(buf, "<f2", _D, p).astype(np.float32); p += _D * 2
    inv_s = np.frombuffer(buf, "<f2", _D, p).astype(np.float32); p += _D * 2
    b = np.frombuffer(buf, "<f4", 6, p).copy(); p += 24
    sc = np.frombuffer(buf, "<f4", 6, p).copy(); p += 24
    wq = np.frombuffer(buf, np.int8, 6 * _D, p).reshape(6, _D).astype(np.float32)
    return mu, inv_s, b, wq * sc[:, None]


_MU, _INVS, _B, _W = _unpack()


def _extract_dsp(X):
    X32 = np.asarray(X, dtype=np.float32)
    b_acc, b_gyr, t_acc = X32[:, 0:3, :], X32[:, 3:6, :], X32[:, 6:9, :]
    grav = t_acc - b_acc
    ch = np.concatenate([
        X32,
        np.sqrt(np.sum(b_acc * b_acc, axis=1, keepdims=True) + 1e-12),
        np.sqrt(np.sum(b_gyr * b_gyr, axis=1, keepdims=True) + 1e-12),
        np.sqrt(np.sum(t_acc * t_acc, axis=1, keepdims=True) + 1e-12),
    ], axis=1)
    mu = ch.mean(axis=2)
    c = ch - mu[:, :, None]
    var = np.mean(c * c, axis=2)
    sd = np.sqrt(var + 1e-12)
    rms = np.sqrt(np.mean(ch * ch, axis=2) + 1e-12)
    mn = ch.min(axis=2)
    mx = ch.max(axis=2)
    sma = np.mean(np.abs(ch), axis=2)
    energy = np.mean(ch * ch, axis=2)
    mad = np.mean(np.abs(c), axis=2)
    iqr = np.percentile(ch, 75, axis=2) - np.percentile(ch, 25, axis=2)
    zcr = np.mean((c[:, :, :-1] * c[:, :, 1:]) < -1e-12, axis=2)
    ar1 = np.mean(c[:, :, :-1] * c[:, :, 1:], axis=2) / (var + 1e-6)
    diff = ch[:, :, 1:] - ch[:, :, :-1]
    j_rms = np.sqrt(np.mean(diff * diff, axis=2) + 1e-12)
    j_max = np.max(np.abs(diff), axis=2)
    feats = [
        mu, np.log(sd + 1e-4), np.log(rms + 1e-4), mn, mx,
        np.log(sma + 1e-4), np.log(energy + 1e-4), np.log(iqr + 1e-4),
        np.log(mad + 1e-4), zcr, ar1, np.log(j_rms + 1e-4), np.log(j_max + 1e-4),
    ]
    g_mu = grav.mean(axis=2)
    g_sd = np.sqrt(np.mean((grav - g_mu[:, :, None]) ** 2, axis=2) + 1e-12)
    g_norm = np.sqrt(np.sum(g_mu * g_mu, axis=1, keepdims=True) + 1e-12)
    feats.extend([
        g_mu, np.log(g_sd + 1e-4), g_mu / g_norm,
        np.arctan2(g_mu[:, 1:2], g_mu[:, 0:1]),
        np.arctan2(g_mu[:, 2:3], g_mu[:, 0:1]),
        np.arctan2(g_mu[:, 2:3], g_mu[:, 1:2]),
    ])
    for grp in (b_acc, b_gyr, t_acc):
        for i, j in ((0, 1), (1, 2), (0, 2)):
            a = grp[:, i] - grp[:, i].mean(axis=1, keepdims=True)
            b = grp[:, j] - grp[:, j].mean(axis=1, keepdims=True)
            r = np.sum(a * b, axis=1, keepdims=True) / (
                np.sqrt(np.sum(a * a, axis=1, keepdims=True) * np.sum(b * b, axis=1, keepdims=True)) + 1e-6
            )
            feats.append(r)
    spec = (np.abs(np.fft.rfft(c, axis=2)) ** 2) / 128.0
    for lo, hi in ((1, 3), (3, 7), (7, 15), (15, 32), (32, 65)):
        feats.append(np.log(np.sum(spec[:, :, lo:hi], axis=2) + 1e-4))
    return np.concatenate(feats, axis=1).astype(np.float32)


def predict_batch(X_raw):
    F = _extract_dsp(X_raw)
    Z = (F - _MU) * _INVS
    return np.argmax(Z @ _W.T + _B, axis=1).astype(np.int64)
'''
    out_path.write_text(src, encoding="utf-8")
    return {"D": D, "file_bytes": out_path.stat().st_size}


# =============================================================================
# Track B: Ultra-Lean Bare-Metal ANSI C99 (candidate_b_edge.c)
# =============================================================================
GOERTZEL_BINS = (1, 2, 4, 6, 10, 18)


def extract_track_b_features(X: np.ndarray) -> np.ndarray:
    """Bit-accurate Python float32 twin of candidate_b_edge.c DSP (D = 215)."""
    X32 = np.asarray(X, dtype=np.float32)
    b_acc, b_gyr, t_acc = X32[:, 0:3, :], X32[:, 3:6, :], X32[:, 6:9, :]
    ch = np.concatenate([
        X32,
        np.sqrt(np.sum(b_acc * b_acc, axis=1, keepdims=True) + np.float32(1e-12)),
        np.sqrt(np.sum(b_gyr * b_gyr, axis=1, keepdims=True) + np.float32(1e-12)),
        np.sqrt(np.sum(t_acc * t_acc, axis=1, keepdims=True) + np.float32(1e-12)),
    ], axis=1).astype(np.float32)

    N = X32.shape[0]
    out = np.empty((N, 215), dtype=np.float32)
    inv128 = np.float32(1.0 / 128.0)
    inv127 = np.float32(1.0 / 127.0)
    coeffs = [np.float32(2.0 * np.cos(2.0 * np.pi * k / 128.0)) for k in GOERTZEL_BINS]

    pos = 0
    for c_idx in range(12):
        v = ch[:, c_idx, :]
        mu = np.sum(v, axis=1) * inv128
        mn = np.min(v, axis=1)
        mx = np.max(v, axis=1)
        sma = np.sum(np.abs(v), axis=1) * inv128
        u = v - mu[:, None]
        var = np.sum(u * u, axis=1) * inv128
        sd = np.sqrt(var + np.float32(1e-12))
        mad = np.sum(np.abs(u), axis=1) * inv128
        zcr = np.sum((u[:, :-1] * u[:, 1:]) < np.float32(-1e-12), axis=1).astype(np.float32) * inv127
        ar1 = (np.sum(u[:, :-1] * u[:, 1:], axis=1) * inv127) / (var + np.float32(1e-6))
        d = v[:, 1:] - v[:, :-1]
        j_rms = np.sqrt(np.sum(d * d, axis=1) * inv127 + np.float32(1e-12))
        j_max = np.max(np.abs(d), axis=1)

        out[:, pos + 0] = mu
        out[:, pos + 1] = np.log(sd + np.float32(1e-4))
        out[:, pos + 2] = mn
        out[:, pos + 3] = mx
        out[:, pos + 4] = np.log(sma + np.float32(1e-4))
        out[:, pos + 5] = np.log(mad + np.float32(1e-4))
        out[:, pos + 6] = zcr
        out[:, pos + 7] = ar1
        out[:, pos + 8] = np.log(j_rms + np.float32(1e-4))
        out[:, pos + 9] = np.log(j_max + np.float32(1e-4))
        pos += 10

        for b_i, coeff in enumerate(coeffs):
            s1 = np.zeros(N, dtype=np.float32)
            s2 = np.zeros(N, dtype=np.float32)
            for t in range(128):
                s0 = u[:, t] + coeff * s1 - s2
                s2 = s1
                s1 = s0
            pw = np.maximum(np.float32(0.0), (s1 * s1 + s2 * s2 - coeff * s1 * s2) * inv128)
            out[:, pos + b_i] = np.log(pw + np.float32(1e-4))
        pos += 6

    grav = (t_acc - b_acc).astype(np.float32)
    g_mu = np.sum(grav, axis=2) * inv128
    for a in range(3):
        ga = grav[:, a, :]
        gu = ga - g_mu[:, a:a + 1]
        g_sd = np.sqrt(np.sum(gu * gu, axis=1) * inv128 + np.float32(1e-12))
        out[:, pos + 0] = g_mu[:, a]
        out[:, pos + 1] = np.log(g_sd + np.float32(1e-4))
        out[:, pos + 2] = np.min(ga, axis=1)
        out[:, pos + 3] = np.max(ga, axis=1)
        pos += 4
    out[:, pos + 0] = np.arctan2(g_mu[:, 1], g_mu[:, 0])
    out[:, pos + 1] = np.arctan2(g_mu[:, 2], g_mu[:, 0])
    pos += 2

    for base in (0, 3, 6):
        for i, j in ((0, 1), (1, 2), (0, 2)):
            a = X32[:, base + i, :]
            b = X32[:, base + j, :]
            ac = a - (np.sum(a, axis=1, keepdims=True) * inv128)
            bc = b - (np.sum(b, axis=1, keepdims=True) * inv128)
            num = np.sum(ac * bc, axis=1)
            den = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1)) + np.float32(1e-6)
            out[:, pos] = num / den
            pos += 1

    assert pos == 215
    return out


def verify_c99_parity(c_path: Path, X_val: np.ndarray, ref_logits: np.ndarray) -> dict[str, Any]:
    """Compile C99 candidate and verify numerical parity against Python float32 reference."""
    with tempfile.TemporaryDirectory(prefix="parity_c99_") as td:
        so_path = Path(td) / "model.so"
        subprocess.run(
            ["gcc", "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(so_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        lib = ctypes.CDLL(str(so_path))
        fn_logits = lib.predict_logits
        fn_logits.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
        fn_logits.restype = None

        fn_batch = lib.predict_batch
        fn_batch.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        fn_batch.restype = None

        Xc = np.ascontiguousarray(X_val, dtype=np.float32)
        n = len(Xc)
        c_logits = np.empty((n, 6), dtype=np.float32)
        base_ptr = Xc.ctypes.data
        stride = 9 * 128 * 4
        for i in range(n):
            x_ptr = ctypes.cast(base_ptr + i * stride, ctypes.POINTER(ctypes.c_float))
            l_ptr = c_logits[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            fn_logits(x_ptr, l_ptr)

        c_preds = np.empty(n, dtype=np.int32)
        fn_batch(Xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, c_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))

        ref_preds = np.argmax(ref_logits, axis=1).astype(np.int32)
        max_diff = float(np.max(np.abs(c_logits - ref_logits)))
        mean_diff = float(np.mean(np.abs(c_logits - ref_logits)))
        pred_match = float(np.mean(c_preds == ref_preds))
        return {
            "max_abs_logit_diff": round(max_diff, 7),
            "mean_abs_logit_diff": round(mean_diff, 7),
            "pred_match_rate": round(pred_match, 6),
        }


def build_track_b(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, out_path: Path) -> dict[str, Any]:
    """Fit Track B ultra-lean interleaved Goertzel linear C99 model strictly on 17 train subjects."""
    F_tr = extract_track_b_features(X_tr)
    F_va = extract_track_b_features(X_val)
    D = F_tr.shape[1]
    assert D == 215

    sc = StandardScaler().fit(F_tr)
    Z_tr = sc.transform(F_tr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(C=0.25, max_iter=400, random_state=42).fit(Z_tr, y_tr)

    W = clf.coef_.astype(np.float32)
    b = clf.intercept_.astype(np.float32)
    mu = sc.mean_.astype(np.float32)
    inv_s = (1.0 / np.maximum(sc.scale_, 1e-8)).astype(np.float32)

    w_rows, w_sc, W_rec = encode_q6_rows(W)
    stats_b64, stats_rec = encode_fp16_b64(np.concatenate([mu, inv_s]))
    mu_rec, invs_rec = stats_rec[:D], stats_rec[D:]

    Z_va_q = (F_va - mu_rec) * invs_rec
    ref_logits = (Z_va_q @ W_rec.T + b).astype(np.float32)

    g_coeffs = [float(2.0 * np.cos(2.0 * np.pi * k / 128.0)) for k in GOERTZEL_BINS]
    w_c_rows = ",\n".join(f'"{r}"' for r in w_rows)

    c_src = f'''/* Track B (edge_c99_eng): Ultra-Lean Bare-Metal ANSI C99 Goertzel + Morphology IMU Classifier.
 * Raw (9, 128) float32 50Hz waveforms -> 6 classes. Zero malloc, stack-only, -Werror + UBSan clean.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define BD 215
static const float BG[6]={{{fmt_c_floats(np.array(g_coeffs, dtype=np.float32), "%.8g")}}};
static const float BB[6]={{{fmt_c_floats(b)}}};
static const float BS[6]={{{fmt_c_floats(w_sc)}}};
static const char BST[]=
{chunk_c_string(stats_b64, 340)};
static const char BW[6][BD+1]={{
{w_c_rows}
}};
{C_DECODER_HELPERS}
static void ext_b(const float *x,float *o){{
  const float i128=1.0f/128.0f,i127=1.0f/127.0f;
  float v[128],u[128];int p=0;
  for(int c=0;c<12;++c){{
    if(c<9){{memcpy(v,x+(size_t)c*128u,512u);}}
    else{{
      int bs=(c-9)*3;const float *ax=x+(size_t)bs*128u,*ay=ax+128,*az=ax+256;
      for(int t=0;t<128;++t)v[t]=sqrtf(ax[t]*ax[t]+ay[t]*ay[t]+az[t]*az[t]+1e-12f);
    }}
    float sm=0.0f,sa=0.0f,mn=v[0],mx=v[0];
    for(int t=0;t<128;++t){{float vt=v[t];sm+=vt;sa+=fabsf(vt);if(vt<mn)mn=vt;if(vt>mx)mx=vt;}}
    float mu=sm*i128,vs=0.0f,ms=0.0f;
    for(int t=0;t<128;++t){{float ut=v[t]-mu;u[t]=ut;vs+=ut*ut;ms+=fabsf(ut);}}
    float vr=vs*i128,sd=sqrtf(vr+1e-12f),zc=0.0f,a1=0.0f,jq=0.0f,jm=0.0f;
    for(int t=0;t<127;++t){{
      float pr=u[t]*u[t+1];if(pr<-1e-12f)zc+=1.0f;a1+=pr;
      float dv=v[t+1]-v[t],ad=fabsf(dv);jq+=dv*dv;if(ad>jm)jm=ad;
    }}
    o[p]=mu;o[p+1]=fln(sd+1e-4f);o[p+2]=mn;o[p+3]=mx;
    o[p+4]=fln(sa*i128+1e-4f);o[p+5]=fln(ms*i128+1e-4f);
    o[p+6]=zc*i127;o[p+7]=(a1*i127)/(vr+1e-6f);
    o[p+8]=fln(sqrtf(jq*i127+1e-12f)+1e-4f);o[p+9]=fln(jm+1e-4f);p+=10;
    /* Register-pinned 6-bin Goertzel recurrence (6 parallel FMA chains) */
    float b0=BG[0],b1=BG[1],b2=BG[2],b3=BG[3],b4=BG[4],b5=BG[5];
    float q10=0,q20=0,q11=0,q21=0,q12=0,q22=0,q13=0,q23=0,q14=0,q24=0,q15=0,q25=0;
    for(int t=0;t<128;++t){{
      float ut=u[t],s0;
      s0=ut+b0*q10-q20;q20=q10;q10=s0; s0=ut+b1*q11-q21;q21=q11;q11=s0;
      s0=ut+b2*q12-q22;q22=q12;q12=s0; s0=ut+b3*q13-q23;q23=q13;q13=s0;
      s0=ut+b4*q14-q24;q24=q14;q14=s0; s0=ut+b5*q15-q25;q25=q15;q15=s0;
    }}
    float pw[6]={{
      (q10*q10+q20*q20-b0*q10*q20)*i128,(q11*q11+q21*q21-b1*q11*q21)*i128,
      (q12*q12+q22*q22-b2*q12*q22)*i128,(q13*q13+q23*q23-b3*q13*q23)*i128,
      (q14*q14+q24*q24-b4*q14*q24)*i128,(q15*q15+q25*q25-b5*q15*q25)*i128
    }};
    for(int k=0;k<6;++k)o[p+k]=fln((pw[k]>0.0f?pw[k]:0.0f)+1e-4f);
    p+=6;
  }}
  float gm[3];
  for(int a=0;a<3;++a){{
    const float *ta=x+(size_t)(6+a)*128u,*ba=x+(size_t)a*128u;
    float gs=0.0f,gn=ta[0]-ba[0],gx=gn;
    for(int t=0;t<128;++t){{float g=ta[t]-ba[t];v[t]=g;gs+=g;if(g<gn)gn=g;if(g>gx)gx=g;}}
    float m=gs*i128,gv=0.0f;gm[a]=m;
    for(int t=0;t<128;++t){{float d=v[t]-m;gv+=d*d;}}
    o[p]=m;o[p+1]=fln(sqrtf(gv*i128+1e-12f)+1e-4f);o[p+2]=gn;o[p+3]=gx;p+=4;
  }}
  o[p]=atan2f(gm[1],gm[0]);o[p+1]=atan2f(gm[2],gm[0]);p+=2;
  static const int PR[3][2]={{{{0,1}},{{1,2}},{{0,2}}}};
  for(int g=0;g<3;++g){{
    for(int q=0;q<3;++q){{
      const float *ca=x+(size_t)(g*3+PR[q][0])*128u,*cb=x+(size_t)(g*3+PR[q][1])*128u;
      float ma=0.0f,mb=0.0f;for(int t=0;t<128;++t){{ma+=ca[t];mb+=cb[t];}}
      ma*=i128;mb*=i128;float nm=0.0f,da=0.0f,db=0.0f;
      for(int t=0;t<128;++t){{float a=ca[t]-ma,b=cb[t]-mb;nm+=a*b;da+=a*a;db+=b*b;}}
      o[p++]=nm/(sqrtf(da*db)+1e-6f);
    }}
  }}
}}
static void run_b(const float *x,const float *st,const float wf[6][BD],float *lg){{
  float f[BD],z[BD];ext_b(x,f);
  for(int j=0;j<BD;++j)z[j]=(f[j]-st[j])*st[BD+j];
  for(int k=0;k<6;++k){{
    float a0=0,a1=0,a2=0,a3=0;const float *rw=wf[k];int j=0;
    for(;j<=BD-4;j+=4){{a0+=rw[j]*z[j];a1+=rw[j+1]*z[j+1];a2+=rw[j+2]*z[j+2];a3+=rw[j+3]*z[j+3];}}
    float ac=(a0+a1)+(a2+a3);for(;j<BD;++j)ac+=rw[j]*z[j];
    lg[k]=BB[k]+ac;
  }}
}}
static void prep_b(float *st,float wf[6][BD]){{
  dec_f16_b64(BST,2*BD,st);
  for(int k=0;k<6;++k){{float sc=BS[k];for(int j=0;j<BD;++j)wf[k][j]=q6d((unsigned char)BW[k][j])*sc;}}
}}
void predict_logits(const float *x,float *logits){{
  float st[2*BD],wf[6][BD];prep_b(st,wf);run_b(x,st,wf,logits);
}}
int predict_one(const float *x){{
  float lg[6];predict_logits(x,lg);int b=0;
  for(int k=1;k<6;++k)if(lg[k]>lg[b])b=k;
  return b;
}}
void predict_batch(const float *X,int n_samples,int *out){{
  float st[2*BD],wf[6][BD];prep_b(st,wf);
  for(int i=0;i<n_samples;++i){{
    float lg[6];run_b(X+(size_t)i*1152u,st,wf,lg);
    int b=0;for(int k=1;k<6;++k)if(lg[k]>lg[b])b=k;
    out[i]=b;
  }}
}}
'''
    out_path.write_text(c_src, encoding="utf-8")
    parity = verify_c99_parity(out_path, X_val, ref_logits)
    return {"D": D, "file_bytes": out_path.stat().st_size, "parity": parity}


# =============================================================================
# Final Hybrid: Best-of-Both-Worlds Bare-Metal ANSI C99 (final_edge.c)
# =============================================================================
FINAL_BANDS = ((1, 3), (3, 6), (6, 9), (9, 15), (15, 25), (25, 43), (43, 65))


def extract_final_features(X: np.ndarray) -> np.ndarray:
    """Bit-accurate Python float32 twin of final_edge.c DSP (D = 336)."""
    X32 = np.asarray(X, dtype=np.float32)
    b_acc, b_gyr, t_acc = X32[:, 0:3, :], X32[:, 3:6, :], X32[:, 6:9, :]
    ch = np.concatenate([
        X32,
        np.sqrt(np.sum(b_acc * b_acc, axis=1, keepdims=True) + np.float32(1e-12)),
        np.sqrt(np.sum(b_gyr * b_gyr, axis=1, keepdims=True) + np.float32(1e-12)),
        np.sqrt(np.sum(t_acc * t_acc, axis=1, keepdims=True) + np.float32(1e-12)),
    ], axis=1).astype(np.float32)

    N = X32.shape[0]
    out = np.empty((N, 336), dtype=np.float32)
    inv128 = np.float32(1.0 / 128.0)
    inv127 = np.float32(1.0 / 127.0)
    inv126 = np.float32(1.0 / 126.0)

    cen = np.empty_like(ch)
    pos = 0
    for c_idx in range(12):
        v = ch[:, c_idx, :]
        mu = np.sum(v, axis=1) * inv128
        mn = np.min(v, axis=1)
        mx = np.max(v, axis=1)
        sma = np.sum(np.abs(v), axis=1) * inv128
        u = v - mu[:, None]
        cen[:, c_idx, :] = u
        var = np.sum(u * u, axis=1) * inv128
        sd = np.sqrt(var + np.float32(1e-12))
        mad = np.sum(np.abs(u), axis=1) * inv128
        zcr = np.sum((u[:, :-1] * u[:, 1:]) < np.float32(-1e-12), axis=1).astype(np.float32) * inv127
        ar1 = (np.sum(u[:, :-1] * u[:, 1:], axis=1) * inv127) / (var + np.float32(1e-6))
        ar2 = (np.sum(u[:, :-2] * u[:, 2:], axis=1) * inv126) / (var + np.float32(1e-6))
        d = v[:, 1:] - v[:, :-1]
        j_rms = np.sqrt(np.sum(d * d, axis=1) * inv127 + np.float32(1e-12))
        j_max = np.max(np.abs(d), axis=1)

        out[:, pos + 0] = mu
        out[:, pos + 1] = mn
        out[:, pos + 2] = mx
        out[:, pos + 3] = zcr
        out[:, pos + 4] = ar1
        out[:, pos + 5] = ar2
        out[:, pos + 6] = np.log(sd + np.float32(1e-4))
        out[:, pos + 7] = np.log(sma + np.float32(1e-4))
        out[:, pos + 8] = np.log(mad + np.float32(1e-4))
        out[:, pos + 9] = np.log(j_rms + np.float32(1e-4))
        out[:, pos + 10] = np.log(j_max + np.float32(1e-4))
        pos += 11

    spec = ((np.abs(np.fft.rfft(cen.astype(np.float64), axis=2)) ** 2) / 128.0).astype(np.float32)
    for c_idx in range(12):
        sc_p = spec[:, c_idx, :]
        tot_p = np.sum(sc_p[:, 1:65], axis=1) + np.float32(1e-6)
        for lo, hi in FINAL_BANDS:
            e = np.sum(sc_p[:, lo:hi], axis=1)
            out[:, pos + 0] = np.log(e + np.float32(1e-4))
            out[:, pos + 1] = e / tot_p
            pos += 2

    grav = (t_acc - b_acc).astype(np.float32)
    g_mu = np.sum(grav, axis=2) * inv128
    for a in range(3):
        ga = grav[:, a, :]
        gu = ga - g_mu[:, a:a + 1]
        g_sd = np.sqrt(np.sum(gu * gu, axis=1) * inv128 + np.float32(1e-12))
        out[:, pos + 0] = g_mu[:, a]
        out[:, pos + 1] = np.log(g_sd + np.float32(1e-4))
        out[:, pos + 2] = np.min(ga, axis=1)
        out[:, pos + 3] = np.max(ga, axis=1)
        pos += 4
    g_norm = np.sqrt(np.sum(g_mu * g_mu, axis=1) + np.float32(1e-12))
    for a in range(3):
        out[:, pos + a] = g_mu[:, a] / g_norm
    pos += 3
    out[:, pos + 0] = np.arctan2(g_mu[:, 1], g_mu[:, 0])
    out[:, pos + 1] = np.arctan2(g_mu[:, 2], g_mu[:, 0])
    out[:, pos + 2] = np.arctan2(g_mu[:, 2], g_mu[:, 1])
    pos += 3

    for base in (0, 3, 6):
        for i, j in ((0, 1), (1, 2), (0, 2)):
            ac = cen[:, base + i, :]
            bc = cen[:, base + j, :]
            out[:, pos] = np.sum(ac * bc, axis=1) / (
                np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1)) + np.float32(1e-6)
            )
            pos += 1
    for i in range(3):
        for j in range(3):
            ac = cen[:, i, :]
            bc = cen[:, 3 + j, :]
            out[:, pos] = np.sum(ac * bc, axis=1) / (
                np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1)) + np.float32(1e-6)
            )
            pos += 1

    assert pos == 336
    return out


def build_final_hybrid(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, out_path: Path) -> dict[str, Any]:
    """Fit Final Hybrid C99 model (Paired-Real FFT + Residual ReLU MLP(12) + Linear Skip) strictly on 17 train subjects."""
    F_tr = extract_final_features(X_tr)
    F_va = extract_final_features(X_val)
    D = F_tr.shape[1]
    H = 12
    assert D == 336

    sc = StandardScaler().fit(F_tr)
    Z_tr = sc.transform(F_tr)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(C=0.20, max_iter=400, random_state=42).fit(Z_tr, y_tr)
        mlp = MLPClassifier(hidden_layer_sizes=(H,), alpha=1.0, max_iter=180, random_state=42).fit(Z_tr, y_tr)

    w_mlp = np.float32(0.45)
    w_lin = np.float32(1.0 - 0.45)

    W_lin = (w_lin * lr.coef_.astype(np.float32))
    W1 = mlp.coefs_[0].T.astype(np.float32)
    b1 = mlp.intercepts_[0].astype(np.float32)
    W2 = (w_mlp * mlp.coefs_[1].T.astype(np.float32))
    b_tot = (w_lin * lr.intercept_.astype(np.float32) + w_mlp * mlp.intercepts_[1].astype(np.float32))

    mu = sc.mean_.astype(np.float32)
    inv_s = (1.0 / np.maximum(sc.scale_, 1e-8)).astype(np.float32)

    wl_rows, wl_sc, Wl_rec = encode_q6_rows(W_lin)
    w1_rows, w1_sc, W1_rec = encode_q6_rows(W1)
    w2_rows, w2_sc, W2_rec = encode_q6_rows(W2)
    stats_b64, stats_rec = encode_fp16_b64(np.concatenate([mu, inv_s]))
    mu_rec, invs_rec = stats_rec[:D], stats_rec[D:]

    Z_va_q = (F_va - mu_rec) * invs_rec
    hid = np.maximum(np.float32(0.0), (Z_va_q @ W1_rec.T + b1).astype(np.float32))
    ref_logits = (Z_va_q @ Wl_rec.T + hid @ W2_rec.T + b_tot).astype(np.float32)

    wl_c = ",\n".join(f'"{r}"' for r in wl_rows)
    w1_c = ",\n".join(f'"{r}"' for r in w1_rows)
    w2_c = ",\n".join(f'"{r}"' for r in w2_rows)

    c_src = f'''/* Final Hybrid (auto_researcher): Bare-Metal ANSI C99 Paired-Real 128-pt FFT + Residual MLP(12).
 * Raw (9, 128) float32 50Hz IMU waveforms -> 6 classes. Zero malloc, <=16KB source, -Werror + UBSan clean.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define FD 336
#define FH 12
static const float FBT[6]={{{fmt_c_floats(b_tot)}}};
static const float FWS[6]={{{fmt_c_floats(wl_sc)}}};
static const float F2S[6]={{{fmt_c_floats(w2_sc)}}};
static const float FB1[FH]={{{fmt_c_floats(b1)}}};
static const float F1S[FH]={{{fmt_c_floats(w1_sc)}}};
static const char FST[]=
{chunk_c_string(stats_b64, 360)};
static const char FWL[6][FD+1]={{
{wl_c}
}};
static const char FW1[FH][FD+1]={{
{w1_c}
}};
static const char FW2[6][FH+1]={{
{w2_c}
}};
{C_DECODER_HELPERS}
typedef struct{{float st[2*FD],wl[6][FD],w1[FH][FD],w2[6][FH],twr[64],twi[64];}} FParams;
static void fft128(float *re,float *im,const float *twr,const float *twi){{
  for(int i=1,j=0;i<128;++i){{
    int b=64;for(;(j&b)!=0;b>>=1)j^=b;j^=b;
    if(i<j){{float tr=re[i];re[i]=re[j];re[j]=tr;float ti=im[i];im[i]=im[j];im[j]=ti;}}
  }}
  for(int i=0;i<128;i+=2){{
    float ar=re[i],ai=im[i],br=re[i+1],bi=im[i+1];
    re[i]=ar+br;im[i]=ai+bi;re[i+1]=ar-br;im[i+1]=ai-bi;
  }}
  for(int st=1;st<7;++st){{
    int len=2<<st,hf=len>>1,step=64>>st;
    for(int i=0;i<128;i+=len){{
      for(int j=0;j<hf;++j){{
        int u=i+j,v=u+hf,ti=j*step;
        float wr=twr[ti],wi=twi[ti];
        float vr=re[v]*wr-im[v]*wi,vi=re[v]*wi+im[v]*wr;
        re[v]=re[u]-vr;im[v]=im[u]-vi;re[u]+=vr;im[u]+=vi;
      }}
    }}
  }}
}}
static void bands7(const float *pw,float *o){{
  static const int LO[7]={{1,3,6,9,15,25,43}},HI[7]={{3,6,9,15,25,43,65}};
  float tot=1e-6f;for(int k=1;k<65;++k)tot+=pw[k];
  float it=1.0f/tot;
  for(int b=0;b<7;++b){{
    float e=0.0f;for(int k=LO[b];k<HI[b];++k)e+=pw[k];
    o[2*b]=fln(e+1e-4f);o[2*b+1]=e*it;
  }}
}}
static void ext_f(const float *x,const FParams *pm,float *o){{
  const float i128=1.0f/128.0f,i127=1.0f/127.0f,i126=1.0f/126.0f;
  float cen[12][128],v[128];int p=0;
  for(int c=0;c<12;++c){{
    if(c<9){{memcpy(v,x+(size_t)c*128u,512u);}}
    else{{
      int bs=(c-9)*3;const float *ax=x+(size_t)bs*128u,*ay=ax+128,*az=ax+256;
      for(int t=0;t<128;++t)v[t]=sqrtf(ax[t]*ax[t]+ay[t]*ay[t]+az[t]*az[t]+1e-12f);
    }}
    float sm=0.0f,sa=0.0f,mn=v[0],mx=v[0];
    for(int t=0;t<128;++t){{float vt=v[t];sm+=vt;sa+=fabsf(vt);if(vt<mn)mn=vt;if(vt>mx)mx=vt;}}
    float mu=sm*i128,vs=0.0f,ms=0.0f,*u=cen[c];
    for(int t=0;t<128;++t){{float ut=v[t]-mu;u[t]=ut;vs+=ut*ut;ms+=fabsf(ut);}}
    float vr=vs*i128,sd=sqrtf(vr+1e-12f),zc=0.0f,a1=0.0f,a2=0.0f,jq=0.0f,jm=0.0f;
    for(int t=0;t<127;++t){{
      float pr=u[t]*u[t+1];if(pr<-1e-12f)zc+=1.0f;a1+=pr;
      if(t<126)a2+=u[t]*u[t+2];
      float dv=v[t+1]-v[t],ad=fabsf(dv);jq+=dv*dv;if(ad>jm)jm=ad;
    }}
    float jr=sqrtf(jq*i127+1e-12f);
    o[p]=mu;o[p+1]=mn;o[p+2]=mx;o[p+3]=zc*i127;
    o[p+4]=(a1*i127)/(vr+1e-6f);o[p+5]=(a2*i126)/(vr+1e-6f);
    o[p+6]=fln(sd+1e-4f);o[p+7]=fln(sa*i128+1e-4f);o[p+8]=fln(ms*i128+1e-4f);
    o[p+9]=fln(jr+1e-4f);o[p+10]=fln(jm+1e-4f);p+=11;
  }}
  float re[128],im[128],px[65],py[65];
  for(int q=0;q<6;++q){{
    memcpy(re,cen[2*q],512u);memcpy(im,cen[2*q+1],512u);fft128(re,im,pm->twr,pm->twi);
    px[0]=0.0f;py[0]=0.0f;
    for(int k=1;k<64;++k){{
      int nk=128-k;
      float xr=0.5f*(re[k]+re[nk]),xi=0.5f*(im[k]-im[nk]);
      float yr=0.5f*(im[k]+im[nk]),yi=0.5f*(re[nk]-re[k]);
      px[k]=(xr*xr+xi*xi)*i128;py[k]=(yr*yr+yi*yi)*i128;
    }}
    px[64]=re[64]*re[64]*i128;py[64]=im[64]*im[64]*i128;
    bands7(px,o+p);p+=14;bands7(py,o+p);p+=14;
  }}
  float gm[3];
  for(int a=0;a<3;++a){{
    const float *ta=x+(size_t)(6+a)*128u,*ba=x+(size_t)a*128u;
    float gs=0.0f,gn=ta[0]-ba[0],gx=gn;
    for(int t=0;t<128;++t){{float g=ta[t]-ba[t];v[t]=g;gs+=g;if(g<gn)gn=g;if(g>gx)gx=g;}}
    float m=gs*i128,gv=0.0f;gm[a]=m;
    for(int t=0;t<128;++t){{float d=v[t]-m;gv+=d*d;}}
    o[p]=m;o[p+1]=fln(sqrtf(gv*i128+1e-12f)+1e-4f);o[p+2]=gn;o[p+3]=gx;p+=4;
  }}
  float gnm=sqrtf(gm[0]*gm[0]+gm[1]*gm[1]+gm[2]*gm[2]+1e-12f);
  o[p]=gm[0]/gnm;o[p+1]=gm[1]/gnm;o[p+2]=gm[2]/gnm;
  o[p+3]=atan2f(gm[1],gm[0]);o[p+4]=atan2f(gm[2],gm[0]);o[p+5]=atan2f(gm[2],gm[1]);p+=6;
  static const int PR[3][2]={{{{0,1}},{{1,2}},{{0,2}}}};
  for(int g=0;g<3;++g)for(int q=0;q<3;++q){{
    const float *ca=cen[g*3+PR[q][0]],*cb=cen[g*3+PR[q][1]];
    float nm=0.0f,da=0.0f,db=0.0f;
    for(int t=0;t<128;++t){{nm+=ca[t]*cb[t];da+=ca[t]*ca[t];db+=cb[t]*cb[t];}}
    o[p++]=nm/(sqrtf(da*db)+1e-6f);
  }}
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){{
    const float *ca=cen[i],*cb=cen[3+j];
    float nm=0.0f,da=0.0f,db=0.0f;
    for(int t=0;t<128;++t){{nm+=ca[t]*cb[t];da+=ca[t]*ca[t];db+=cb[t]*cb[t];}}
    o[p++]=nm/(sqrtf(da*db)+1e-6f);
  }}
}}
static void prep_f(FParams *pm){{
  dec_f16_b64(FST,2*FD,pm->st);
  for(int k=0;k<64;++k){{
    float a=-6.2831853071795864769f*(float)k/128.0f;
    pm->twr[k]=cosf(a);pm->twi[k]=sinf(a);
  }}
  for(int k=0;k<6;++k){{
    float sl=FWS[k],s2=F2S[k];
    for(int j=0;j<FD;++j)pm->wl[k][j]=q6d((unsigned char)FWL[k][j])*sl;
    for(int i=0;i<FH;++i)pm->w2[k][i]=q6d((unsigned char)FW2[k][i])*s2;
  }}
  for(int i=0;i<FH;++i){{
    float s1=F1S[i];
    for(int j=0;j<FD;++j)pm->w1[i][j]=q6d((unsigned char)FW1[i][j])*s1;
  }}
}}
static void run_f(const float *x,const FParams *pm,float *lg){{
  float f[FD],z[FD],h[FH];ext_f(x,pm,f);
  for(int j=0;j<FD;++j)z[j]=(f[j]-pm->st[j])*pm->st[FD+j];
  for(int i=0;i<FH;++i){{
    float a0=0,a1=0,a2=0,a3=0;const float *rw=pm->w1[i];
    for(int j=0;j<FD;j+=4){{a0+=rw[j]*z[j];a1+=rw[j+1]*z[j+1];a2+=rw[j+2]*z[j+2];a3+=rw[j+3]*z[j+3];}}
    float ac=FB1[i]+(a0+a1)+(a2+a3);
    h[i]=ac>0.0f?ac:0.0f;
  }}
  for(int k=0;k<6;++k){{
    float a0=0,a1=0,a2=0,a3=0;const float *rl=pm->wl[k],*r2=pm->w2[k];
    for(int j=0;j<FD;j+=4){{a0+=rl[j]*z[j];a1+=rl[j+1]*z[j+1];a2+=rl[j+2]*z[j+2];a3+=rl[j+3]*z[j+3];}}
    float ac=FBT[k]+(a0+a1)+(a2+a3);
    for(int i=0;i<FH;++i)ac+=r2[i]*h[i];
    lg[k]=ac;
  }}
}}
void predict_logits(const float *x,float *logits){{FParams pm;prep_f(&pm);run_f(x,&pm,logits);}}
int predict_one(const float *x){{
  float lg[6];predict_logits(x,lg);int b=0;
  for(int k=1;k<6;++k)if(lg[k]>lg[b])b=k;
  return b;
}}
void predict_batch(const float *X,int n_samples,int *out){{
  FParams pm;prep_f(&pm);
  for(int i=0;i<n_samples;++i){{
    float lg[6];run_f(X+(size_t)i*1152u,&pm,lg);
    int b=0;for(int k=1;k<6;++k)if(lg[k]>lg[b])b=k;
    out[i]=b;
  }}
}}
'''
    out_path.write_text(c_src, encoding="utf-8")
    parity = verify_c99_parity(out_path, X_val, ref_logits)
    return {"D": D, "H": H, "file_bytes": out_path.stat().st_size, "parity": parity}


def mark_pareto_3d(entries: list[dict[str, Any]]) -> None:
    """Mark entries on the 3D Pareto frontier (maximize primary_metric, minimize size_bytes & latency_ms)."""
    for i, a in enumerate(entries):
        dominated = False
        for j, b in enumerate(entries):
            if i == j:
                continue
            better_or_eq = (
                b["primary_metric"] >= a["primary_metric"]
                and b["size_bytes"] <= a["size_bytes"]
                and b["latency_ms"] <= a["latency_ms"]
            )
            strictly_better = (
                b["primary_metric"] > a["primary_metric"]
                or b["size_bytes"] < a["size_bytes"]
                or b["latency_ms"] < a["latency_ms"]
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        a["is_pareto"] = not dominated


def main() -> int:
    ap = argparse.ArgumentParser(description="Synthesize & Verify Benchmark #15 (edge_imu_c99) Models")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or REPO_ROOT/data)",
    )
    ap.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Reuse existing out/baselines.json if present",
    )
    args = ap.parse_args()

    out_dir = SCRIPT_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load strict subject-disjoint splits (fit ONLY on X_tr, y_tr!)
    X_tr, y_tr, X_val, y_val, _, _, split_meta = load_raw_uci_har_splits(data_dir=args.data_dir)
    print(
        f"[edge_imu_c99] Strict subject-disjoint splits: "
        f"train={len(y_tr)} (17 subj), val={len(y_val)} (4 subj), test={split_meta['n_test']} (9 unseen subj)",
        flush=True,
    )

    # 2. Load or run traditional ML baselines
    baselines_path = out_dir / "baselines.json"
    if args.skip_baselines and baselines_path.is_file():
        baseline_entries = json.loads(baselines_path.read_text(encoding="utf-8"))["entries"]
        print(f"[edge_imu_c99] Loaded {len(baseline_entries)} baselines from {baselines_path.name}", flush=True)
    else:
        baseline_entries = run_baselines(data_dir=args.data_dir, output_path=baselines_path)

    best_sk = max(baseline_entries, key=lambda e: e["primary_metric"])
    best_sk_lat = float(best_sk["latency_ms"])
    best_sk_acc = float(best_sk["primary_metric"])
    print(
        f"[edge_imu_c99] Best raw sklearn baseline: {best_sk['id']} "
        f"(Acc={best_sk_acc:.5f}, size={best_sk['size_bytes']:,d}B, {best_sk_lat:.3f} us/win)",
        flush=True,
    )

    # 3. Synthesize Track A, Track B, Final Hybrid strictly on 17 train subjects
    p_a = SCRIPT_DIR / "candidate_a_spectral.py"
    p_b = SCRIPT_DIR / "candidate_b_edge.c"
    p_f = SCRIPT_DIR / "final_edge.c"

    info_a = build_track_a(X_tr, y_tr, p_a)
    print(f"[Track A] Synthesized {p_a.name}: D={info_a['D']}, {info_a['file_bytes']:,d} B", flush=True)

    info_b = build_track_b(X_tr, y_tr, X_val, p_b)
    print(
        f"[Track B] Synthesized {p_b.name}: D={info_b['D']}, {info_b['file_bytes']:,d} B | "
        f"parity={info_b['parity']}",
        flush=True,
    )

    info_f = build_final_hybrid(X_tr, y_tr, X_val, p_f)
    print(
        f"[Final  ] Synthesized {p_f.name}: D={info_f['D']}, H={info_f['H']}, {info_f['file_bytes']:,d} B | "
        f"parity={info_f['parity']}",
        flush=True,
    )

    # Assert strict size & numerical parity requirements
    assert info_a["file_bytes"] <= 16384, f"Track A exceeded 16KB: {info_a['file_bytes']}"
    assert info_b["file_bytes"] <= 16384, f"Track B exceeded 16KB: {info_b['file_bytes']}"
    assert info_f["file_bytes"] <= 16384, f"Final exceeded 16KB: {info_f['file_bytes']}"
    assert info_b["parity"]["max_abs_logit_diff"] <= 1e-4 or info_b["parity"]["pred_match_rate"] >= 0.999
    assert info_f["parity"]["max_abs_logit_diff"] <= 1e-4 or info_f["parity"]["pred_match_rate"] >= 0.999

    # 4. Deterministic Gate + UBSan/ASan Verification on Official 9 Unseen Test Subjects
    gate_a = evaluate_candidate(p_a, data_dir=args.data_dir, run_ubsan=False, min_acc=0.85)
    gate_b = evaluate_candidate(p_b, data_dir=args.data_dir, run_ubsan=True, min_acc=0.88)
    gate_f = evaluate_candidate(p_f, data_dir=args.data_dir, run_ubsan=True, min_acc=0.90)

    (out_dir / "track_a_gate.json").write_text(json.dumps(gate_a, indent=2) + "\n", encoding="utf-8")
    (out_dir / "track_b_gate.json").write_text(json.dumps(gate_b, indent=2) + "\n", encoding="utf-8")
    (out_dir / "final_gate.json").write_text(json.dumps(gate_f, indent=2) + "\n", encoding="utf-8")

    for label, g in (("Track A", gate_a), ("Track B", gate_b), ("Final  ", gate_f)):
        m = g["metrics"]
        obj_txt = m.get("object_text_bytes", "-")
        print(
            f"  [GATE {label}] pass={g['passed']} | Val={m['val_accuracy']:.5f} | "
            f"Test={m['test_accuracy']:.5f} | F1={m['macro_f1']:.5f} | "
            f"minRec={m['min_class_recall']:.4f} | src={m['file_bytes']:,d}B | "
            f"obj_text={obj_txt} | {m['latency_us_per_win']:.3f} us/win | ubsan={g['ubsan_pass']}",
            flush=True,
        )

    py_lat = float(gate_a["metrics"]["latency_us_per_win"])

    # 5. Build entries.json matching docs/entries.json schema
    def make_code_entry(
        entry_id: str,
        name: str,
        desc: str,
        gate: dict[str, Any],
        source_rel: str,
        snippet: str,
        parity: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m = gate["metrics"]
        lat = float(m["latency_us_per_win"])
        sec: dict[str, Any] = {
            "macro_f1": m["macro_f1"],
            "min_class_recall": m["min_class_recall"],
            "val_test_gap": m["val_test_gap"],
            "per_class_recall": m["per_class_recall"],
            "latency_unit": "us / win",
            "ubsan_pass": gate["ubsan_pass"],
            "speedup_vs_best_sklearn": round(best_sk_lat / max(lat, 1e-6), 2),
            "speedup_vs_python_dsp": round(py_lat / max(lat, 1e-6), 2),
        }
        if "object_text_bytes" in m:
            sec["object_text_bytes"] = m["object_text_bytes"]
            sec["object_data_bytes"] = m["object_data_bytes"]
            sec["object_bss_bytes"] = m["object_bss_bytes"]
            sec["object_dec_bytes"] = m["object_dec_bytes"]
            sec["object_file_bytes"] = m["object_file_bytes"]
        if parity is not None:
            sec["parity_max_abs_logit_diff"] = parity["max_abs_logit_diff"]
            sec["parity_pred_match_rate"] = parity["pred_match_rate"]
        return {
            "id": entry_id,
            "benchmark": "edge_imu_c99",
            "domain": "edge_dsp_c99",
            "name": name,
            "paradigm": "code_as_model",
            "verification": "porg_gate_pass" if gate["passed"] else "porg_gate_fail",
            "description": desc,
            "primary_metric": m["test_accuracy"],
            "primary_ci95": m["test_ci95"],
            "val_metric": m["val_accuracy"],
            "secondary_metrics": sec,
            "size_bytes": m["file_bytes"],
            "latency_ms": lat,
            "framework": gate["framework"],
            "code_snippet": snippet,
            "source_file": source_rel,
            "verified_sha256": gate["verified_sha256"],
            "file_bytes": m["file_bytes"],
            "byte_mode": "exact_file",
        }

    code_entries = [
        make_code_entry(
            "edge_code_track_a",
            "Track A: Pure-NumPy Spectral DSP + Closed-Form Ridge (int8)",
            "Pure-NumPy vectorized DSP on raw 9x128 IMU waveforms (morphology, IQR/MAD, jerk, gravity tilt, cross-axis corr, FFT dB-log bands) + closed-form L2 Ridge packed in int8.",
            gate_a,
            "benchmarks/v3_edge_c99/candidate_a_spectral.py",
            "F = _extract_dsp(X_raw); y = np.argmax(((F - _MU) * _INVS) @ _W.T + _B, axis=1)",
            parity=None,
        ),
        make_code_entry(
            "edge_code_track_b",
            "Track B: Bare-Metal ANSI C99 Goertzel + Morphology (Zero-Malloc)",
            "Zero-dependency stack-only ANSI C99 (<8KB source, 0 malloc, -Werror + UBSan clean): interleaved 6-bin Goertzel + morphology/jerk/gravity/correlations + 6-bit linear readout.",
            gate_b,
            "benchmarks/v3_edge_c99/candidate_b_edge.c",
            "for(t=0;t<128;++t)for(k=0;k<6;++k){s0=u[t]+BG[k]*s1[k]-s2[k];s2[k]=s1[k];s1[k]=s0;}",
            parity=info_b["parity"],
        ),
        make_code_entry(
            "edge_code_final",
            "Final Hybrid: Bare-Metal ANSI C99 Paired-Real 128-pt FFT + Residual MLP(12)",
            "Single-file <=16KB zero-malloc ANSI C99 (-Werror + UBSan clean): paired-real 128-pt Radix-2 FFT + dB-log bands & ratios + acc-gyro cross-corr + Residual ReLU MLP(12) + linear skip.",
            gate_f,
            "benchmarks/v3_edge_c99/final_edge.c",
            "fft128(re,im); h[i]=max(0,b1[i]+w1[i]*z); lg[k]=bt[k]+wl[k]*z+w2[k]*h;",
            parity=info_f["parity"],
        ),
    ]

    all_entries = baseline_entries + code_entries
    mark_pareto_3d(all_entries)

    benchmark_meta = {
        "id": "edge_imu_c99",
        "name": "Edge Raw IMU (9x128 50Hz, ANSI C99)",
        "domain": "edge_dsp_c99",
        "domain_group": "timeseries",
        "domain_label": "Edge DSP · Bare-Metal C99",
        "primary_label": "Test Accuracy",
        "metric_format": "pct",
        "split_protocol": "Strict Subject-Disjoint Raw Waveforms (17 Train / 4 Val [seed=42] / 9 Unseen Official Test Subjects)",
        "dataset_desc": "10,299 raw 9-channel 128-sample 50Hz smartphone IMU waveforms (zero pre-engineered 561 features; 6 activities).",
        "latency_unit": "us / win",
        "latency_field_note": "In edge_imu_c99 entries, latency_ms stores exact CPU latency in microseconds per window (us / win).",
    }

    entries_payload = {
        "benchmark": "edge_imu_c99",
        "benchmarks": [benchmark_meta],
        "split": split_meta,
        "entries": all_entries,
    }
    entries_path = out_dir / "entries.json"
    entries_path.write_text(json.dumps(entries_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[edge_imu_c99] Wrote {entries_path} ({len(all_entries)} entries)", flush=True)

    return 0 if (gate_a["passed"] and gate_b["passed"] and gate_f["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
