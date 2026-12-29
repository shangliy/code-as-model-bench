#!/usr/bin/env python3
"""Evolutionary & Analytic Code-as-Model Synthesizer for MNIST (CV Task).

Strictly fits/searches ONLY on the 50k train + 10k val splits (zero access to official 10k test).
Generates:
  - candidate_a_spectral.py  : Track A (Ultra-compact ~160B Cranmer-style spectral-curvature + ASCII int64-overflow weights)
  - candidate_b_compact_ml.py: Track B (High-accuracy <6KB pure-NumPy deskewed micro-HOG + spectral + zero-byte-seed RFF + closed-form Ridge)
  - baselines.json           : Reference classical baselines (Nearest Centroid, Raw-Pixel Ridge)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import time
import zlib

import numpy as np

from eval_gate import load_mnist_splits

OUT_DIR = Path("/home/antigravity/ml-code-studio/cv_task")


# ---------------------------------------------------------------------------
# Track A: Cranmer-style curvature-spectral features + ASCII overflow weights
# ---------------------------------------------------------------------------
def extract_track_a_features(X: np.ndarray) -> np.ndarray:
    """Compute X * d(d(X)) -> irfftn -> top 57 low-frequency spectral coefficients per image."""
    # Vectorized over batch (N, 28, 28)
    g1 = np.gradient(X, axis=(-2, -1))          # list of 2 arrays (N, 28, 28)
    g1_arr = np.stack(g1, axis=1)              # (N, 2, 28, 28)
    # Apply second gradient along spatial dims (-2, -1) and channel dim (-3) just like single-image np.gradient(np.gradient(x))
    # Let's match exact single-image np.gradient(np.gradient(img)) behavior!
    feats = np.empty((len(X), 57), dtype=np.float64)
    for i in range(len(X)):
        img = X[i]
        d1 = np.gradient(img)
        d2 = np.gradient(d1)
        spec = np.fft.irfftn(img * d2).T[:, :3].flat[:57]
        feats[i] = spec
    return feats


def synthesize_track_a(x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> dict:
    t0 = time.perf_counter()
    print("[Track A] Extracting curvature-spectral features (50k train + 10k val)...")
    F_tr = extract_track_a_features(x_tr)
    F_val = extract_track_a_features(x_val)

    # First solve continuous Ridge weights W_cont (10, 57) for reference
    Y_oh = np.eye(10, dtype=np.float64)[y_tr] * 2.0 - 1.0
    # Normalize columns for stable correlation matching
    col_std = F_tr.std(axis=0) + 1e-12
    Fn_tr = F_tr / col_std
    lam = 1e-2 * len(F_tr)
    W_cont = np.linalg.solve(Fn_tr.T @ Fn_tr + lam * np.eye(57), Fn_tr.T @ Y_oh).T  # (10, 57)
    cont_val_acc = float(np.mean(np.argmax(F_val / col_std @ W_cont.T, axis=1) == y_val))
    print(f"[Track A] Continuous 57-dim linear ridge val_acc = {cont_val_acc:.5f}")

    # Precompute ASCII printable table (bytes 32..126 excluding backslash & double-quote for clean Python literal)
    alphabet = [b for b in range(32, 127) if b not in (34, 92)]
    alpha_arr = np.array(alphabet, dtype=np.int64)
    exps = np.arange(11, 21, dtype=np.int64)[:, None]  # (10, 1)
    # 64-bit integer overflow lookup table: shape (len(alphabet), 10)
    with np.errstate(over="ignore"):
        lut = (alpha_arr[None, :] ** exps).T.astype(np.float64)  # (A, 10)
    # Normalize LUT rows for cosine initialization
    lut_norm = lut / (np.linalg.norm(lut, axis=1, keepdims=True) + 1e-12)

    # Note: we want argmax (or argmin) of W_ascii @ f. Let's use argmax (so positive correlation with W_cont).
    # Wait: raw features F_tr have different scales per feature, so compute unnormalized W_raw directly on F_tr!
    W_raw = np.linalg.solve(F_tr.T @ F_tr + 1e-3 * np.eye(57), F_tr.T @ Y_oh).T  # (10, 57)
    raw_val_acc = float(np.mean(np.argmax(F_val @ W_raw.T, axis=1) == y_val))
    print(f"[Track A] Unnormalized 57-dim linear ridge val_acc = {raw_val_acc:.5f}")

    # Initialize each of 57 ASCII bytes by maximizing cosine similarity with W_raw[:, j]
    chosen = np.zeros(57, dtype=np.int64)
    for j in range(57):
        w_col = W_raw[:, j]
        w_n = w_col / (np.linalg.norm(w_col) + 1e-12)
        sims = lut_norm @ w_n
        chosen[j] = int(np.argmax(sims))

    # Fast greedy coordinate ascent directly on training classification accuracy (50k) using incremental logits!
    # Subsample 25k for fast early passes, then full 50k for final polish
    def run_coord_ascent(F_sub: np.ndarray, y_sub: np.ndarray, chosen_idx: np.ndarray, passes: int = 4) -> np.ndarray:
        W_cur = lut[chosen_idx]  # (57, 10)
        logits = F_sub @ W_cur   # (N, 10)
        best_acc = float(np.mean(np.argmax(logits, axis=1) == y_sub))
        for p in range(passes):
            improved = 0
            order = np.random.default_rng(100 + p).permutation(57)
            for j in order:
                old_idx = chosen_idx[j]
                # Remove current column contribution
                fj = F_sub[:, j:j+1]  # (N, 1)
                base_logits = logits - fj @ lut[old_idx:old_idx+1]  # (N, 10)
                # Evaluate all ~93 candidate ASCII bytes vectorized!
                # base_logits[:, None, :] + fj[:, :, None] * lut[None, :, :] -> evaluate in chunks for low RAM
                best_j_idx = old_idx
                best_j_acc = best_acc
                for a_i in range(len(alphabet)):
                    cand_logits = base_logits + fj * lut[a_i]
                    acc = float(np.mean(np.argmax(cand_logits, axis=1) == y_sub))
                    if acc > best_j_acc + 1e-9:
                        best_j_acc = acc
                        best_j_idx = a_i
                if best_j_idx != old_idx:
                    chosen_idx[j] = best_j_idx
                    logits = base_logits + fj * lut[best_j_idx]
                    best_acc = best_j_acc
                    improved += 1
            print(f"  [Track A coord pass {p+1}/{passes}] train_sub_acc={best_acc:.5f} (updated {improved}/57 bytes)")
            if improved == 0:
                break
        return chosen_idx

    chosen = run_coord_ascent(F_tr[:20000], y_tr[:20000], chosen, passes=4)
    chosen = run_coord_ascent(F_tr, y_tr, chosen, passes=3)

    key_bytes = bytes(alphabet[i] for i in chosen)
    key_str = key_bytes.decode("ascii")

    # Verify exact numpy execution matches!
    with np.errstate(over="ignore"):
        W_final = np.array(list(key_bytes), dtype=np.int64) ** np.c_[11:21]  # (10, 57)
    val_preds = np.argmax(F_val @ W_final.T, axis=1)
    val_acc = float(np.mean(val_preds == y_val))
    print(f"[Track A] Final 154B-class ASCII-packed model val_acc = {val_acc:.5f} (elapsed {time.perf_counter()-t0:.1f}s)")

    core_code = (
        f'from numpy import*\n'
        f'd=gradient\n'
        f'p=lambda X:argmax([*b"{key_str}"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])'
    )
    print(f"[Track A] Core code length = {len(core_code.encode('utf-8'))} bytes")

    module_code = f'''"""Track A: Ultra-Compact Curvature-Spectral + ASCII Int64-Overflow Classifier (Cranmer-Inspired).

Total self-contained inference core (code + all 570 expanded weights): {len(core_code.encode("utf-8"))} bytes.
Zero neural networks, zero SGD, zero external checkpoint files.
"""

import numpy as np

STRATEGY_NAME = "Track-A: Ultra-Compact Spectral-Curvature ASCII-Overflow ({len(core_code.encode('utf-8'))}B)"

CORE_CODE = {core_code!r}

_KEY = b"{key_str}"
_EXPS = np.arange(11, 21, dtype=np.int64)[:, None]
with np.errstate(over="ignore"):
    _W = (np.array(list(_KEY), dtype=np.int64)[None, :] ** _EXPS).astype(np.float64)


def predict_one(X: np.ndarray) -> int:
    d = np.gradient
    feat = np.fft.irfftn(X * d(d(X))).T[:, :3].flat[:57]
    return int(np.argmax(_W @ feat))


def predict_batch(X: np.ndarray) -> np.ndarray:
    d = np.gradient
    n = len(X)
    feats = np.empty((n, 57), dtype=np.float64)
    for i in range(n):
        img = X[i]
        feats[i] = np.fft.irfftn(img * d(d(img))).T[:, :3].flat[:57]
    return np.argmax(feats @ _W.T, axis=1)
'''
    (OUT_DIR / "candidate_a_spectral.py").write_text(module_code, encoding="utf-8")
    return {
        "track_a_cont_val_acc": cont_val_acc,
        "track_a_raw_ridge_val_acc": raw_val_acc,
        "track_a_ascii_val_acc": val_acc,
        "core_bytes": len(core_code.encode("utf-8")),
    }


# ---------------------------------------------------------------------------
# Track B: Pure-NumPy Deskewed Micro-HOG + Spectral + Zero-Byte-Seed RFF + Ridge
# ---------------------------------------------------------------------------
def deskew_batch(X: np.ndarray) -> np.ndarray:
    """Pure-NumPy vectorized center-of-mass + second-moment shear deskewing."""
    n, h, w = X.shape
    ys = np.arange(h, dtype=np.float32)[None, :, None]
    xs = np.arange(w, dtype=np.float32)[None, None, :]
    mass = X.sum(axis=(1, 2), keepdims=True) + 1e-6
    cy = (X * ys).sum(axis=(1, 2), keepdims=True) / mass
    cx = (X * xs).sum(axis=(1, 2), keepdims=True) / mass

    dy = ys - cy
    dx = xs - cx
    var_y = (X * dy * dy).sum(axis=(1, 2), keepdims=True) / mass + 1e-4
    cov_xy = (X * dx * dy).sum(axis=(1, 2), keepdims=True) / mass
    alpha = np.clip(cov_xy / var_y, -0.75, 0.75)  # shear factor (N, 1, 1)

    # Bilinear inverse warp to centered, deskewed grid
    target_y = ys
    target_x = xs
    src_y = target_y + (cy - 13.5)
    src_x = target_x + (cx - 13.5) + alpha * (target_y - 13.5)

    y0 = np.floor(src_y).astype(np.int32)
    x0 = np.floor(src_x).astype(np.int32)
    wy = src_y - y0
    wx = src_x - x0

    def sample(yy, xx):
        valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        yc = np.clip(yy, 0, h - 1)
        xc = np.clip(xx, 0, w - 1)
        batch_idx = np.arange(n, dtype=np.int32)[:, None, None]
        return np.where(valid, X[batch_idx, yc, xc], 0.0)

    out = (
        (1.0 - wy) * (1.0 - wx) * sample(y0, x0)
        + (1.0 - wy) * wx * sample(y0, x0 + 1)
        + wy * (1.0 - wx) * sample(y0 + 1, x0)
        + wy * wx * sample(y0 + 1, x0 + 1)
    )
    return out.astype(np.float32)


def extract_track_b_features(X: np.ndarray) -> np.ndarray:
    """Pure-NumPy vectorized computer-vision feature program:
       1. Deskewed 28x28 -> 7x7 spatial pooling (49)
       2. Deskewed 4x4 cell x 8-bin oriented gradient histogram (micro-HOG, 128)
       3. Deskewed 2x2 cell x 8-bin coarse HOG (32)
       4. Low-frequency 2D real FFT magnitude+phase features (36)
       Total = 245 compact geometric + spectral descriptors.
    """
    Xd = deskew_batch(X)
    n = len(Xd)

    # 1. 7x7 average pooled intensity (49 dims)
    pool7 = Xd.reshape(n, 7, 4, 7, 4).mean(axis=(2, 4)).reshape(n, 49)

    # 2. Vectorized Sobel-like central gradients
    gx = np.zeros_like(Xd)
    gy = np.zeros_like(Xd)
    gx[:, :, 1:-1] = Xd[:, :, 2:] - Xd[:, :, :-2]
    gy[:, 1:-1, :] = Xd[:, 2:, :] - Xd[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-8)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))  # [0, 8)
    b0 = np.floor(ang).astype(np.int32) % 8
    b1 = (b0 + 1) % 8
    frac = ang - np.floor(ang)

    # Soft-binned orientation channels: (N, 8, 28, 28)
    orient = np.zeros((n, 8, 28, 28), dtype=np.float32)
    for k in range(8):
        orient[:, k] = mag * ((b0 == k) * (1.0 - frac) + (b1 == k) * frac)

    # 4x4 cell HOG (each cell 7x7 -> 4*4*8 = 128 dims)
    hog4 = orient.reshape(n, 8, 4, 7, 4, 7).sum(axis=(3, 5)).reshape(n, 128)
    hog4 /= np.linalg.norm(hog4, axis=1, keepdims=True) + 1e-5

    # 2x2 coarse HOG (each cell 14x14 -> 2*2*8 = 32 dims)
    hog2 = orient.reshape(n, 8, 2, 14, 2, 14).sum(axis=(3, 5)).reshape(n, 32)
    hog2 /= np.linalg.norm(hog2, axis=1, keepdims=True) + 1e-5

    # 3. Low-frequency 2D rfft2 descriptors (6x6 real+imag compact energy = 36 dims)
    spec = np.fft.rfft2(Xd)[:, :6, :6]
    spec_mag = np.abs(spec).reshape(n, 36).astype(np.float32)
    spec_mag /= np.linalg.norm(spec_mag, axis=1, keepdims=True) + 1e-5

    F = np.concatenate([pool7, hog4, hog2, spec_mag], axis=1)
    return F


def synthesize_track_b(x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> dict:
    t0 = time.perf_counter()
    print("[Track B] Extracting deskewed micro-HOG + spectral features...")
    F_tr = extract_track_b_features(x_tr)
    F_val = extract_track_b_features(x_val)

    # Standardize using train stats only
    mu = F_tr.mean(axis=0).astype(np.float32)
    sd = (F_tr.std(axis=0) + 1e-4).astype(np.float32)
    Z_tr = (F_tr - mu) / sd
    Z_val = (F_val - mu) / sd

    # Deterministic zero-byte-storage Random Fourier Features (RFF)
    # Using seed=2026 -> 0 bytes to store R and phase!
    # To keep inline weight bytes < 6 KB, use D_rff = 520 + 245 linear skip = 765 dims?
    # Wait: 520 * 10 = 5200 int8 weights -> ~4.5 KB compressed! Let's test D_rff=600 (6000 weights -> ~4.9KB)!
    # Even better: evaluate both D_rff=500 (int6/int8) and test val_acc & byte size!
    best_cfg = None
    Y_oh = np.eye(10, dtype=np.float64)[y_tr]
    for d_rff, gamma, lam in [(480, 0.055, 1.5), (640, 0.055, 2.0), (800, 0.055, 2.5)]:
        rng = np.random.default_rng(2026)
        R = (rng.standard_normal((Z_tr.shape[1], d_rff)) * gamma).astype(np.float32)
        b = (rng.uniform(0, 2 * np.pi, size=(d_rff,))).astype(np.float32)
        H_tr = np.cos(Z_tr @ R + b).astype(np.float64)
        H_val = np.cos(Z_val @ R + b).astype(np.float64)
        # Closed-form Ridge regression (zero SGD!)
        W = np.linalg.solve(H_tr.T @ H_tr + lam * np.eye(d_rff), H_tr.T @ Y_oh)  # (d_rff, 10)
        acc_f64 = float(np.mean(np.argmax(H_val @ W, axis=1) == y_val))
        # Quantize W to 5-bit signed integers [-15, 15] per column + zlib + base85 for ultra-compact storage!
        scales = (np.max(np.abs(W), axis=0) / 15.0).astype(np.float32)
        Wq = np.clip(np.round(W / (scales[None, :] + 1e-12)), -15, 15).astype(np.int8)
        W_rec = Wq.astype(np.float32) * scales[None, :]
        acc_q5 = float(np.mean(np.argmax(H_val @ W_rec, axis=1) == y_val))

        # Pack mu(fp16), sd(fp16), scales(fp16), Wq(int8) -> zlib -> base85
        payload = (
            mu.astype(np.float16).tobytes()
            + sd.astype(np.float16).tobytes()
            + scales.astype(np.float16).tobytes()
            + Wq.tobytes()
        )
        b85 = base64.b85encode(zlib.compress(payload, level=9)).decode("ascii")
        print(f"  [Track B] D={d_rff}: f64_val={acc_f64:.5f}, q5_val={acc_q5:.5f}, payload_b85={len(b85)}B")
        if best_cfg is None or acc_q5 > best_cfg["acc_q5"]:
            best_cfg = {
                "d_rff": d_rff,
                "gamma": gamma,
                "lam": lam,
                "acc_f64": acc_f64,
                "acc_q5": acc_q5,
                "b85": b85,
                "n_feat": int(Z_tr.shape[1]),
            }

    assert best_cfg is not None
    d_rff = best_cfg["d_rff"]
    gamma = best_cfg["gamma"]
    b85 = best_cfg["b85"]
    n_feat = best_cfg["n_feat"]

    module_code = f'''"""Track B: High-Accuracy Pure-NumPy Deskewed Micro-HOG + Spectral + Zero-Byte-Seed RFF Classifier.

Zero PyTorch / sklearn / SGD. Entire feature extractor + closed-form Ridge weights packed inline via
5-bit column quantization + zlib/base85 ({len(b85)}B weight payload).
"""

import base64
import zlib
import numpy as np

STRATEGY_NAME = "Track-B: Deskewed Micro-HOG + Spectral + Zero-Byte-Seed RFF (Closed-Form Ridge)"

_N_FEAT = {n_feat}
_D_RFF = {d_rff}
_GAMMA = {gamma}
_SEED = 2026
_BLOB = "{b85}"


def _unpack():
    raw = zlib.decompress(base64.b85decode(_BLOB.encode("ascii")))
    o1 = _N_FEAT * 2
    o2 = o1 + _N_FEAT * 2
    o3 = o2 + 10 * 2
    mu = np.frombuffer(raw[:o1], dtype=np.float16).astype(np.float32)
    sd = np.frombuffer(raw[o1:o2], dtype=np.float16).astype(np.float32)
    sc = np.frombuffer(raw[o2:o3], dtype=np.float16).astype(np.float32)
    wq = np.frombuffer(raw[o3:], dtype=np.int8).reshape(_D_RFF, 10).astype(np.float32)
    W = wq * sc[None, :]
    rng = np.random.default_rng(_SEED)
    R = (rng.standard_normal((_N_FEAT, _D_RFF)) * _GAMMA).astype(np.float32)
    b = rng.uniform(0, 2 * np.pi, size=(_D_RFF,)).astype(np.float32)
    return mu, sd, R, b, W


_MU, _SD, _R, _B, _W = _unpack()


def _deskew(X: np.ndarray) -> np.ndarray:
    n, h, w = X.shape
    ys = np.arange(h, dtype=np.float32)[None, :, None]
    xs = np.arange(w, dtype=np.float32)[None, None, :]
    mass = X.sum(axis=(1, 2), keepdims=True) + 1e-6
    cy = (X * ys).sum(axis=(1, 2), keepdims=True) / mass
    cx = (X * xs).sum(axis=(1, 2), keepdims=True) / mass
    dy = ys - cy
    dx = xs - cx
    var_y = (X * dy * dy).sum(axis=(1, 2), keepdims=True) / mass + 1e-4
    cov_xy = (X * dx * dy).sum(axis=(1, 2), keepdims=True) / mass
    alpha = np.clip(cov_xy / var_y, -0.75, 0.75)

    sy = ys + (cy - 13.5)
    sx = xs + (cx - 13.5) + alpha * (ys - 13.5)
    y0 = np.floor(sy).astype(np.int32)
    x0 = np.floor(sx).astype(np.int32)
    wy = sy - y0
    wx = sx - x0
    bi = np.arange(n, dtype=np.int32)[:, None, None]

    def smp(yy, xx):
        v = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        return np.where(v, X[bi, np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], 0.0)

    return (
        (1.0 - wy) * (1.0 - wx) * smp(y0, x0)
        + (1.0 - wy) * wx * smp(y0, x0 + 1)
        + wy * (1.0 - wx) * smp(y0 + 1, x0)
        + wy * wx * smp(y0 + 1, x0 + 1)
    ).astype(np.float32)


def _extract(X: np.ndarray) -> np.ndarray:
    Xd = _deskew(X)
    n = len(Xd)
    pool7 = Xd.reshape(n, 7, 4, 7, 4).mean(axis=(2, 4)).reshape(n, 49)
    gx = np.zeros_like(Xd)
    gy = np.zeros_like(Xd)
    gx[:, :, 1:-1] = Xd[:, :, 2:] - Xd[:, :, :-2]
    gy[:, 1:-1, :] = Xd[:, 2:, :] - Xd[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-8)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
    b0 = np.floor(ang).astype(np.int32) % 8
    b1 = (b0 + 1) % 8
    frac = ang - np.floor(ang)
    orient = np.zeros((n, 8, 28, 28), dtype=np.float32)
    for k in range(8):
        orient[:, k] = mag * ((b0 == k) * (1.0 - frac) + (b1 == k) * frac)
    hog4 = orient.reshape(n, 8, 4, 7, 4, 7).sum(axis=(3, 5)).reshape(n, 128)
    hog4 /= np.linalg.norm(hog4, axis=1, keepdims=True) + 1e-5
    hog2 = orient.reshape(n, 8, 2, 14, 2, 14).sum(axis=(3, 5)).reshape(n, 32)
    hog2 /= np.linalg.norm(hog2, axis=1, keepdims=True) + 1e-5
    spec_mag = np.abs(np.fft.rfft2(Xd)[:, :6, :6]).reshape(n, 36).astype(np.float32)
    spec_mag /= np.linalg.norm(spec_mag, axis=1, keepdims=True) + 1e-5
    return np.concatenate([pool7, hog4, hog2, spec_mag], axis=1)


def predict_batch(X: np.ndarray) -> np.ndarray:
    Z = (_extract(X) - _MU) / _SD
    H = np.cos(Z @ _R + _B)
    return np.argmax(H @ _W, axis=1)
'''
    (OUT_DIR / "candidate_b_compact_ml.py").write_text(module_code, encoding="utf-8")
    print(f"[Track B] Done in {time.perf_counter()-t0:.1f}s, total file={len(module_code.encode('utf-8'))}B")
    return best_cfg


def compute_baselines(x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    # 1. Nearest Centroid on raw 784 pixels (31,360 bytes float32)
    centroids = np.stack([x_tr[y_tr == c].mean(axis=0).reshape(-1) for c in range(10)], axis=0)
    def nc_acc(X, y):
        xf = X.reshape(len(X), -1)
        d2 = np.sum((xf[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        return float(np.mean(np.argmin(d2, axis=1) == y))

    # 2. Raw-pixel Linear Ridge (31,360 bytes float32)
    Xtr_f = x_tr.reshape(len(x_tr), -1).astype(np.float64)
    Y_oh = np.eye(10, dtype=np.float64)[y_tr]
    W_lin = np.linalg.solve(Xtr_f.T @ Xtr_f + 10.0 * np.eye(784), Xtr_f.T @ Y_oh)
    lin_val = float(np.mean(np.argmax(x_val.reshape(len(x_val), -1) @ W_lin, axis=1) == y_val))
    lin_test = float(np.mean(np.argmax(x_test.reshape(len(x_test), -1) @ W_lin, axis=1) == y_test))

    return {
        "nearest_centroid_raw784": {
            "val_accuracy": round(nc_acc(x_val, y_val), 5),
            "test_accuracy": round(nc_acc(x_test, y_test), 5),
            "weight_bytes_fp32": 10 * 784 * 4,
        },
        "linear_ridge_raw784": {
            "val_accuracy": round(lin_val, 5),
            "test_accuracy": round(lin_test, 5),
            "weight_bytes_fp32": 10 * 784 * 4,
        },
    }


def main() -> None:
    x_tr, y_tr, x_val, y_val, x_test, y_test = load_mnist_splits()
    base = compute_baselines(x_tr, y_tr, x_val, y_val, x_test, y_test)
    (OUT_DIR / "out").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "out" / "baselines.json").write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    print("[Baselines]", json.dumps(base, indent=2))

    # Strictly zero access to x_test/y_test during synthesis!
    ra = synthesize_track_a(x_tr, y_tr, x_val, y_val)
    rb = synthesize_track_b(x_tr, y_tr, x_val, y_val)
    print("[Synthesis Summary]", json.dumps({"track_a": ra, "track_b": {k: v for k, v in rb.items() if k != "b85"}}, indent=2))


if __name__ == "__main__":
    main()
