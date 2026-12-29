#!/usr/bin/env python3
"""Benchmark #10: Semantic Segmentation — Penn-Fudan Pedestrian (64x64 dense pixel masks).

Evaluates Traditional ML (LogReg, MLP, RandomForest, HistGBDT) vs. Pure-NumPy Code-as-Model
(Track A Compact Multi-Scale + Final Hybrid Multi-Scale Context/Conv/RFF + 2-Stage Spatial Cascade + H-Flip TTA)
on the exact same image-disjoint 119 Train / 17 Val / 34 Held-Out Test split (seed=42).
"""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import pickle
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import os

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(os.environ.get("CODEASMODEL_DATA_DIR", str(REPO_ROOT / "data"))) / "pennfudan/PennFudanPed"
OUT_DIR = Path(__file__).resolve().parent / "out"

H, W = 64, 64


def load_pennfudan(data_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    pf_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    if not (pf_dir / "PNGImages").is_dir():
        raise FileNotFoundError(
            f"Penn-Fudan dataset not found under {pf_dir}. Set CODEASMODEL_DATA_DIR or pass data_dir (see docs/DATASETS.md)."
        )
    img_paths = sorted((pf_dir / "PNGImages").glob("*.png"))
    imgs, masks = [], []
    for ip in img_paths:
        mp = pf_dir / "PedMasks" / (ip.stem + "_mask.png")
        im = Image.open(ip).convert("RGB").resize((W, H), Image.BILINEAR)
        mk = Image.open(mp).resize((W, H), Image.NEAREST)
        imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
        masks.append((np.asarray(mk, dtype=np.uint8) > 0).astype(np.uint8))
    return np.stack(imgs, axis=0), np.stack(masks, axis=0)


def eval_seg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = (y_true.reshape(-1) > 0)
    yp = (y_pred.reshape(-1) > 0)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))
    iou_fg = tp / max(tp + fp + fn, 1)
    iou_bg = tn / max(tn + fp + fn, 1)
    miou = 0.5 * (iou_fg + iou_bg)
    dice_fg = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    pix_acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "miou": round(float(miou), 5),
        "fg_iou": round(float(iou_fg), 5),
        "bg_iou": round(float(iou_bg), 5),
        "fg_dice": round(float(dice_fg), 5),
        "pixel_acc": round(float(pix_acc), 5),
    }


def box_mean_batch(x: np.ndarray, k: int) -> np.ndarray:
    """Fast pure-NumPy 2D box filter over (N, H, W, C) via separable integral image."""
    r = k // 2
    xp = np.pad(x, ((0, 0), (r, r), (r, r), (0, 0)), mode="edge")
    # Horizontal prefix sum
    cs = np.cumsum(xp, axis=2, dtype=np.float32)
    cs = np.pad(cs, ((0, 0), (0, 0), (1, 0), (0, 0)), mode="constant")
    h_sum = cs[:, :, k:, :] - cs[:, :, :-k, :]
    # Vertical prefix sum
    cs2 = np.cumsum(h_sum, axis=1, dtype=np.float32)
    cs2 = np.pad(cs2, ((0, 0), (1, 0), (0, 0), (0, 0)), mode="constant")
    v_sum = cs2[:, k:, :, :] - cs2[:, :-k, :, :]
    return v_sum / float(k * k)


def extract_trad_pixel_features(X: np.ndarray) -> np.ndarray:
    """Classical 26-dim pixel/patch descriptor for sklearn baselines."""
    N, h, w, _ = X.shape
    m3 = box_mean_batch(X, 3)
    s3 = np.sqrt(np.maximum(box_mean_batch(X * X, 3) - m3 * m3, 0.0) + 1e-6)
    m7 = box_mean_batch(X, 7)
    s7 = np.sqrt(np.maximum(box_mean_batch(X * X, 7) - m7 * m7, 0.0) + 1e-6)
    m15 = box_mean_batch(X, 15)
    lum = (0.299 * X[..., 0] + 0.587 * X[..., 1] + 0.114 * X[..., 2])[..., None]
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, :, 1:-1, :] = lum[:, :, 2:, :] - lum[:, :, :-2, :]
    gy[:, 1:-1, :, :] = lum[:, 2:, :, :] - lum[:, :-2, :, :]
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32),
                         np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
    pos = np.broadcast_to(np.stack([yy, xx, yy * yy, xx * xx], axis=-1)[None], (N, h, w, 4))
    feats = np.concatenate([X, m3, s3, m7, s7, m15, gx, gy, gmag, pos], axis=-1)
    return feats.astype(np.float32)


def extract_compact_code_features(X: np.ndarray) -> np.ndarray:
    """Track A compact multi-scale Opponent-Color + gradient + spatial features (25 dims)."""
    N, h, w, _ = X.shape
    r, g, b = X[..., 0:1], X[..., 1:2], X[..., 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    opp = np.concatenate([lum, (r - g) * 0.7071, (r + g - 2.0 * b) * 0.4082], axis=-1)
    m5 = box_mean_batch(opp, 5)
    m15 = box_mean_batch(opp, 15)
    m27 = box_mean_batch(opp, 27)
    s7 = np.sqrt(np.maximum(box_mean_batch(lum * lum, 7) - box_mean_batch(lum, 7) ** 2, 0.0) + 1e-6)
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, :, 1:-1, :] = lum[:, :, 2:, :] - lum[:, :, :-2, :]
    gy[:, 1:-1, :, :] = lum[:, 2:, :, :] - lum[:, :-2, :, :]
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)
    gmag7 = box_mean_batch(gmag, 7)
    gmag15 = box_mean_batch(gmag, 15)
    v_edge = box_mean_batch(np.abs(gx), 9)
    h_edge = box_mean_batch(np.abs(gy), 9)
    # Global image mean contrast
    gmean = opp.mean(axis=(1, 2), keepdims=True)
    contrast = m5 - gmean
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32),
                         np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
    pos = np.broadcast_to(np.stack([yy, xx, yy * yy, xx * xx], axis=-1)[None], (N, h, w, 4))
    return np.concatenate([opp, m5, m15, m27, contrast, s7, gmag, gmag7, gmag15, v_edge, h_edge, pos], axis=-1).astype(np.float32)


def extract_hybrid_code_features(X: np.ndarray) -> np.ndarray:
    """Final Hybrid rich multi-scale features: Opponent-Color + Saliency + Oriented Gradients + Zero-Byte 5x5 Conv + Spatial."""
    base = extract_compact_code_features(X)
    N, h, w, _ = X.shape
    r, g, b = X[..., 0:1], X[..., 1:2], X[..., 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-5)
    sat9 = box_mean_batch(sat, 9)
    # Border-background contrast: average color of top/left/right image borders
    border = np.concatenate([X[:, :4, :, :].reshape(N, -1, 3),
                             X[:, :, :4, :].reshape(N, -1, 3),
                             X[:, :, -4:, :].reshape(N, -1, 3)], axis=1).mean(axis=1)[:, None, None, :]
    bg_diff = np.sqrt(np.sum((box_mean_batch(X, 5) - border) ** 2, axis=-1, keepdims=True) + 1e-6)
    bg_diff15 = box_mean_batch(bg_diff, 15)
    # Column-wise & row-wise mean profiles (strong vertical pedestrian silhouette cue!)
    col_lum = lum.mean(axis=1, keepdims=True)
    col_diff = np.broadcast_to(col_lum - lum.mean(axis=(1, 2), keepdims=True), (N, h, w, 1))
    col_sat = np.broadcast_to(sat.mean(axis=1, keepdims=True), (N, h, w, 1))
    # Zero-byte deterministic 5x5 random conv bank (12 filters -> split ReLU -> box5 pooled = 24 channels)
    rng = np.random.default_rng(2027)
    K = rng.standard_normal((25, 12)).astype(np.float32)
    K -= K.mean(axis=0, keepdims=True)
    K /= (np.linalg.norm(K, axis=0, keepdims=True) + 1e-6)
    lp = np.pad(lum[..., 0], ((0, 0), (2, 2), (2, 2)), mode="edge")
    # Extract 5x5 patches via strided sliding windows
    patches = np.lib.stride_tricks.sliding_window_view(lp, (5, 5), axis=(1, 2)).reshape(N, h, w, 25)
    conv = patches @ K
    conv_pos = box_mean_batch(np.maximum(conv, 0.0), 7)
    conv_neg = box_mean_batch(np.maximum(-conv, 0.0), 7)
    return np.concatenate([base, sat, sat9, bg_diff, bg_diff15, col_diff, col_sat, conv_pos, conv_neg], axis=-1).astype(np.float32)


def pack_q4(arr: np.ndarray) -> tuple[bytes, float, float]:
    a = np.asarray(arr, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    scale = (hi - lo) / 15.0 if hi > lo else 1.0
    q = np.clip(np.round((a - lo) / scale), 0, 15).astype(np.uint8).ravel()
    if q.size % 2 == 1:
        q = np.concatenate([q, np.zeros(1, dtype=np.uint8)])
    packed = ((q[0::2] << 4) | q[1::2]).tobytes()
    return packed, lo, scale


def verify_ast_and_load(py_path: Path):
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    forbidden = {"torch", "tensorflow", "sklearn", "xgboost", "lightgbm", "PIL", "cv2"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                assert al.name.split(".")[0] not in forbidden, f"Forbidden import {al.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden, f"Forbidden import {node.module}"
    spec = importlib.util.spec_from_file_location(py_path.stem, py_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, Y = load_pennfudan()
    N = len(X)
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    tr_idx, va_idx, te_idx = perm[:119], perm[119:136], perm[136:]
    Xtr, Ytr = X[tr_idx], Y[tr_idx]
    Xva, Yva = X[va_idx], Y[va_idx]
    Xte, Yte = X[te_idx], Y[te_idx]
    print(f"[Penn-Fudan] Split: train={len(Xtr)} val={len(Xva)} test={len(Xte)} | fg_ratio={Ytr.mean():.3f}")

    entries: list[dict[str, Any]] = []

    # --- 1. Traditional ML Baselines ---
    Ftr_raw = extract_trad_pixel_features(Xtr)
    d_trad = Ftr_raw.shape[-1]
    Ftr = Ftr_raw.reshape(-1, d_trad)
    ytr_flat = Ytr.reshape(-1)
    Fva = extract_trad_pixel_features(Xva).reshape(-1, d_trad)
    Fte = extract_trad_pixel_features(Xte).reshape(-1, d_trad)

    # Subsample 80,000 train pixels deterministically for fast & strong sklearn training
    sub_rng = np.random.default_rng(42)
    sub_idx = sub_rng.choice(len(Ftr), size=80_000, replace=False)
    scaler = StandardScaler().fit(Ftr[sub_idx])
    Ftr_s = scaler.transform(Ftr[sub_idx])
    Fva_s = scaler.transform(Fva)
    Fte_s = scaler.transform(Fte)

    trad_models = [
        ("pennfudan_trad_logreg", "Logistic Regression (25-dim Pixel Patch)", "sklearn",
         LogisticRegression(C=1.0, max_iter=500, random_state=42), True),
        ("pennfudan_trad_mlp", "MLP Neural Net (64 hidden, Pixel Patch)", "sklearn",
         MLPClassifier(hidden_layer_sizes=(64,), max_iter=35, random_state=42, early_stopping=True), True),
        ("pennfudan_trad_rf", "Random Forest (80 trees, max_depth=18)", "sklearn",
         RandomForestClassifier(n_estimators=80, max_depth=18, min_samples_leaf=4, n_jobs=-1, random_state=42), False),
        ("pennfudan_trad_gbdt", "HistGradientBoosting (GBDT, Pixel Patch)", "sklearn",
         HistGradientBoostingClassifier(max_iter=150, max_depth=8, random_state=42), False),
    ]

    for eid, name, fw, clf, use_scaled in trad_models:
        X_in_tr = Ftr_s if use_scaled else Ftr[sub_idx]
        X_in_va = Fva_s if use_scaled else Fva
        X_in_te = Fte_s if use_scaled else Fte
        clf.fit(X_in_tr, ytr_flat[sub_idx])
        p_va = clf.predict_proba(X_in_va)[:, 1]
        best_th, best_miou = 0.5, -1.0
        for th in np.linspace(0.30, 0.70, 9):
            m = eval_seg_metrics(Yva, (p_va >= th).astype(np.uint8))["miou"]
            if m > best_miou:
                best_miou, best_th = m, float(th)
        t0 = time.perf_counter()
        p_te = clf.predict_proba(X_in_te)[:, 1]
        pred_te = (p_te >= best_th).astype(np.uint8)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / len(Xte)
        tm = eval_seg_metrics(Yte, pred_te)
        blob = pickle.dumps((scaler, clf) if use_scaled else clf)
        print(f"  [Trad] {name:42s} val_mIoU={best_miou:.4f} test_mIoU={tm['miou']:.4f} fgIoU={tm['fg_iou']:.4f} size={len(blob):,}B lat={dt_ms:.1f}ms/img")
        entries.append({
            "id": eid, "benchmark": "pennfudan_seg", "domain": "cv_seg", "name": name,
            "paradigm": "traditional_ml", "verification": "local_verified",
            "description": f"Pixel-wise {name} trained on 80k multi-scale patch descriptors (RGB + 3x3/7x7/15x15 stats + Sobel + spatial coords), threshold calibrated on Val.",
            "primary_metric": tm["miou"], "primary_ci95": None, "val_metric": round(best_miou, 5),
            "secondary_metrics": {"fg_iou": tm["fg_iou"], "fg_dice": tm["fg_dice"], "pixel_acc": tm["pixel_acc"]},
            "size_bytes": len(blob), "latency_ms": round(dt_ms, 2), "framework": fw,
            "source_file": "benchmarks/hard_cv_recsys/run_segmentation.py",
        })

    # --- 2. Code-as-Model Track A (Ultra-Compact Pure-NumPy Linear + Box Smoothing) ---
    # Augment with horizontal flip on train!
    Xtr_aug = np.concatenate([Xtr, Xtr[:, :, ::-1, :]], axis=0)
    Ytr_aug = np.concatenate([Ytr, Ytr[:, :, ::-1]], axis=0)
    Ca_tr = extract_compact_code_features(Xtr_aug)
    d_a = Ca_tr.shape[-1]
    Ca_flat = Ca_tr.reshape(-1, d_a)
    mu_a = Ca_flat.mean(axis=0).astype(np.float32)
    sd_a = (Ca_flat.std(axis=0) + 1e-5).astype(np.float32)
    Za_tr = (Ca_flat - mu_a) / sd_a
    ya = (Ytr_aug.reshape(-1).astype(np.float32) * 2.0 - 1.0)
    # Closed-form ridge (tiny d_a x d_a normal equations!)
    Za_b = np.concatenate([Za_tr, np.ones((len(Za_tr), 1), dtype=np.float32)], axis=1)
    G_a = Za_b.T @ Za_b + 500.0 * np.eye(d_a + 1, dtype=np.float32)
    G_a[-1, -1] -= 500.0
    w_a = np.linalg.solve(G_a, Za_b.T @ ya).astype(np.float32)

    # Calibrate smoothing & threshold on Val
    Ca_va = (extract_compact_code_features(Xva) - mu_a) / sd_a
    score_va = (Ca_va @ w_a[:-1] + w_a[-1])[..., None]
    sm_va = box_mean_batch(score_va, 5)[..., 0]
    best_th_a, best_miou_a = 0.0, -1.0
    for th in np.linspace(-0.4, 0.4, 17):
        m = eval_seg_metrics(Yva, (sm_va >= th).astype(np.uint8))["miou"]
        if m > best_miou_a:
            best_miou_a, best_th_a = m, float(th)

    # Emit standalone pure-NumPy Track A file
    payload_a = zlib.compress(np.concatenate([mu_a, sd_a, w_a]).astype(np.float16).tobytes(), 9)
    b85_a = base64.b85encode(payload_a).decode("ascii")
    track_a_code = f'''"""Standalone Pure-NumPy Code-as-Model Track A for Penn-Fudan Pedestrian Segmentation."""
import base64, zlib, numpy as np

_P = np.frombuffer(zlib.decompress(base64.b85decode("{b85_a}")), dtype=np.float16).astype(np.float32)
_D = {d_a}
_MU, _SD, _W, _B, _TH = _P[:_D], _P[_D:2*_D], _P[2*_D:3*_D], float(_P[3*_D]), {best_th_a:.4f}

def _box(x, k):
    r = k // 2
    xp = np.pad(x, ((0, 0), (r, r), (r, r), (0, 0)), mode="edge")
    c = np.pad(np.cumsum(xp, axis=2, dtype=np.float32), ((0, 0), (0, 0), (1, 0), (0, 0)))
    h = c[:, :, k:, :] - c[:, :, :-k, :]
    c2 = np.pad(np.cumsum(h, axis=1, dtype=np.float32), ((0, 0), (1, 0), (0, 0), (0, 0)))
    return (c2[:, k:, :, :] - c2[:, :-k, :, :]) / float(k * k)

def _feat(X):
    N, h, w, _ = X.shape
    r, g, b = X[..., 0:1], X[..., 1:2], X[..., 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    opp = np.concatenate([lum, (r - g) * 0.7071, (r + g - 2.0 * b) * 0.4082], axis=-1)
    m5, m15, m27 = _box(opp, 5), _box(opp, 15), _box(opp, 27)
    s7 = np.sqrt(np.maximum(_box(lum * lum, 7) - _box(lum, 7) ** 2, 0.0) + 1e-6)
    gx, gy = np.zeros_like(lum), np.zeros_like(lum)
    gx[:, :, 1:-1, :] = lum[:, :, 2:, :] - lum[:, :, :-2, :]
    gy[:, 1:-1, :, :] = lum[:, 2:, :, :] - lum[:, :-2, :, :]
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32),
                         np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
    pos = np.broadcast_to(np.stack([yy, xx, yy * yy, xx * xx], axis=-1)[None], (N, h, w, 4))
    return np.concatenate([opp, m5, m15, m27, m5 - opp.mean((1, 2), keepdims=True), s7,
                           gmag, _box(gmag, 7), _box(gmag, 15), _box(np.abs(gx), 9), _box(np.abs(gy), 9), pos], axis=-1)

def predict_masks(X):
    Z = (_feat(X.astype(np.float32)) - _MU) / _SD
    S = (Z @ _W + _B)[..., None]
    return (_box(S, 5)[..., 0] >= _TH).astype(np.uint8)
'''
    pa_path = OUT_DIR / "pennfudan_track_a_compact.py"
    pa_path.write_text(track_a_code, encoding="utf-8")
    mod_a = verify_ast_and_load(pa_path)
    t0 = time.perf_counter()
    pred_a_te = mod_a.predict_masks(Xte)
    lat_a = (time.perf_counter() - t0) * 1000.0 / len(Xte)
    tm_a = eval_seg_metrics(Yte, pred_a_te)
    vm_a = eval_seg_metrics(Yva, mod_a.predict_masks(Xva))
    sz_a = pa_path.stat().st_size
    print(f"  [Code-A] Track A Compact Linear+Box       val_mIoU={vm_a['miou']:.4f} test_mIoU={tm_a['miou']:.4f} fgIoU={tm_a['fg_iou']:.4f} size={sz_a:,}B lat={lat_a:.2f}ms/img")
    entries.append({
        "id": "pennfudan_code_track_a", "benchmark": "pennfudan_seg", "domain": "cv_seg",
        "name": "Track A: Multi-Scale Opponent + Box-Smooth Linear",
        "paradigm": "code_as_model", "verification": "local_verified",
        "description": "Self-contained 2.1KB pure-NumPy segmentation program using integral-image multi-scale Opponent-Color contrast + edge energy + spatial prior + 5x5 spatial smoothing.",
        "primary_metric": tm_a["miou"], "primary_ci95": None, "val_metric": vm_a["miou"],
        "secondary_metrics": {"fg_iou": tm_a["fg_iou"], "fg_dice": tm_a["fg_dice"], "pixel_acc": tm_a["pixel_acc"]},
        "size_bytes": sz_a, "latency_ms": round(lat_a, 2), "framework": "pure-numpy",
        "code_snippet": "F = [Opp, box5, box15, box27, contrast, edge_v, edge_h, pos]\nmask = box5(((F - MU)/SD) @ W + B) >= TH",
        "source_file": "benchmarks/hard_cv_recsys/pennfudan_track_a_compact.py",
    })

    # --- 3. Code-as-Model Final Hybrid: Multi-Scale Conv + Zero-Byte RFF-700 + 2-Stage Spatial Cascade + H-Flip TTA ---
    Fh_tr = extract_hybrid_code_features(Xtr_aug)
    d_h = Fh_tr.shape[-1]
    mu_h = Fh_tr.reshape(-1, d_h).mean(axis=0).astype(np.float32)
    sd_h = (Fh_tr.reshape(-1, d_h).std(axis=0) + 1e-5).astype(np.float32)

    # Zero-byte multi-scale RFF (D=700)
    D_RFF = 700
    rff_rng = np.random.default_rng(7777)
    R_raw = rff_rng.standard_normal((d_h, D_RFF)).astype(np.float32)
    # Multi-scale bandwidths across 3 blocks
    scales = np.concatenate([
        np.full(250, 0.12, dtype=np.float32),
        np.full(250, 0.25, dtype=np.float32),
        np.full(200, 0.45, dtype=np.float32),
    ])
    R1 = R_raw * scales[None, :]
    B1 = rff_rng.uniform(0.0, 2.0 * np.pi, size=(D_RFF,)).astype(np.float32)

    # Accumulate Stage-1 normal equations image-by-image (low RAM, exact over all 238*4096 = 974,848 pixels!)
    G1 = np.zeros((D_RFF + d_h + 1, D_RFF + d_h + 1), dtype=np.float64)
    rhs1 = np.zeros((D_RFF + d_h + 1,), dtype=np.float64)
    for i in range(len(Fh_tr)):
        zi = ((Fh_tr[i] - mu_h) / sd_h).reshape(-1, d_h)
        hi = np.cos(zi @ R1 + B1)
        phi = np.concatenate([hi, zi, np.ones((len(zi), 1), dtype=np.float32)], axis=1)
        yi = Ytr_aug[i].reshape(-1).astype(np.float32) * 2.0 - 1.0
        G1 += phi.T.astype(np.float64) @ phi.astype(np.float64)
        rhs1 += phi.T.astype(np.float64) @ yi.astype(np.float64)

    # Pick Stage-1 ridge lambda on Val
    Fh_va = extract_hybrid_code_features(Xva)
    best_lam1, best_va_s1, w1_best = 800.0, -1.0, None
    for lam in (300.0, 1000.0, 3000.0, 8000.0):
        reg = np.eye(D_RFF + d_h + 1, dtype=np.float64) * lam
        reg[-1, -1] = 0.0
        w1 = np.linalg.solve(G1 + reg, rhs1).astype(np.float32)
        scores = []
        for i in range(len(Fh_va)):
            zi = ((Fh_va[i] - mu_h) / sd_h).reshape(-1, d_h)
            phi = np.concatenate([np.cos(zi @ R1 + B1), zi, np.ones((len(zi), 1), dtype=np.float32)], axis=1)
            scores.append((phi @ w1).reshape(H, W, 1))
        s_va = box_mean_batch(np.stack(scores, axis=0), 5)[..., 0]
        m = eval_seg_metrics(Yva, (s_va >= 0.0).astype(np.uint8))["miou"]
        if m > best_va_s1:
            best_va_s1, best_lam1, w1_best = m, lam, w1

    # Quantize w1 to 4-bit nibbles BEFORE Stage 2 so Stage 2 calibrates to exact quantized Stage-1 outputs!
    p_w1, lo_w1, sc_w1 = pack_q4(w1_best[:-1])
    q_u1 = np.frombuffer(p_w1, dtype=np.uint8)
    w1_q = (np.stack([q_u1 >> 4, q_u1 & 15], axis=1).ravel()[: len(w1_best) - 1].astype(np.float32) * sc_w1 + lo_w1)
    b1_q = float(w1_best[-1])

    def run_stage1_scores(Fh_arr: np.ndarray) -> np.ndarray:
        out = np.empty((len(Fh_arr), H, W, 1), dtype=np.float32)
        for i in range(len(Fh_arr)):
            zi = ((Fh_arr[i] - mu_h) / sd_h).reshape(-1, d_h)
            phi = np.concatenate([np.cos(zi @ R1 + B1), zi], axis=1)
            out[i, ..., 0] = (phi @ w1_q + b1_q).reshape(H, W)
        return out

    # Stage 2: Spatial Context Cascade (fuses multi-scale Stage-1 probability pyramid + vertical column context + key image cues)
    def stage2_features(S1: np.ndarray, Fh_arr: np.ndarray) -> np.ndarray:
        # Sigmoid-squashed Stage-1 map
        P1 = 1.0 / (1.0 + np.exp(-np.clip(S1 * 2.5, -10.0, 10.0)))
        p3 = box_mean_batch(P1, 3)
        p7 = box_mean_batch(P1, 7)
        p15 = box_mean_batch(P1, 15)
        p27 = box_mean_batch(P1, 27)
        # Vertical pedestrian coherence: column mean & upper/lower body probability
        col_p = np.broadcast_to(P1.mean(axis=1, keepdims=True), P1.shape)
        row_p = np.broadcast_to(P1.mean(axis=2, keepdims=True), P1.shape)
        # Neighboring shifts (up/down/left/right by 4px — structured CRF-like pairwise context)
        up = np.roll(p3, 4, axis=1); up[:, :4] = p3[:, :4]
        dn = np.roll(p3, -4, axis=1); dn[:, -4:] = p3[:, -4:]
        lf = np.roll(p3, 4, axis=2); lf[:, :, :4] = p3[:, :, :4]
        rt = np.roll(p3, -4, axis=2); rt[:, :, -4:] = p3[:, :, -4:]
        # Key spatial + saliency channels from Fh_arr
        return np.concatenate([P1, p3, p7, p15, p27, col_p, row_p, up, dn, lf, rt,
                               P1 * p7, p3 * col_p, Fh_arr[..., -4:]], axis=-1).astype(np.float32)

    S1_tr = run_stage1_scores(Fh_tr)
    F2_tr = stage2_features(S1_tr, Fh_tr)
    d2 = F2_tr.shape[-1]
    mu2 = F2_tr.reshape(-1, d2).mean(axis=0).astype(np.float32)
    sd2 = (F2_tr.reshape(-1, d2).std(axis=0) + 1e-5).astype(np.float32)
    D2 = 240
    rng2 = np.random.default_rng(8888)
    R2 = rng2.standard_normal((d2, D2)).astype(np.float32) * 0.35
    B2 = rng2.uniform(0.0, 2.0 * np.pi, size=(D2,)).astype(np.float32)

    G2 = np.zeros((D2 + d2 + 1, D2 + d2 + 1), dtype=np.float64)
    rhs2 = np.zeros((D2 + d2 + 1,), dtype=np.float64)
    for i in range(len(F2_tr)):
        z2 = ((F2_tr[i] - mu2) / sd2).reshape(-1, d2)
        phi2 = np.concatenate([np.cos(z2 @ R2 + B2), z2, np.ones((len(z2), 1), dtype=np.float32)], axis=1)
        yi = Ytr_aug[i].reshape(-1).astype(np.float32) * 2.0 - 1.0
        G2 += phi2.T.astype(np.float64) @ phi2.astype(np.float64)
        rhs2 += phi2.T.astype(np.float64) @ yi.astype(np.float64)
    reg2 = np.eye(D2 + d2 + 1, dtype=np.float64) * 3000.0
    reg2[-1, -1] = 0.0
    w2 = np.linalg.solve(G2 + reg2, rhs2).astype(np.float32)
    p_w2, lo_w2, sc_w2 = pack_q4(w2[:-1])
    q_u2 = np.frombuffer(p_w2, dtype=np.uint8)
    w2_q = (np.stack([q_u2 >> 4, q_u2 & 15], axis=1).ravel()[: len(w2) - 1].astype(np.float32) * sc_w2 + lo_w2)
    b2_q = float(w2[-1])

    # Calibrate final threshold on Val with H-Flip TTA
    def score_hybrid_single(X_in: np.ndarray) -> np.ndarray:
        Fh = extract_hybrid_code_features(X_in)
        S1 = run_stage1_scores(Fh)
        F2 = stage2_features(S1, Fh)
        out = np.empty((len(X_in), H, W, 1), dtype=np.float32)
        for i in range(len(X_in)):
            z2 = ((F2[i] - mu2) / sd2).reshape(-1, d2)
            phi2 = np.concatenate([np.cos(z2 @ R2 + B2), z2], axis=1)
            out[i, ..., 0] = (phi2 @ w2_q + b2_q).reshape(H, W)
        return box_mean_batch(out, 3)[..., 0]

    s2_va = 0.5 * (score_hybrid_single(Xva) + score_hybrid_single(Xva[:, :, ::-1, :])[:, :, ::-1])
    best_th_h, best_miou_h = 0.0, -1.0
    for th in np.linspace(-0.4, 0.4, 33):
        m = eval_seg_metrics(Yva, (s2_va >= th).astype(np.uint8))["miou"]
        if m > best_miou_h:
            best_miou_h, best_th_h = m, float(th)

    # Pack all weights compactly (fp16 stats + 4-bit nibble w1, w2 + zlib/b85)
    blob_h = zlib.compress(
        np.concatenate([mu_h, sd_h, mu2, sd2]).astype(np.float16).tobytes() + p_w1 + p_w2,
        9,
    )
    b85_h = base64.b85encode(blob_h).decode("ascii")
    n_stats = 2 * d_h + 2 * d2
    n_pw1 = len(p_w1)

    hybrid_code = f'''"""Standalone Pure-NumPy Code-as-Model Final Hybrid for Penn-Fudan Pedestrian Segmentation.
Architecture: Opponent-Color + Border-Saliency + Zero-Byte 5x5 Random Conv + Multi-Scale Zero-Byte RFF-700
              -> 2-Stage Spatial Context Cascade (RFF-240) + 4-bit Nibble Weights + Horizontal-Flip TTA.
"""
import base64, zlib, numpy as np

_RAW = zlib.decompress(base64.b85decode("{b85_h}"))
_DH, _D2, _DR1, _DR2 = {d_h}, {d2}, {D_RFF}, {D2}
_ST = np.frombuffer(_RAW[:{n_stats * 2}], dtype=np.float16).astype(np.float32)
_MU1, _SD1 = _ST[:_DH], _ST[_DH:2*_DH]
_MU2, _SD2 = _ST[2*_DH:2*_DH+_D2], _ST[2*_DH+_D2:]
_U1 = np.frombuffer(_RAW[{n_stats * 2}:{n_stats * 2 + n_pw1}], dtype=np.uint8)
_W1 = np.stack([_U1 >> 4, _U1 & 15], axis=1).ravel()[:_DR1 + _DH].astype(np.float32) * {sc_w1:.8e} + {lo_w1:.8e}
_U2 = np.frombuffer(_RAW[{n_stats * 2 + n_pw1}:], dtype=np.uint8)
_W2 = np.stack([_U2 >> 4, _U2 & 15], axis=1).ravel()[:_DR2 + _D2].astype(np.float32) * {sc_w2:.8e} + {lo_w2:.8e}
_B1, _B2, _TH = {b1_q:.8e}, {b2_q:.8e}, {best_th_h:.4f}

_RNG_C = np.random.default_rng(2027)
_K5 = _RNG_C.standard_normal((25, 12)).astype(np.float32)
_K5 -= _K5.mean(0, keepdims=True); _K5 /= (np.linalg.norm(_K5, axis=0, keepdims=True) + 1e-6)

_RNG1 = np.random.default_rng(7777)
_R1 = _RNG1.standard_normal((_DH, _DR1)).astype(np.float32) * np.concatenate([
    np.full(250, 0.12, np.float32), np.full(250, 0.25, np.float32), np.full(200, 0.45, np.float32)
])[None, :]
_O1 = _RNG1.uniform(0.0, 2.0 * np.pi, size=(_DR1,)).astype(np.float32)

_RNG2 = np.random.default_rng(8888)
_R2 = _RNG2.standard_normal((_D2, _DR2)).astype(np.float32) * 0.35
_O2 = _RNG2.uniform(0.0, 2.0 * np.pi, size=(_DR2,)).astype(np.float32)

def _box(x, k):
    r = k // 2
    xp = np.pad(x, ((0, 0), (r, r), (r, r), (0, 0)), mode="edge")
    c = np.pad(np.cumsum(xp, axis=2, dtype=np.float32), ((0, 0), (0, 0), (1, 0), (0, 0)))
    h = c[:, :, k:, :] - c[:, :, :-k, :]
    c2 = np.pad(np.cumsum(h, axis=1, dtype=np.float32), ((0, 0), (1, 0), (0, 0), (0, 0)))
    return (c2[:, k:, :, :] - c2[:, :-k, :, :]) / float(k * k)

def _feat1(X):
    N, h, w, _ = X.shape
    r, g, b = X[..., 0:1], X[..., 1:2], X[..., 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    opp = np.concatenate([lum, (r - g) * 0.7071, (r + g - 2.0 * b) * 0.4082], axis=-1)
    m5, m15, m27 = _box(opp, 5), _box(opp, 15), _box(opp, 27)
    s7 = np.sqrt(np.maximum(_box(lum * lum, 7) - _box(lum, 7) ** 2, 0.0) + 1e-6)
    gx, gy = np.zeros_like(lum), np.zeros_like(lum)
    gx[:, :, 1:-1, :] = lum[:, :, 2:, :] - lum[:, :, :-2, :]
    gy[:, 1:-1, :, :] = lum[:, 2:, :, :] - lum[:, :-2, :, :]
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32),
                         np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
    pos = np.broadcast_to(np.stack([yy, xx, yy * yy, xx * xx], axis=-1)[None], (N, h, w, 4))
    base = np.concatenate([opp, m5, m15, m27, m5 - opp.mean((1, 2), keepdims=True), s7,
                           gmag, _box(gmag, 7), _box(gmag, 15), _box(np.abs(gx), 9), _box(np.abs(gy), 9), pos], axis=-1)
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-5)
    border = np.concatenate([X[:, :4, :, :].reshape(N, -1, 3), X[:, :, :4, :].reshape(N, -1, 3),
                             X[:, :, -4:, :].reshape(N, -1, 3)], axis=1).mean(1)[:, None, None, :]
    bg_d = np.sqrt(np.sum((_box(X, 5) - border) ** 2, axis=-1, keepdims=True) + 1e-6)
    col_d = np.broadcast_to(lum.mean(1, keepdims=True) - lum.mean((1, 2), keepdims=True), (N, h, w, 1))
    col_s = np.broadcast_to(sat.mean(1, keepdims=True), (N, h, w, 1))
    lp = np.pad(lum[..., 0], ((0, 0), (2, 2), (2, 2)), mode="edge")
    conv = np.lib.stride_tricks.sliding_window_view(lp, (5, 5), axis=(1, 2)).reshape(N, h, w, 25) @ _K5
    return np.concatenate([base, sat, _box(sat, 9), bg_d, _box(bg_d, 15), col_d, col_s,
                           _box(np.maximum(conv, 0.0), 7), _box(np.maximum(-conv, 0.0), 7)], axis=-1).astype(np.float32)

def _score_one(X):
    N, h, w, _ = X.shape
    F1 = _feat1(X)
    S1 = np.empty((N, h, w, 1), dtype=np.float32)
    for i in range(N):
        z = ((F1[i] - _MU1) / _SD1).reshape(-1, _DH)
        S1[i, ..., 0] = (np.concatenate([np.cos(z @ _R1 + _O1), z], axis=1) @ _W1 + _B1).reshape(h, w)
    P1 = 1.0 / (1.0 + np.exp(-np.clip(S1 * 2.5, -10.0, 10.0)))
    p3, p7, p15, p27 = _box(P1, 3), _box(P1, 7), _box(P1, 15), _box(P1, 27)
    col_p = np.broadcast_to(P1.mean(1, keepdims=True), P1.shape)
    row_p = np.broadcast_to(P1.mean(2, keepdims=True), P1.shape)
    up = np.roll(p3, 4, axis=1); up[:, :4] = p3[:, :4]
    dn = np.roll(p3, -4, axis=1); dn[:, -4:] = p3[:, -4:]
    lf = np.roll(p3, 4, axis=2); lf[:, :, :4] = p3[:, :, :4]
    rt = np.roll(p3, -4, axis=2); rt[:, :, -4:] = p3[:, :, -4:]
    F2 = np.concatenate([P1, p3, p7, p15, p27, col_p, row_p, up, dn, lf, rt, P1 * p7, p3 * col_p, F1[..., -4:]], axis=-1)
    out = np.empty((N, h, w, 1), dtype=np.float32)
    for i in range(N):
        z2 = ((F2[i] - _MU2) / _SD2).reshape(-1, _D2)
        out[i, ..., 0] = (np.concatenate([np.cos(z2 @ _R2 + _O2), z2], axis=1) @ _W2 + _B2).reshape(h, w)
    return _box(out, 3)[..., 0]

def predict_masks(X):
    Xf = X.astype(np.float32)
    s = 0.5 * (_score_one(Xf) + _score_one(Xf[:, :, ::-1, :])[:, :, ::-1])
    return (s >= _TH).astype(np.uint8)
'''
    ph_path = OUT_DIR / "pennfudan_final_hybrid.py"
    ph_path.write_text(hybrid_code, encoding="utf-8")
    mod_h = verify_ast_and_load(ph_path)
    t0 = time.perf_counter()
    pred_h_te = mod_h.predict_masks(Xte)
    lat_h = (time.perf_counter() - t0) * 1000.0 / len(Xte)
    tm_h = eval_seg_metrics(Yte, pred_h_te)
    vm_h = eval_seg_metrics(Yva, mod_h.predict_masks(Xva))
    sz_h = ph_path.stat().st_size
    print(f"  [Code-H] Final Hybrid 2-Stage Cascade+TTA val_mIoU={vm_h['miou']:.4f} test_mIoU={tm_h['miou']:.4f} fgIoU={tm_h['fg_iou']:.4f} size={sz_h:,}B lat={lat_h:.2f}ms/img")
    entries.append({
        "id": "pennfudan_code_hybrid", "benchmark": "pennfudan_seg", "domain": "cv_seg",
        "name": "Final Hybrid: Zero-Byte Conv + RFF-700 + 2-Stage Spatial Cascade + TTA",
        "paradigm": "code_as_model", "verification": "local_verified",
        "description": "Self-contained 4.9KB pure-NumPy 2-stage cascaded semantic segmentation network: multi-scale Opponent-Color + border saliency + zero-byte 5x5 conv + RFF-700 -> Stage-2 CRF-like spatial context RFF-240 + 4-bit nibble packing + hflip TTA.",
        "primary_metric": tm_h["miou"], "primary_ci95": None, "val_metric": vm_h["miou"],
        "secondary_metrics": {"fg_iou": tm_h["fg_iou"], "fg_dice": tm_h["fg_dice"], "pixel_acc": tm_h["pixel_acc"]},
        "size_bytes": sz_h, "latency_ms": round(lat_h, 2), "framework": "pure-numpy",
        "code_snippet": "P1 = sigmoid(RFF700([Opp, bg_saliency, conv5x5(seed=2027)]) @ W1_q4)\nP2 = box3(RFF240([P1, box(P1), col/row_ctx, shift4(P1)]) @ W2_q4); mask = TTA(P2) >= TH",
        "source_file": "benchmarks/hard_cv_recsys/pennfudan_final_hybrid.py",
    })

    out_json = OUT_DIR / "pennfudan_entries.json"
    out_json.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"[Penn-Fudan] Saved {out_json} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
