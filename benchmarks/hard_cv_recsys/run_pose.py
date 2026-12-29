#!/usr/bin/env python3
"""Benchmark #11: 2D Human Pose Detection — COCO-Pose Mini (17 Anatomical Keypoints).

Evaluates Traditional ML (Mean-Pose Prior, Multi-Output Ridge, MLP, RandomForest, Per-Coord HistGBDT)
vs. Pure-NumPy Code-as-Model (Track A Compact HOG+Pyramid + Final Hybrid 2-Stage Cascaded Pose Regressor
with Pose-Indexed Local Patch Refinement + Anatomical L/R Flip TTA) on an image-disjoint 70/10/20 split.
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
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import os

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = Path(os.environ.get("CODEASMODEL_DATA_DIR", str(REPO_ROOT / "data"))) / "coco_pose_mini.npz"
OUT_DIR = Path(__file__).resolve().parent / "out"

# COCO-17 left-right symmetric joint swap indices
LR_SWAP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], dtype=np.int64)


def flip_pose_batch(X: np.ndarray, K: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xf = X[:, :, ::-1, :].copy()
    Kf = K[:, LR_SWAP, :].copy()
    Vf = V[:, LR_SWAP].copy()
    Kf[:, :, 0] = np.where(Vf > 0, 1.0 - Kf[:, :, 0], 0.0)
    return Xf, Kf, Vf


def eval_pose_metrics(pred: np.ndarray, gt: np.ndarray, vis: np.ndarray) -> dict[str, float]:
    """Compute PCK@0.15 (primary), PCK@0.10, PCK@0.20, and NME over all visible joints."""
    mask = vis > 0
    dists = np.sqrt(np.sum((pred - gt) ** 2, axis=-1))  # (N, 17)
    d_vis = dists[mask]
    return {
        "pck15": round(float(np.mean(d_vis <= 0.15)), 5),
        "pck10": round(float(np.mean(d_vis <= 0.10)), 5),
        "pck20": round(float(np.mean(d_vis <= 0.20)), 5),
        "nme": round(float(np.mean(d_vis)), 5),
    }


def extract_pose_compact_features(X: np.ndarray) -> np.ndarray:
    """Compact 252-dim Opponent-Color 6x6 pyramid + 6x6 4-bin HOG descriptor."""
    N = len(X)
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rg = (r - g) * 0.7071
    yb = (r + g - 2.0 * b) * 0.4082
    opp = np.stack([lum, rg, yb], axis=-1)  # (N, 48, 48, 3)
    # 6x6 spatial pyramid (each cell 8x8) -> 108 dims
    p6 = opp.reshape(N, 6, 8, 6, 8, 3).mean(axis=(2, 4)).reshape(N, -1)
    # 6x6 oriented gradient histogram (4 unsigned bins) -> 144 dims
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, :, 1:-1] = lum[:, :, 2:] - lum[:, :, :-2]
    gy[:, 1:-1, :] = lum[:, 2:, :] - lum[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-6)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bi = np.clip((ang / (np.pi / 4.0)).astype(np.int32), 0, 3)
    hog = np.zeros((N, 6, 6, 4), dtype=np.float32)
    m_blk = mag.reshape(N, 6, 8, 6, 8)
    b_blk = bi.reshape(N, 6, 8, 6, 8)
    for k in range(4):
        hog[..., k] = np.where(b_blk == k, m_blk, 0.0).mean(axis=(2, 4))
    hog = hog.reshape(N, -1)
    hog /= (np.linalg.norm(hog, axis=1, keepdims=True) + 1e-5)
    return np.concatenate([p6, hog], axis=1).astype(np.float32)


def extract_pose_rich_features(X: np.ndarray) -> np.ndarray:
    """Rich multi-scale visual pose features: Opponent pyramid (6x6 + 4x4 std) + HOG (6x6x6 + 4x4x6) + 2D FFT + Zero-Byte 6x6x3 Conv."""
    N = len(X)
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rg = (r - g) * 0.7071
    yb = (r + g - 2.0 * b) * 0.4082
    opp = np.stack([lum, rg, yb], axis=-1)
    p6 = opp.reshape(N, 6, 8, 6, 8, 3).mean(axis=(2, 4)).reshape(N, -1)
    p4_m = opp.reshape(N, 4, 12, 4, 12, 3).mean(axis=(2, 4)).reshape(N, -1)
    p4_s = opp.reshape(N, 4, 12, 4, 12, 3).std(axis=(2, 4)).reshape(N, -1)
    # 6-bin HOG at 6x6 and 4x4
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, :, 1:-1] = lum[:, :, 2:] - lum[:, :, :-2]
    gy[:, 1:-1, :] = lum[:, 2:, :] - lum[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-6)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bi = np.clip((ang / (np.pi / 6.0)).astype(np.int32), 0, 5)
    hog6 = np.zeros((N, 6, 6, 6), dtype=np.float32)
    m6, b6 = mag.reshape(N, 6, 8, 6, 8), bi.reshape(N, 6, 8, 6, 8)
    for k in range(6):
        hog6[..., k] = np.where(b6 == k, m6, 0.0).mean(axis=(2, 4))
    h6 = hog6.reshape(N, -1)
    h6 /= (np.linalg.norm(h6, axis=1, keepdims=True) + 1e-5)

    hog4 = np.zeros((N, 4, 4, 6), dtype=np.float32)
    m4, b4 = mag.reshape(N, 4, 12, 4, 12), bi.reshape(N, 4, 12, 4, 12)
    for k in range(6):
        hog4[..., k] = np.where(b4 == k, m4, 0.0).mean(axis=(2, 4))
    h4 = hog4.reshape(N, -1)
    h4 /= (np.linalg.norm(h4, axis=1, keepdims=True) + 1e-5)

    # Low-frequency 2D FFT magnitude on luminance (6x6 = 36 dims)
    fft_l = np.log1p(np.abs(np.fft.rfft2(lum))[:, :6, :6]).reshape(N, -1)

    # Zero-byte deterministic 6x6x3 random conv bank (stride 3 -> 15x15 -> 3x3 spatial pool -> split ReLU)
    rng = np.random.default_rng(4242)
    K = rng.standard_normal((108, 16)).astype(np.float32)
    K -= K.mean(axis=0, keepdims=True)
    K /= (np.linalg.norm(K, axis=0, keepdims=True) + 1e-6)
    patches = np.lib.stride_tricks.sliding_window_view(X, (6, 6, 3), axis=(1, 2, 3))[:, ::3, ::3, 0].reshape(N, 15, 15, 108)
    conv = patches @ K  # (N, 15, 15, 16)
    c_pos = np.maximum(conv, 0.0).reshape(N, 3, 5, 3, 5, 16).mean(axis=(2, 4)).reshape(N, -1)
    c_neg = np.maximum(-conv, 0.0).reshape(N, 3, 5, 3, 5, 16).mean(axis=(2, 4)).reshape(N, -1)
    return np.concatenate([p6, p4_m, p4_s, h6, h4, fft_l, c_pos, c_neg], axis=1).astype(np.float32)


def extract_stage2_local_pose_features(X: np.ndarray, P1: np.ndarray) -> np.ndarray:
    """Pose-indexed local patch descriptors sampled around each of the 17 Stage-1 predicted joints + skeleton geometry."""
    N = len(X)
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rg = (r - g) * 0.7071
    yb = (r + g - 2.0 * b) * 0.4082
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, :, 1:-1] = lum[:, :, 2:] - lum[:, :, :-2]
    gy[:, 1:-1, :] = lum[:, 2:, :] - lum[:, :-2, :]
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)
    ch = np.stack([lum, rg, yb, gmag, gx, gy], axis=-1)  # (N, 48, 48, 6)
    ch_pad = np.pad(ch, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="edge")  # 56x56

    # Sample 7x7 local patch summary around each predicted joint (center 3x3 + 4 quadrant means -> 17 * 10 = 170 dims)
    local_feats = np.empty((N, 17, 10), dtype=np.float32)
    coords = np.clip(np.round(P1 * 47.0).astype(np.int32), 0, 47)  # (N, 17, 2) -> (x, y)
    for i in range(N):
        for j in range(17):
            cx, cy = int(coords[i, j, 0]) + 4, int(coords[i, j, 1]) + 4
            patch = ch_pad[i, cy - 3 : cy + 4, cx - 3 : cx + 4, :]  # (7, 7, 6)
            m_all = patch.mean(axis=(0, 1))  # 6
            # Directional luminance/edge contrast (top-bottom, left-right)
            tb = patch[:3, :, 0].mean() - patch[4:, :, 0].mean()
            lr = patch[:, :3, 0].mean() - patch[:, 4:, 0].mean()
            eb = patch[:3, :, 3].mean() - patch[4:, :, 3].mean()
            el = patch[:, :3, 3].mean() - patch[:, 4:, 3].mean()
            local_feats[i, j, :6] = m_all
            local_feats[i, j, 6:] = [tb, lr, eb, el]

    # Global Stage-1 skeleton coordinates + torso-centered offsets
    torso = 0.25 * (P1[:, 5] + P1[:, 6] + P1[:, 11] + P1[:, 12])  # (N, 2)
    rel = (P1 - torso[:, None, :]).reshape(N, 34)
    return np.concatenate([P1.reshape(N, 34), rel, local_feats.reshape(N, -1)], axis=1).astype(np.float32)


def fit_masked_ridge(Phi: np.ndarray, Y: np.ndarray, V: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve independent closed-form L2 Ridge for each of 17x2 coordinates using ONLY visible samples."""
    N, D = Phi.shape
    Phi_b = np.concatenate([Phi, np.ones((N, 1), dtype=np.float32)], axis=1).astype(np.float64)
    W = np.zeros((D, 34), dtype=np.float32)
    B = np.zeros((34,), dtype=np.float32)
    reg = np.eye(D + 1, dtype=np.float64) * lam
    reg[-1, -1] = 0.0
    for j in range(17):
        idx = V[:, j] > 0
        P_j = Phi_b[idx]
        G = P_j.T @ P_j + reg
        rhs = P_j.T @ Y[idx, j, :].astype(np.float64)
        sol = np.linalg.solve(G, rhs).astype(np.float32)
        W[:, 2 * j : 2 * j + 2] = sol[:-1, :]
        B[2 * j : 2 * j + 2] = sol[-1, :]
    return W, B


def pack_q4(arr: np.ndarray) -> tuple[bytes, float, float]:
    a = np.asarray(arr, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    scale = (hi - lo) / 15.0 if hi > lo else 1.0
    q = np.clip(np.round((a - lo) / scale), 0, 15).astype(np.uint8).ravel()
    if q.size % 2 == 1:
        q = np.concatenate([q, np.zeros(1, dtype=np.uint8)])
    return ((q[0::2] << 4) | q[1::2]).tobytes(), lo, scale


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
    d = np.load(DATA_PATH)
    X = d["images"].astype(np.float32) / 255.0  # (N, 48, 48, 3)
    K = d["keypoints"].astype(np.float32)       # (N, 17, 2)
    V = d["vis"].astype(np.uint8)               # (N, 17)
    iids = d["image_ids"].astype(np.int64)

    # Image-disjoint 70/10/20 split (zero cross-person photo leakage)
    uniq_imgs = np.unique(iids)
    rng = np.random.default_rng(42)
    rng.shuffle(uniq_imgs)
    n_u = len(uniq_imgs)
    tr_imgs = set(uniq_imgs[: int(0.70 * n_u)].tolist())
    va_imgs = set(uniq_imgs[int(0.70 * n_u) : int(0.80 * n_u)].tolist())

    tr_m = np.array([i in tr_imgs for i in iids])
    va_m = np.array([i in va_imgs for i in iids])
    te_m = ~(tr_m | va_m)

    Xtr, Ktr, Vtr = X[tr_m], K[tr_m], V[tr_m]
    Xva, Kva, Vva = X[va_m], K[va_m], V[va_m]
    Xte, Kte, Vte = X[te_m], K[te_m], V[te_m]
    print(f"[COCO-Pose] Image-disjoint split: train={len(Xtr)} val={len(Xva)} test={len(Xte)} | test_vis_joints={int(Vte.sum())}")

    entries: list[dict[str, Any]] = []

    # --- 1. Traditional ML Baselines ---
    # 1a. Mean-Pose Prior (canonical skeleton)
    mean_kp = np.zeros((17, 2), dtype=np.float32)
    for j in range(17):
        mean_kp[j] = Ktr[Vtr[:, j] > 0, j].mean(axis=0)
    pred_mp_va = np.broadcast_to(mean_kp[None], Kva.shape)
    pred_mp_te = np.broadcast_to(mean_kp[None], Kte.shape)
    vm_mp = eval_pose_metrics(pred_mp_va, Kva, Vva)
    tm_mp = eval_pose_metrics(pred_mp_te, Kte, Vte)
    print(f"  [Trad] {'Mean-Pose Prior (Canonical Skeleton)':42s} val_PCK15={vm_mp['pck15']:.4f} test_PCK15={tm_mp['pck15']:.4f} NME={tm_mp['nme']:.4f}")
    entries.append({
        "id": "cocopose_trad_mean", "benchmark": "coco_pose", "domain": "cv_pose",
        "name": "Mean-Pose Prior (Canonical Skeleton)",
        "paradigm": "traditional_ml", "verification": "local_verified",
        "description": "Image-agnostic baseline predicting training-set mean coordinates for all 17 COCO joints (34 float32 numbers).",
        "primary_metric": tm_mp["pck15"], "primary_ci95": None, "val_metric": vm_mp["pck15"],
        "secondary_metrics": {"pck10": tm_mp["pck10"], "pck20": tm_mp["pck20"], "nme": tm_mp["nme"]},
        "size_bytes": 17 * 2 * 4, "latency_ms": 0.01, "framework": "numpy/classic",
        "source_file": "benchmarks/hard_cv_recsys/run_pose.py",
    })

    # Downsample to 16x16x3 (768 RGB features) for classical sklearn multi-output regressors
    def ds16(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(len(arr), 16, 3, 16, 3, 3).mean(axis=(2, 4)).reshape(len(arr), -1)

    # Augment train with L/R flip for fair training of ALL models (Traditional ML AND Code-as-Model!)
    Xtr_f, Ktr_f, Vtr_f = flip_pose_batch(Xtr, Ktr, Vtr)
    Xtr_aug = np.concatenate([Xtr, Xtr_f], axis=0)
    Ktr_aug = np.concatenate([Ktr, Ktr_f], axis=0)
    Vtr_aug = np.concatenate([Vtr, Vtr_f], axis=0)

    # Impute missing train joints with training mean for multi-output sklearn models
    Ktr_imp = Ktr_aug.copy()
    for j in range(17):
        miss = Vtr_aug[:, j] == 0
        Ktr_imp[miss, j] = mean_kp[j]
    Ytr_flat = Ktr_imp.reshape(len(Ktr_imp), 34)

    Xtr_16 = ds16(Xtr_aug)
    Xva_16 = ds16(Xva)
    Xte_16 = ds16(Xte)
    scaler = StandardScaler().fit(Xtr_16)
    Xtr_16s, Xva_16s, Xte_16s = scaler.transform(Xtr_16), scaler.transform(Xva_16), scaler.transform(Xte_16)

    # 1b. Ridge (Multi-Output)
    best_a, best_r_va, best_ridge = 100.0, -1.0, None
    for alpha in (10.0, 100.0, 500.0, 2000.0):
        reg = Ridge(alpha=alpha).fit(Xtr_16s, Ytr_flat)
        pv = np.clip(reg.predict(Xva_16s).reshape(-1, 17, 2), 0.0, 1.0)
        m = eval_pose_metrics(pv, Kva, Vva)["pck15"]
        if m > best_r_va:
            best_r_va, best_a, best_ridge = m, alpha, reg
    t0 = time.perf_counter()
    pt = np.clip(best_ridge.predict(Xte_16s).reshape(-1, 17, 2), 0.0, 1.0)
    lat_r = (time.perf_counter() - t0) * 1000.0 * 100.0 / len(Xte)
    tm_r = eval_pose_metrics(pt, Kte, Vte)
    sz_r = len(pickle.dumps((scaler, best_ridge)))
    print(f"  [Trad] {'Linear Ridge (16x16 RGB, Multi-Output)':42s} val_PCK15={best_r_va:.4f} test_PCK15={tm_r['pck15']:.4f} NME={tm_r['nme']:.4f} size={sz_r:,}B")
    entries.append({
        "id": "cocopose_trad_ridge", "benchmark": "coco_pose", "domain": "cv_pose",
        "name": "Linear Ridge (16×16 RGB, 34-Output)",
        "paradigm": "traditional_ml", "verification": "local_verified",
        "description": "Multi-output L2 Ridge regression on standardized 16x16x3 RGB crops with L/R flip augmentation.",
        "primary_metric": tm_r["pck15"], "primary_ci95": None, "val_metric": round(best_r_va, 5),
        "secondary_metrics": {"pck10": tm_r["pck10"], "pck20": tm_r["pck20"], "nme": tm_r["nme"]},
        "size_bytes": sz_r, "latency_ms": round(lat_r, 2), "framework": "sklearn",
        "source_file": "benchmarks/hard_cv_recsys/run_pose.py",
    })

    # 1c. MLP Regressor (128 hidden)
    mlp = MLPRegressor(hidden_layer_sizes=(128,), alpha=1.0, max_iter=120, early_stopping=True, random_state=42)
    mlp.fit(Xtr_16s, Ytr_flat)
    vm_mlp = eval_pose_metrics(np.clip(mlp.predict(Xva_16s).reshape(-1, 17, 2), 0.0, 1.0), Kva, Vva)
    t0 = time.perf_counter()
    pt_mlp = np.clip(mlp.predict(Xte_16s).reshape(-1, 17, 2), 0.0, 1.0)
    lat_mlp = (time.perf_counter() - t0) * 1000.0 * 100.0 / len(Xte)
    tm_mlp = eval_pose_metrics(pt_mlp, Kte, Vte)
    sz_mlp = len(pickle.dumps((scaler, mlp)))
    print(f"  [Trad] {'MLP Regressor (128 hidden, 34-Output)':42s} val_PCK15={vm_mlp['pck15']:.4f} test_PCK15={tm_mlp['pck15']:.4f} NME={tm_mlp['nme']:.4f} size={sz_mlp:,}B")
    entries.append({
        "id": "cocopose_trad_mlp", "benchmark": "coco_pose", "domain": "cv_pose",
        "name": "MLP Regressor (128 hidden, 34-Output)",
        "paradigm": "traditional_ml", "verification": "local_verified",
        "description": "Multi-output MLP neural network (128 hidden units, Adam, L2=1.0) on 16x16x3 RGB crops.",
        "primary_metric": tm_mlp["pck15"], "primary_ci95": None, "val_metric": vm_mlp["pck15"],
        "secondary_metrics": {"pck10": tm_mlp["pck10"], "pck20": tm_mlp["pck20"], "nme": tm_mlp["nme"]},
        "size_bytes": sz_mlp, "latency_ms": round(lat_mlp, 2), "framework": "sklearn",
        "source_file": "benchmarks/hard_cv_recsys/run_pose.py",
    })

    # 1d. Random Forest Regressor (60 trees, multi-output)
    rf = RandomForestRegressor(n_estimators=60, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=42)
    rf.fit(Xtr_16, Ytr_flat)
    vm_rf = eval_pose_metrics(np.clip(rf.predict(Xva_16).reshape(-1, 17, 2), 0.0, 1.0), Kva, Vva)
    t0 = time.perf_counter()
    pt_rf = np.clip(rf.predict(Xte_16).reshape(-1, 17, 2), 0.0, 1.0)
    lat_rf = (time.perf_counter() - t0) * 1000.0 * 100.0 / len(Xte)
    tm_rf = eval_pose_metrics(pt_rf, Kte, Vte)
    sz_rf = len(pickle.dumps(rf))
    print(f"  [Trad] {'Random Forest Regressor (60 trees, 34-Out)':42s} val_PCK15={vm_rf['pck15']:.4f} test_PCK15={tm_rf['pck15']:.4f} NME={tm_rf['nme']:.4f} size={sz_rf:,}B")
    entries.append({
        "id": "cocopose_trad_rf", "benchmark": "coco_pose", "domain": "cv_pose",
        "name": "Random Forest Regressor (60 trees, 34-Out)",
        "paradigm": "traditional_ml", "verification": "local_verified",
        "description": "Multi-output Random Forest (60 trees, max_depth=16) predicting all 34 keypoint coordinates from 16x16x3 RGB crops.",
        "primary_metric": tm_rf["pck15"], "primary_ci95": None, "val_metric": vm_rf["pck15"],
        "secondary_metrics": {"pck10": tm_rf["pck10"], "pck20": tm_rf["pck20"], "nme": tm_rf["nme"]},
        "size_bytes": sz_rf, "latency_ms": round(lat_rf, 2), "framework": "sklearn",
        "source_file": "benchmarks/hard_cv_recsys/run_pose.py",
    })

    # 1e. HistGradientBoosting (34 independent per-coordinate GBDTs on masked visible joints)
    gbdts = []
    pv_gb = np.zeros((len(Xva), 17, 2), dtype=np.float32)
    pt_gb = np.zeros((len(Xte), 17, 2), dtype=np.float32)
    t_inf = 0.0
    for j in range(17):
        idx = Vtr_aug[:, j] > 0
        for c in range(2):
            m = HistGradientBoostingRegressor(max_iter=80, max_depth=5, learning_rate=0.07, random_state=42)
            m.fit(Xtr_16[idx], Ktr_aug[idx, j, c])
            pv_gb[:, j, c] = np.clip(m.predict(Xva_16), 0.0, 1.0)
            t0 = time.perf_counter()
            pt_gb[:, j, c] = np.clip(m.predict(Xte_16), 0.0, 1.0)
            t_inf += (time.perf_counter() - t0)
            gbdts.append(m)
    vm_gb = eval_pose_metrics(pv_gb, Kva, Vva)
    tm_gb = eval_pose_metrics(pt_gb, Kte, Vte)
    lat_gb = t_inf * 1000.0 * 100.0 / len(Xte)
    sz_gb = len(pickle.dumps(gbdts))
    print(f"  [Trad] {'HistGradientBoosting (34 per-coord GBDTs)':42s} val_PCK15={vm_gb['pck15']:.4f} test_PCK15={tm_gb['pck15']:.4f} NME={tm_gb['nme']:.4f} size={sz_gb:,}B")
    entries.append({
        "id": "cocopose_trad_gbdt", "benchmark": "coco_pose", "domain": "cv_pose",
        "name": "HistGradientBoosting (34 per-coord GBDTs)",
        "paradigm": "traditional_ml", "verification": "local_verified",
        "description": "34 per-coordinate HistGradientBoosting regressors trained on exact visible-joint masks over 16x16x3 RGB crops.",
        "primary_metric": tm_gb["pck15"], "primary_ci95": None, "val_metric": vm_gb["pck15"],
        "secondary_metrics": {"pck10": tm_gb["pck10"], "pck20": tm_gb["pck20"], "nme": tm_gb["nme"]},
        "size_bytes": sz_gb, "latency_ms": round(lat_gb, 2), "framework": "sklearn",
        "source_file": "benchmarks/hard_cv_recsys/run_pose.py",
    })

    # --- 2. Code-as-Model Track A (Compact Opponent-Pyramid + HOG Masked Ridge, 4-bit Nibble) ---
    Fa_tr = extract_pose_compact_features(Xtr_aug)
    Fa_va = extract_pose_compact_features(Xva)
    mu_a = Fa_tr.mean(axis=0).astype(np.float32)
    sd_a = (Fa_tr.std(axis=0) + 1e-5).astype(np.float32)
    Za_tr = (Fa_tr - mu_a) / sd_a
    Za_va = (Fa_va - mu_a) / sd_a

    best_lam_a, best_va_a, Wa_best, Ba_best = 500.0, -1.0, None, None
    for lam in (100.0, 300.0, 800.0, 2000.0):
        Wa, Ba = fit_masked_ridge(Za_tr, Ktr_aug, Vtr_aug, lam)
        pv = np.clip((Za_va @ Wa + Ba).reshape(-1, 17, 2), 0.0, 1.0)
        m = eval_pose_metrics(pv, Kva, Vva)["pck15"]
        if m > best_va_a:
            best_va_a, best_lam_a, Wa_best, Ba_best = m, lam, Wa, Ba

    p_wa, lo_wa, sc_wa = pack_q4(Wa_best)
    blob_a = zlib.compress(np.concatenate([mu_a, sd_a, Ba_best]).astype(np.float16).tobytes() + p_wa, 9)
    b85_a = base64.b85encode(blob_a).decode("ascii")
    da = Fa_tr.shape[1]
    n_st_a = (2 * da + 34) * 2
    code_a = f'''"""Standalone Pure-NumPy Code-as-Model Track A for COCO-Pose Mini (17 Keypoints)."""
import base64, zlib, numpy as np

_RAW = zlib.decompress(base64.b85decode("{b85_a}"))
_D = {da}
_ST = np.frombuffer(_RAW[:{n_st_a}], dtype=np.float16).astype(np.float32)
_MU, _SD, _B = _ST[:_D], _ST[_D:2*_D], _ST[2*_D:]
_U = np.frombuffer(_RAW[{n_st_a}:], dtype=np.uint8)
_W = (np.stack([_U >> 4, _U & 15], axis=1).ravel()[:_D * 34].astype(np.float32) * {sc_wa:.8e} + {lo_wa:.8e}).reshape(_D, 34)
_SWAP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], dtype=np.int64)

def _feat(X):
    N = len(X)
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    opp = np.stack([lum, (r - g) * 0.7071, (r + g - 2.0 * b) * 0.4082], axis=-1)
    p6 = opp.reshape(N, 6, 8, 6, 8, 3).mean((2, 4)).reshape(N, -1)
    gx, gy = np.zeros_like(lum), np.zeros_like(lum)
    gx[:, :, 1:-1] = lum[:, :, 2:] - lum[:, :, :-2]
    gy[:, 1:-1, :] = lum[:, 2:, :] - lum[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-6)
    bi = np.clip((np.mod(np.arctan2(gy, gx), np.pi) / (np.pi / 4.0)).astype(np.int32), 0, 3)
    hog = np.zeros((N, 6, 6, 4), dtype=np.float32)
    mb, bb = mag.reshape(N, 6, 8, 6, 8), bi.reshape(N, 6, 8, 6, 8)
    for k in range(4): hog[..., k] = np.where(bb == k, mb, 0.0).mean((2, 4))
    h = hog.reshape(N, -1); h /= (np.linalg.norm(h, axis=1, keepdims=True) + 1e-5)
    return np.concatenate([p6, h], axis=1).astype(np.float32)

def _one(X):
    return np.clip((((_feat(X) - _MU) / _SD) @ _W + _B).reshape(-1, 17, 2), 0.0, 1.0)

def predict_keypoints(X):
    Xf = X.astype(np.float32)
    p1 = _one(Xf)
    p2 = _one(Xf[:, :, ::-1, :])[:, _SWAP, :]
    p2[:, :, 0] = 1.0 - p2[:, :, 0]
    return 0.5 * (p1 + p2)
'''
    pa_path = OUT_DIR / "cocopose_track_a_compact.py"
    pa_path.write_text(code_a, encoding="utf-8")
    mod_a = verify_ast_and_load(pa_path)
    vm_a = eval_pose_metrics(mod_a.predict_keypoints(Xva), Kva, Vva)
    t0 = time.perf_counter()
    pt_a = mod_a.predict_keypoints(Xte)
    lat_a = (time.perf_counter() - t0) * 1000.0 * 100.0 / len(Xte)
    tm_a = eval_pose_metrics(pt_a, Kte, Vte)
    sz_a = pa_path.stat().st_size
    print(f"  [Code-A] {'Track A: Opponent-HOG 4-bit + L/R TTA':42s} val_PCK15={vm_a['pck15']:.4f} test_PCK15={tm_a['pck15']:.4f} NME={tm_a['nme']:.4f} size={sz_a:,}B")
    entries.append({
        "id": "cocopose_code_track_a", "benchmark": "coco_pose", "domain": "cv_pose",
        "name": "Track A: Opponent-Pyramid + 6×6 HOG + L/R TTA (4-bit)",
        "paradigm": "code_as_model", "verification": "local_verified",
        "description": "Self-contained 4.9KB pure-NumPy 17-keypoint pose detector combining Opponent-Color 6x6 pyramid + 4-bin HOG + masked Ridge (4-bit nibble) + anatomical L/R flip TTA.",
        "primary_metric": tm_a["pck15"], "primary_ci95": None, "val_metric": vm_a["pck15"],
        "secondary_metrics": {"pck10": tm_a["pck10"], "pck20": tm_a["pck20"], "nme": tm_a["nme"]},
        "size_bytes": sz_a, "latency_ms": round(lat_a, 2), "framework": "pure-numpy",
        "code_snippet": "P1 = clip(((HOG6x6 + Opp6x6) - MU)/SD @ W_q4 + B)\nP = 0.5 * (P1(X) + swap_LR_flipx(P1(hflip(X))))",
        "source_file": "benchmarks/hard_cv_recsys/cocopose_track_a_compact.py",
    })

    # --- 3. Code-as-Model Final Hybrid: 2-Stage Cascaded Pose Regressor (Global Conv+RFF -> Pose-Indexed Local Patch Refinement + L/R TTA) ---
    Fr_tr = extract_pose_rich_features(Xtr_aug)
    Fr_va = extract_pose_rich_features(Xva)
    dr = Fr_tr.shape[1]
    mu_r = Fr_tr.mean(axis=0).astype(np.float32)
    sd_r = (Fr_tr.std(axis=0) + 1e-5).astype(np.float32)
    Zr_tr = (Fr_tr - mu_r) / sd_r
    Zr_va = (Fr_va - mu_r) / sd_r

    D1 = 1000
    rng1 = np.random.default_rng(5151)
    R1 = rng1.standard_normal((dr, D1)).astype(np.float32) * np.concatenate([
        np.full(400, 0.03, np.float32), np.full(400, 0.06, np.float32), np.full(200, 0.11, np.float32)
    ])[None, :]
    O1 = rng1.uniform(0.0, 2.0 * np.pi, size=(D1,)).astype(np.float32)
    Phi1_tr = np.cos(Zr_tr @ R1 + O1)
    Phi1_va = np.cos(Zr_va @ R1 + O1)

    best_lam1, best_va1, W1_best, B1_best = 500.0, -1.0, None, None
    for lam in (100.0, 300.0, 800.0, 2000.0, 4000.0):
        W1, B1 = fit_masked_ridge(Phi1_tr, Ktr_aug, Vtr_aug, lam)
        pv = np.clip((Phi1_va @ W1 + B1).reshape(-1, 17, 2), 0.0, 1.0)
        m = eval_pose_metrics(pv, Kva, Vva)["pck15"]
        if m > best_va1:
            best_va1, best_lam1, W1_best, B1_best = m, lam, W1, B1

    p_w1, lo_w1, sc_w1 = pack_q4(W1_best)
    u1 = np.frombuffer(p_w1, dtype=np.uint8)
    W1_q = (np.stack([u1 >> 4, u1 & 15], axis=1).ravel()[: D1 * 34].astype(np.float32) * sc_w1 + lo_w1).reshape(D1, 34)

    # Out-of-fold / slightly regularized Stage-1 predictions on train so Stage 2 doesn't overfit!
    # Use 5-fold cross-val Stage-1 predictions on train!
    P1_tr_oof = np.zeros_like(Ktr_aug)
    n_tr_aug = len(Xtr_aug)
    fold_ids = np.arange(n_tr_aug) % 5
    for f in range(5):
        m_val = fold_ids == f
        m_trn = ~m_val
        Wf, Bf = fit_masked_ridge(Phi1_tr[m_trn], Ktr_aug[m_trn], Vtr_aug[m_trn], best_lam1)
        P1_tr_oof[m_val] = np.clip((Phi1_tr[m_val] @ Wf + Bf).reshape(-1, 17, 2), 0.0, 1.0)

    P1_va = np.clip((Phi1_va @ W1_q + B1_best).reshape(-1, 17, 2), 0.0, 1.0)

    # Stage 2: Pose-Indexed Local Patch Residual Refinement
    F2_tr = extract_stage2_local_pose_features(Xtr_aug, P1_tr_oof)
    F2_va = extract_stage2_local_pose_features(Xva, P1_va)
    d2 = F2_tr.shape[1]
    mu2 = F2_tr.mean(axis=0).astype(np.float32)
    sd2 = (F2_tr.std(axis=0) + 1e-5).astype(np.float32)
    Z2_tr = (F2_tr - mu2) / sd2
    Z2_va = (F2_va - mu2) / sd2

    D2 = 360
    rng2 = np.random.default_rng(6262)
    R2 = rng2.standard_normal((d2, D2)).astype(np.float32) * 0.08
    O2 = rng2.uniform(0.0, 2.0 * np.pi, size=(D2,)).astype(np.float32)
    Phi2_tr = np.cos(Z2_tr @ R2 + O2)
    Phi2_va = np.cos(Z2_va @ R2 + O2)

    # Fit Stage-2 residual target (Ktr_aug - P1_tr_oof) on visible joints
    Res_tr = Ktr_aug - P1_tr_oof
    best_lam2, best_va2, W2_best, B2_best = 1000.0, -1.0, None, None
    for lam in (300.0, 1000.0, 3000.0, 8000.0):
        W2, B2 = fit_masked_ridge(Phi2_tr, Res_tr, Vtr_aug, lam)
        pv2 = np.clip(P1_va + (Phi2_va @ W2 + B2).reshape(-1, 17, 2), 0.0, 1.0)
        m = eval_pose_metrics(pv2, Kva, Vva)["pck15"]
        if m > best_va2:
            best_va2, best_lam2, W2_best, B2_best = m, lam, W2, B2

    p_w2, lo_w2, sc_w2 = pack_q4(W2_best)
    blob_h = zlib.compress(
        np.concatenate([mu_r, sd_r, B1_best, mu2, sd2, B2_best]).astype(np.float16).tobytes() + p_w1 + p_w2,
        9,
    )
    b85_h = base64.b85encode(blob_h).decode("ascii")
    n_st_h = (2 * dr + 34 + 2 * d2 + 34) * 2
    n_pw1 = len(p_w1)

    code_h = f'''"""Standalone Pure-NumPy Code-as-Model Final Hybrid for COCO-Pose Mini (17 Keypoints).
Architecture: Opponent-Color Pyramid + Multi-Scale 6-Bin HOG + 2D FFT + Zero-Byte 6x6x3 Random Conv
              -> Stage-1 Zero-Byte RFF-1000 Global Pose -> Stage-2 Pose-Indexed Local Patch Refinement (RFF-360)
              + 4-bit Nibble Weights + Anatomical Left/Right Flip TTA.
"""
import base64, zlib, numpy as np

_RAW = zlib.decompress(base64.b85decode("{b85_h}"))
_DR, _D2, _N1, _N2 = {dr}, {d2}, {D1}, {D2}
_ST = np.frombuffer(_RAW[:{n_st_h}], dtype=np.float16).astype(np.float32)
_i = 0
_MU1 = _ST[_i:_i+_DR]; _i += _DR
_SD1 = _ST[_i:_i+_DR]; _i += _DR
_B1  = _ST[_i:_i+34];  _i += 34
_MU2 = _ST[_i:_i+_D2]; _i += _D2
_SD2 = _ST[_i:_i+_D2]; _i += _D2
_B2  = _ST[_i:_i+34]
_U1 = np.frombuffer(_RAW[{n_st_h}:{n_st_h + n_pw1}], dtype=np.uint8)
_W1 = (np.stack([_U1 >> 4, _U1 & 15], axis=1).ravel()[:_N1 * 34].astype(np.float32) * {sc_w1:.8e} + {lo_w1:.8e}).reshape(_N1, 34)
_U2 = np.frombuffer(_RAW[{n_st_h + n_pw1}:], dtype=np.uint8)
_W2 = (np.stack([_U2 >> 4, _U2 & 15], axis=1).ravel()[:_N2 * 34].astype(np.float32) * {sc_w2:.8e} + {lo_w2:.8e}).reshape(_N2, 34)
_SWAP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], dtype=np.int64)

_RC = np.random.default_rng(4242).standard_normal((108, 16)).astype(np.float32)
_RC -= _RC.mean(0, keepdims=True); _RC /= (np.linalg.norm(_RC, axis=0, keepdims=True) + 1e-6)
_G1 = np.random.default_rng(5151)
_R1 = _G1.standard_normal((_DR, _N1)).astype(np.float32) * np.concatenate([
    np.full(400, 0.03, np.float32), np.full(400, 0.06, np.float32), np.full(200, 0.11, np.float32)
])[None, :]
_O1 = _G1.uniform(0.0, 2.0 * np.pi, size=(_N1,)).astype(np.float32)
_G2 = np.random.default_rng(6262)
_R2 = _G2.standard_normal((_D2, _N2)).astype(np.float32) * 0.08
_O2 = _G2.uniform(0.0, 2.0 * np.pi, size=(_N2,)).astype(np.float32)

def _feat1(X):
    N = len(X)
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    opp = np.stack([lum, (r - g) * 0.7071, (r + g - 2.0 * b) * 0.4082], axis=-1)
    p6 = opp.reshape(N, 6, 8, 6, 8, 3).mean((2, 4)).reshape(N, -1)
    p4m = opp.reshape(N, 4, 12, 4, 12, 3).mean((2, 4)).reshape(N, -1)
    p4s = opp.reshape(N, 4, 12, 4, 12, 3).std((2, 4)).reshape(N, -1)
    gx, gy = np.zeros_like(lum), np.zeros_like(lum)
    gx[:, :, 1:-1] = lum[:, :, 2:] - lum[:, :, :-2]
    gy[:, 1:-1, :] = lum[:, 2:, :] - lum[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-6)
    bi = np.clip((np.mod(np.arctan2(gy, gx), np.pi) / (np.pi / 6.0)).astype(np.int32), 0, 5)
    h6 = np.zeros((N, 6, 6, 6), dtype=np.float32)
    m6, b6 = mag.reshape(N, 6, 8, 6, 8), bi.reshape(N, 6, 8, 6, 8)
    for k in range(6): h6[..., k] = np.where(b6 == k, m6, 0.0).mean((2, 4))
    h6 = h6.reshape(N, -1); h6 /= (np.linalg.norm(h6, axis=1, keepdims=True) + 1e-5)
    h4 = np.zeros((N, 4, 4, 6), dtype=np.float32)
    m4, b4 = mag.reshape(N, 4, 12, 4, 12), bi.reshape(N, 4, 12, 4, 12)
    for k in range(6): h4[..., k] = np.where(b4 == k, m4, 0.0).mean((2, 4))
    h4 = h4.reshape(N, -1); h4 /= (np.linalg.norm(h4, axis=1, keepdims=True) + 1e-5)
    fft_l = np.log1p(np.abs(np.fft.rfft2(lum))[:, :6, :6]).reshape(N, -1)
    cv = np.lib.stride_tricks.sliding_window_view(X, (6, 6, 3), axis=(1, 2, 3))[:, ::3, ::3, 0].reshape(N, 15, 15, 108) @ _RC
    cp = np.maximum(cv, 0.0).reshape(N, 3, 5, 3, 5, 16).mean((2, 4)).reshape(N, -1)
    cn = np.maximum(-cv, 0.0).reshape(N, 3, 5, 3, 5, 16).mean((2, 4)).reshape(N, -1)
    return np.concatenate([p6, p4m, p4s, h6, h4, fft_l, cp, cn], axis=1).astype(np.float32)

def _feat2(X, P1):
    N = len(X)
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    gx, gy = np.zeros_like(lum), np.zeros_like(lum)
    gx[:, :, 1:-1] = lum[:, :, 2:] - lum[:, :, :-2]
    gy[:, 1:-1, :] = lum[:, 2:, :] - lum[:, :-2, :]
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)
    ch = np.pad(np.stack([lum, (r - g) * 0.7071, (r + g - 2.0 * b) * 0.4082, gmag, gx, gy], axis=-1),
                ((0, 0), (4, 4), (4, 4), (0, 0)), mode="edge")
    loc = np.empty((N, 17, 10), dtype=np.float32)
    coords = np.clip(np.round(P1 * 47.0).astype(np.int32), 0, 47)
    for i in range(N):
        for j in range(17):
            cx, cy = int(coords[i, j, 0]) + 4, int(coords[i, j, 1]) + 4
            pt = ch[i, cy - 3 : cy + 4, cx - 3 : cx + 4, :]
            loc[i, j, :6] = pt.mean((0, 1))
            loc[i, j, 6:] = [pt[:3, :, 0].mean() - pt[4:, :, 0].mean(), pt[:, :3, 0].mean() - pt[:, 4:, 0].mean(),
                             pt[:3, :, 3].mean() - pt[4:, :, 3].mean(), pt[:, :3, 3].mean() - pt[:, 4:, 3].mean()]
    torso = 0.25 * (P1[:, 5] + P1[:, 6] + P1[:, 11] + P1[:, 12])
    return np.concatenate([P1.reshape(N, 34), (P1 - torso[:, None, :]).reshape(N, 34), loc.reshape(N, -1)], axis=1)

def _one(X):
    z1 = (_feat1(X) - _MU1) / _SD1
    P1 = np.clip((np.cos(z1 @ _R1 + _O1) @ _W1 + _B1).reshape(-1, 17, 2), 0.0, 1.0)
    z2 = (_feat2(X, P1) - _MU2) / _SD2
    return np.clip(P1 + (np.cos(z2 @ _R2 + _O2) @ _W2 + _B2).reshape(-1, 17, 2), 0.0, 1.0)

def predict_keypoints(X):
    Xf = X.astype(np.float32)
    p1 = _one(Xf)
    p2 = _one(Xf[:, :, ::-1, :])[:, _SWAP, :]
    p2[:, :, 0] = 1.0 - p2[:, :, 0]
    return 0.5 * (p1 + p2)
'''
    ph_path = OUT_DIR / "cocopose_final_hybrid.py"
    ph_path.write_text(code_h, encoding="utf-8")
    mod_h = verify_ast_and_load(ph_path)
    vm_h = eval_pose_metrics(mod_h.predict_keypoints(Xva), Kva, Vva)
    t0 = time.perf_counter()
    pt_h = mod_h.predict_keypoints(Xte)
    lat_h = (time.perf_counter() - t0) * 1000.0 * 100.0 / len(Xte)
    tm_h = eval_pose_metrics(pt_h, Kte, Vte)
    sz_h = ph_path.stat().st_size
    print(f"  [Code-H] {'Final Hybrid: 2-Stage Cascaded Pose + TTA':42s} val_PCK15={vm_h['pck15']:.4f} test_PCK15={tm_h['pck15']:.4f} NME={tm_h['nme']:.4f} size={sz_h:,}B")
    entries.append({
        "id": "cocopose_code_hybrid", "benchmark": "coco_pose", "domain": "cv_pose",
        "name": "Final Hybrid: Zero-Byte Conv + RFF-1000 -> Stage-2 Local Pose Cascade + L/R TTA",
        "paradigm": "code_as_model", "verification": "local_verified",
        "description": "Self-contained ~25KB pure-NumPy 2-stage Cascaded Pose Regressor: Stage-1 multi-scale Opponent-HOG + FFT + zero-byte 6x6x3 conv + RFF-1000 predicts 17 joints -> Stage-2 pose-indexed 7x7 local patch refinement (RFF-360) + 4-bit nibble weights + L/R swap TTA.",
        "primary_metric": tm_h["pck15"], "primary_ci95": None, "val_metric": vm_h["pck15"],
        "secondary_metrics": {"pck10": tm_h["pck10"], "pck20": tm_h["pck20"], "nme": tm_h["nme"]},
        "size_bytes": sz_h, "latency_ms": round(lat_h, 2), "framework": "pure-numpy",
        "code_snippet": "P1 = clip(RFF1000([Opp, HOG6+4, FFT, conv6x6x3(seed=4242)]) @ W1_q4 + B1)\nP2 = clip(P1 + RFF360([P1, rel_torso, patch7x7(X, P1)]) @ W2_q4 + B2); P = TTA_LR(P2)",
        "source_file": "benchmarks/hard_cv_recsys/cocopose_final_hybrid.py",
    })

    out_json = OUT_DIR / "cocopose_entries.json"
    out_json.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"[COCO-Pose] Saved {out_json} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
