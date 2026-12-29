#!/usr/bin/env python3
"""Zero-Leakage Traditional ML vs. Code-as-Model Benchmark Suite for 4 Additional ML Domains:
  6. Tabular Classification : UCI Adult Census Income (48,842 rows, official train/test, ROC-AUC)
  7. Tabular Regression     : California Housing (20,640 rows, 70/10/20 split, R^2 & RMSE)
  8. NLP Text Classification: AG News (120,000 train / 7,600 official test, 4 classes, Accuracy)
  9. Time-Series Sensors    : UCI HAR (10,299 windows, official subject-disjoint train/test, Accuracy)

Every Code-as-Model candidate is emitted as a standalone pure-Python/NumPy `.py` artifact,
AST-audited (zero sklearn/torch/tensorflow/disk/net I/O), and verified on the exact same held-out test set.
"""

from __future__ import annotations

import ast
import base64
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import pickle
import re
import time
from typing import Any
import zlib

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

import os

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(os.environ.get("CODEASMODEL_DATA_DIR", str(REPO_ROOT / "data")))
OUT_DIR = Path(__file__).resolve().parent / "out"
FORBIDDEN_IMPORTS = frozenset({
    "torch", "tensorflow", "keras", "sklearn", "jax", "lightgbm", "xgboost", "catboost",
    "urllib", "requests", "http", "socket", "subprocess", "os", "pathlib",
})


def ast_audit(source: str) -> list[str]:
    issues: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    issues.append(f"Forbidden import: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_IMPORTS:
                issues.append(f"Forbidden from-import: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("open", "__import__", "eval", "exec", "compile"):
                issues.append(f"Forbidden call: {node.func.id}()")
    return issues


def load_mod(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def wilson_ci(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / max(n, 1)
    d = 1.0 + z * z / max(n, 1)
    c = (p + z * z / (2.0 * max(n, 1))) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * max(n, 1))) / max(n, 1)) / d
    return [round(max(0.0, c - h), 5), round(min(1.0, c + h), 5)]


def pack_q4_matrix(W: np.ndarray) -> tuple[bytes, bytes, np.ndarray]:
    """Pack 2D float matrix W (D, C) into fp16 per-col scales + 4-bit nibbles [-7, 7]."""
    W2 = W[:, None] if W.ndim == 1 else W
    sc = (np.max(np.abs(W2), axis=0) / 7.0).astype(np.float32)
    wq = np.clip(np.round(W2 / (sc[None, :] + 1e-12)), -7, 7).astype(np.int8)
    wrec = wq.astype(np.float32) * sc[None, :]
    u4 = (wq + 7).astype(np.uint8).reshape(-1)
    if len(u4) % 2 == 1:
        u4 = np.append(u4, np.uint8(7))
    packed = (u4[0::2] << 4) | u4[1::2]
    return sc.astype(np.float16).tobytes(), packed.tobytes(), (wrec[:, 0] if W.ndim == 1 else wrec)


def pack_q8_vector(w: np.ndarray) -> tuple[bytes, bytes, np.ndarray]:
    """Pack 1D float vector w (D,) into fp16 scale + int8 [-127, 127]."""
    sc = np.array([float(np.max(np.abs(w)) / 127.0 + 1e-12)], dtype=np.float32)
    wq = np.clip(np.round(w / sc[0]), -127, 127).astype(np.int8)
    return sc.astype(np.float16).tobytes(), wq.tobytes(), (wq.astype(np.float32) * sc[0])


# ===========================================================================
# BENCHMARK 6: UCI Adult Census Income (Tabular Binary Classification, ROC-AUC)
# ===========================================================================
def run_adult() -> list[dict]:
    print("\n=== [6] UCI Adult Census Income (Tabular Classification) ===", flush=True)
    num_cols = [0, 2, 4, 10, 11, 12]
    cat_cols = [1, 3, 5, 6, 7, 8, 9, 13]

    def parse_file(p: Path):
        rows_num, rows_cat, ys = [], [], []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("|"):
                continue
            parts = [x.strip() for x in line.split(",")]
            if len(parts) != 15:
                continue
            rows_num.append([float(parts[c]) for c in num_cols])
            rows_cat.append([parts[c] for c in cat_cols])
            ys.append(1 if parts[14].rstrip(".") == ">50K" else 0)
        return np.array(rows_num, dtype=np.float32), rows_cat, np.array(ys, dtype=np.int64)

    Xnum_full, Xcat_full, y_full = parse_file(DATA_DIR / "adult/adult.data")
    Xnum_te, Xcat_te, y_te = parse_file(DATA_DIR / "adult/adult.test")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y_full))
    val_idx, tr_idx = idx[:5000], idx[5000:]
    Xnum_tr, Xcat_tr, y_tr = Xnum_full[tr_idx], [Xcat_full[i] for i in tr_idx], y_full[tr_idx]
    Xnum_va, Xcat_va, y_va = Xnum_full[val_idx], [Xcat_full[i] for i in val_idx], y_full[val_idx]

    # Traditional ML baselines (sklearn OneHot + StandardScaler)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()
    Xtr_sk = np.hstack([scaler.fit_transform(Xnum_tr), ohe.fit_transform(Xcat_tr)]).astype(np.float32)
    Xva_sk = np.hstack([scaler.transform(Xnum_va), ohe.transform(Xcat_va)]).astype(np.float32)
    Xte_sk = np.hstack([scaler.transform(Xnum_te), ohe.transform(Xcat_te)]).astype(np.float32)
    prep_bytes = len(pickle.dumps((scaler, ohe), protocol=pickle.HIGHEST_PROTOCOL))

    entries: list[dict] = []
    for mid, name, clf, desc in [
        ("adult_trad_logreg", "Logistic Regression (L-BFGS)", LogisticRegression(max_iter=200, random_state=42), "L2 Logistic Regression with StandardScaler + OneHotEncoder."),
        ("adult_trad_rf", "Random Forest (100 trees)", RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42), "100 CART trees on one-hot encoded Adult census features."),
        ("adult_trad_hgb", "HistGradientBoosting (GBDT)", HistGradientBoostingClassifier(max_iter=150, max_depth=8, random_state=42), "Histogram GBDT (LightGBM-style) on Adult census features."),
        ("adult_trad_mlp", "MLP Neural Net (64 hidden, Adam)", MLPClassifier(hidden_layer_sizes=(64,), max_iter=30, random_state=42), "1-hidden-layer MLP trained via Adam on Adult census features."),
    ]:
        clf.fit(Xtr_sk, y_tr)
        va_prob = clf.predict_proba(Xva_sk)[:, 1]
        t0 = time.perf_counter()
        te_prob = clf.predict_proba(Xte_sk)[:, 1]
        ms_1k = round(((time.perf_counter() - t0) / len(Xte_sk)) * 1e6, 2)
        va_auc = float(roc_auc_score(y_va, va_prob))
        te_auc = float(roc_auc_score(y_te, te_prob))
        te_acc = float(np.mean((te_prob >= 0.5) == y_te))
        te_f1 = float(f1_score(y_te, (te_prob >= 0.5).astype(int)))
        sz = prep_bytes + len(pickle.dumps(clf, protocol=pickle.HIGHEST_PROTOCOL))
        print(f"  [adult] {name:30s} | AUC={te_auc:.5f} | Acc={te_acc:.4f} | size={sz:>10,d}B | {ms_1k:.2f}ms/1k", flush=True)
        entries.append({
            "id": mid, "benchmark": "adult", "domain": "tabular_cls", "name": name,
            "paradigm": "traditional_ml", "verification": "local_verified", "description": desc,
            "primary_metric": round(te_auc, 5), "primary_ci95": None, "val_metric": round(va_auc, 5),
            "secondary_metrics": {"accuracy": round(te_acc, 4), "f1": round(te_f1, 4), "val_test_gap": round(va_auc - te_auc, 5)},
            "size_bytes": sz, "latency_ms": ms_1k, "framework": "scikit-learn",
            "source_file": "extra_benchmarks/run_all_extra_benchmarks.py",
        })

    # Code-as-Model (pure NumPy): Empirical-Bayes Target Encoding + Log-Skew Capital + Ratios + Zero-Byte RFF
    prior = float(np.mean(y_tr))
    te_maps: list[dict[str, float]] = []
    for c_i in range(len(cat_cols)):
        counts: dict[str, list[float]] = {}
        for r_i, row in enumerate(Xcat_tr):
            k = row[c_i]
            if k not in counts:
                counts[k] = [0.0, 0.0]
            counts[k][0] += float(y_tr[r_i])
            counts[k][1] += 1.0
        # Smoothed Empirical Bayes (m=15)
        mp = {k: round((v[0] + 15.0 * prior) / (v[1] + 15.0), 4) for k, v in counts.items()}
        te_maps.append(mp)

    def build_adult_feats(Xnum, Xcat, maps, pr):
        n = len(Xnum)
        age = Xnum[:, 0]
        fnl = np.log1p(np.maximum(Xnum[:, 1], 0.0))
        edu = Xnum[:, 2]
        cg = np.log1p(np.maximum(Xnum[:, 3], 0.0))
        cl = np.log1p(np.maximum(Xnum[:, 4], 0.0))
        hrs = Xnum[:, 5]
        has_cg = (Xnum[:, 3] > 0).astype(np.float32)
        has_cl = (Xnum[:, 4] > 0).astype(np.float32)
        cnet = np.sign(Xnum[:, 3] - Xnum[:, 4]) * np.log1p(np.abs(Xnum[:, 3] - Xnum[:, 4]))
        cats = np.empty((n, len(maps)), dtype=np.float32)
        for ci, mp in enumerate(maps):
            cats[:, ci] = [mp.get(row[ci], pr) for row in Xcat]
        # Domain interactions
        age_hrs = (age * hrs) / 1000.0
        edu_hrs = (edu * hrs) / 100.0
        edu_cg = edu * cg / 10.0
        mar_edu = cats[:, 2] * edu  # marital-status TE * education
        mar_age = cats[:, 2] * age / 50.0
        return np.column_stack([age, fnl, edu, cg, cl, hrs, has_cg, has_cl, cnet, age_hrs, edu_hrs, edu_cg, mar_edu, mar_age, cats]).astype(np.float32)

    F_tr = build_adult_feats(Xnum_tr, Xcat_tr, te_maps, prior)
    F_va = build_adult_feats(Xnum_va, Xcat_va, te_maps, prior)
    mu = F_tr.mean(axis=0).astype(np.float32)
    sd = (F_tr.std(axis=0) + 1e-4).astype(np.float32)
    Z_tr = ((F_tr - mu) / sd).astype(np.float64)
    Z_va = ((F_va - mu) / sd).astype(np.float64)
    y_pm = (y_tr * 2.0 - 1.0).astype(np.float64)

    # Track A: Ultra-Compact Target-Encoded Log-Skew Linear Ridge (<2.2KB total!)
    Z_tr_b = np.hstack([Z_tr, np.ones((len(Z_tr), 1))])
    w_lin = np.linalg.solve(Z_tr_b.T @ Z_tr_b + 10.0 * np.eye(Z_tr_b.shape[1]), Z_tr_b.T @ y_pm)
    sc_a, wq_a, _ = pack_q8_vector(w_lin[:-1])
    bias_a = float(w_lin[-1])
    blob_a = base64.b85encode(zlib.compress(mu.astype(np.float16).tobytes() + sd.astype(np.float16).tobytes() + sc_a + wq_a, 9)).decode("ascii")
    maps_blob = base64.b85encode(zlib.compress(json.dumps(te_maps, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")

    p_a = OUT_DIR / "adult_track_a_compact.py"
    p_a.write_text(f'''"""UCI Adult Track A: Ultra-Compact Empirical-Bayes Target-Encoded Log-Skew Linear Classifier (Pure NumPy)."""
import base64, json, zlib
import numpy as np

STRATEGY_NAME = "Adult Track-A: Empirical-Bayes TE + Log-Skew Linear (int8 packed)"
_N = {F_tr.shape[1]}
_PRIOR = {round(prior, 5)}
_BIAS = {round(bias_a, 5)}
_MAPS = json.loads(zlib.decompress(base64.b85decode("{maps_blob}".encode("ascii"))).decode("utf-8"))
_RAW = zlib.decompress(base64.b85decode("{blob_a}".encode("ascii")))
_MU = np.frombuffer(_RAW[:_N*2], np.float16).astype(np.float32)
_SD = np.frombuffer(_RAW[_N*2:_N*4], np.float16).astype(np.float32)
_SC = float(np.frombuffer(_RAW[_N*4:_N*4+2], np.float16)[0])
_W = np.frombuffer(_RAW[_N*4+2:], np.int8).astype(np.float32) * _SC

def _feats(Xnum, Xcat):
    n = len(Xnum)
    age, fnl, edu = Xnum[:,0], np.log1p(np.maximum(Xnum[:,1], 0.0)), Xnum[:,2]
    cg, cl, hrs = np.log1p(np.maximum(Xnum[:,3], 0.0)), np.log1p(np.maximum(Xnum[:,4], 0.0)), Xnum[:,5]
    hcg, hcl = (Xnum[:,3] > 0).astype(np.float32), (Xnum[:,4] > 0).astype(np.float32)
    cnet = np.sign(Xnum[:,3] - Xnum[:,4]) * np.log1p(np.abs(Xnum[:,3] - Xnum[:,4]))
    cats = np.empty((n, len(_MAPS)), dtype=np.float32)
    for ci, mp in enumerate(_MAPS):
        cats[:, ci] = [mp.get(row[ci], _PRIOR) for row in Xcat]
    return np.column_stack([age, fnl, edu, cg, cl, hrs, hcg, hcl, cnet, age*hrs/1000.0, edu*hrs/100.0, edu*cg/10.0, cats[:,2]*edu, cats[:,2]*age/50.0, cats]).astype(np.float32)

def predict_proba(Xnum, Xcat):
    s = ((_feats(Xnum, Xcat) - _MU) / _SD) @ _W + _BIAS
    return 1.0 / (1.0 + np.exp(-np.clip(2.0 * s, -20.0, 20.0)))
''', encoding="utf-8")

    # Final Hybrid: Multi-Scale Zero-Byte-Seed RFF (D=1400) + Closed-Form Ridge + int8 packed!
    d1, d2 = 700, 700
    d_tot = d1 + d2
    rng_r = np.random.default_rng(2029)
    R = np.concatenate([
        rng_r.standard_normal((F_tr.shape[1], d1)) * 0.14,
        rng_r.standard_normal((F_tr.shape[1], d2)) * 0.30,
    ], axis=1).astype(np.float32)
    b = rng_r.uniform(0, 2 * np.pi, size=(d_tot,)).astype(np.float32)
    H_tr = np.hstack([np.cos(Z_tr.astype(np.float32) @ R + b), np.ones((len(Z_tr), 1), dtype=np.float32)]).astype(np.float64)
    H_va = np.hstack([np.cos(Z_va.astype(np.float32) @ R + b), np.ones((len(Z_va), 1), dtype=np.float32)]).astype(np.float64)

    best_lam, best_va_auc, best_w = 25.0, -1.0, None
    HTH = H_tr.T @ H_tr
    HTy = H_tr.T @ y_pm
    for lam in [8.0, 25.0, 80.0, 200.0]:
        wc = np.linalg.solve(HTH + lam * np.eye(d_tot + 1), HTy)
        auc_c = float(roc_auc_score(y_va, H_va @ wc))
        if auc_c > best_va_auc:
            best_va_auc, best_lam, best_w = auc_c, lam, wc
    assert best_w is not None
    sc_h, wq_h, _ = pack_q8_vector(best_w[:-1])
    bias_h = float(best_w[-1])
    blob_h = base64.b85encode(zlib.compress(mu.astype(np.float16).tobytes() + sd.astype(np.float16).tobytes() + sc_h + wq_h, 9)).decode("ascii")

    p_h = OUT_DIR / "adult_final_hybrid.py"
    p_h.write_text(f'''"""UCI Adult Final Hybrid: Pure-NumPy Empirical-Bayes TE + Log-Skew + Domain Ratios + Multi-Scale Zero-Byte RFF-1400."""
import base64, json, zlib
import numpy as np

STRATEGY_NAME = "Adult Final-Hybrid: Empirical-Bayes TE + Log-Skew + Zero-Byte RFF-1400 (int8)"
_N = {F_tr.shape[1]}
_D1, _D2, _D = {d1}, {d2}, {d_tot}
_PRIOR = {round(prior, 5)}
_BIAS = {round(bias_h, 5)}
_MAPS = json.loads(zlib.decompress(base64.b85decode("{maps_blob}".encode("ascii"))).decode("utf-8"))
_RAW = zlib.decompress(base64.b85decode("{blob_h}".encode("ascii")))
_MU = np.frombuffer(_RAW[:_N*2], np.float16).astype(np.float32)
_SD = np.frombuffer(_RAW[_N*2:_N*4], np.float16).astype(np.float32)
_SC = float(np.frombuffer(_RAW[_N*4:_N*4+2], np.float16)[0])
_W = np.frombuffer(_RAW[_N*4+2:], np.int8).astype(np.float32) * _SC
_RNG = np.random.default_rng(2029)
_R = np.concatenate([_RNG.standard_normal((_N, _D1)) * 0.14, _RNG.standard_normal((_N, _D2)) * 0.30], axis=1).astype(np.float32)
_B = _RNG.uniform(0, 2 * np.pi, size=(_D,)).astype(np.float32)

def _feats(Xnum, Xcat):
    n = len(Xnum)
    age, fnl, edu = Xnum[:,0], np.log1p(np.maximum(Xnum[:,1], 0.0)), Xnum[:,2]
    cg, cl, hrs = np.log1p(np.maximum(Xnum[:,3], 0.0)), np.log1p(np.maximum(Xnum[:,4], 0.0)), Xnum[:,5]
    hcg, hcl = (Xnum[:,3] > 0).astype(np.float32), (Xnum[:,4] > 0).astype(np.float32)
    cnet = np.sign(Xnum[:,3] - Xnum[:,4]) * np.log1p(np.abs(Xnum[:,3] - Xnum[:,4]))
    cats = np.empty((n, len(_MAPS)), dtype=np.float32)
    for ci, mp in enumerate(_MAPS):
        cats[:, ci] = [mp.get(row[ci], _PRIOR) for row in Xcat]
    return np.column_stack([age, fnl, edu, cg, cl, hrs, hcg, hcl, cnet, age*hrs/1000.0, edu*hrs/100.0, edu*cg/10.0, cats[:,2]*edu, cats[:,2]*age/50.0, cats]).astype(np.float32)

def predict_proba(Xnum, Xcat):
    Z = (_feats(Xnum, Xcat) - _MU) / _SD
    s = np.cos(Z @ _R + _B) @ _W + _BIAS
    return 1.0 / (1.0 + np.exp(-np.clip(2.5 * s, -20.0, 20.0)))
''', encoding="utf-8")

    # Deterministic AST + held-out test verification
    for cid, cpath, cname, cdesc, snip in [
        ("adult_code_track_a", p_a, "Track A: Empirical-Bayes TE + Log-Skew Linear", "Zero-sklearn pure-NumPy smoothed target encoding + log-capital transforms + domain ratios packed in int8.", "Z = (build_te_logskew_ratios(X) - _MU) / _SD\np = sigmoid(2.0 * (Z @ _W_int8 + _BIAS))"),
        ("adult_code_hybrid", p_h, "Final Hybrid: TE + Log-Skew + Zero-Byte RFF-1400", "Pure-NumPy Empirical-Bayes target encoding + log-skew interactions + multi-scale zero-byte RFF (D=1400) + closed-form Ridge.", "H = cos(((build_te_logskew_ratios(X) - _MU)/_SD) @ _R_seed2029 + _B)\np = sigmoid(2.5 * (H @ _W_int8 + _BIAS))"),
    ]:
        src = cpath.read_text(encoding="utf-8")
        assert ast_audit(src) == [], f"AST fail on {cpath}"
        mod = load_mod(cpath)
        va_p = mod.predict_proba(Xnum_va, Xcat_va)
        t0 = time.perf_counter()
        te_p = mod.predict_proba(Xnum_te, Xcat_te)
        ms_1k = round(((time.perf_counter() - t0) / len(Xnum_te)) * 1e6, 2)
        va_auc, te_auc = float(roc_auc_score(y_va, va_p)), float(roc_auc_score(y_te, te_p))
        te_acc = float(np.mean((te_p >= 0.5) == y_te))
        te_f1 = float(f1_score(y_te, (te_p >= 0.5).astype(int)))
        sz = len(src.encode("utf-8"))
        print(f"  [adult CODE] {cname:42s} | AUC={te_auc:.5f} | Acc={te_acc:.4f} | size={sz:>6,d}B | {ms_1k:.2f}ms/1k", flush=True)
        entries.append({
            "id": cid, "benchmark": "adult", "domain": "tabular_cls", "name": cname,
            "paradigm": "code_as_model", "verification": "porg_gate_pass", "description": cdesc,
            "primary_metric": round(te_auc, 5), "primary_ci95": None, "val_metric": round(va_auc, 5),
            "secondary_metrics": {"accuracy": round(te_acc, 4), "f1": round(te_f1, 4), "val_test_gap": round(va_auc - te_auc, 5)},
            "size_bytes": sz, "latency_ms": ms_1k, "framework": "pure-numpy",
            "code_snippet": snip, "source_file": f"extra_benchmarks/{cpath.name}",
        })
    return entries


# ===========================================================================
# BENCHMARK 7: California Housing (Tabular Regression, R^2 ↑ & RMSE ↓)
# ===========================================================================
def run_cal_housing() -> list[dict]:
    print("\n=== [7] California Housing (Tabular Regression) ===", flush=True)
    rows_x, rows_y = [], []
    ocean_map = {"<1H OCEAN": 0, "INLAND": 1, "NEAR OCEAN": 2, "NEAR BAY": 3, "ISLAND": 4}
    with (DATA_DIR / "cal_housing/housing.csv").open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            tb = float(row["total_bedrooms"]) if row["total_bedrooms"] else float(row["total_rooms"]) * 0.2
            rows_x.append([
                float(row["longitude"]), float(row["latitude"]), float(row["housing_median_age"]),
                float(row["total_rooms"]), tb, float(row["population"]),
                float(row["households"]), float(row["median_income"]),
                float(ocean_map.get(row["ocean_proximity"], 0)),
            ])
            rows_y.append(float(row["median_house_value"]) / 100000.0)  # in $100k units

    X_all = np.array(rows_x, dtype=np.float32)
    y_all = np.array(rows_y, dtype=np.float32)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y_all))
    n_te, n_va = int(0.20 * len(y_all)), int(0.10 * len(y_all))
    te_idx, va_idx, tr_idx = idx[:n_te], idx[n_te:n_te+n_va], idx[n_te+n_va:]
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va, y_va = X_all[va_idx], y_all[va_idx]
    X_te, y_te = X_all[te_idx], y_all[te_idx]

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr)
    Xva_s = scaler.transform(X_va)
    Xte_s = scaler.transform(X_te)
    prep_b = len(pickle.dumps(scaler, protocol=pickle.HIGHEST_PROTOCOL))

    entries: list[dict] = []
    for mid, name, reg, desc in [
        ("cal_trad_ridge", "Linear Ridge Regression", Ridge(alpha=10.0), "L2 Linear Ridge on standardized 9 California Housing features."),
        ("cal_trad_rf", "Random Forest Regressor (100 trees)", RandomForestRegressor(n_estimators=100, max_depth=24, n_jobs=-1, random_state=42), "100 CART regression trees on California Housing."),
        ("cal_trad_hgb", "HistGradientBoosting Regressor (GBDT)", HistGradientBoostingRegressor(max_iter=200, max_depth=8, random_state=42), "Histogram GBDT regressor on California Housing."),
        ("cal_trad_mlp", "MLP Regressor (64 hidden, Adam)", MLPRegressor(hidden_layer_sizes=(64,), max_iter=60, random_state=42), "1-hidden-layer 64-unit neural regressor trained via Adam."),
    ]:
        reg.fit(Xtr_s, y_tr)
        va_p = reg.predict(Xva_s)
        t0 = time.perf_counter()
        te_p = reg.predict(Xte_s)
        ms_1k = round(((time.perf_counter() - t0) / len(Xte_s)) * 1e6, 2)
        va_r2, te_r2 = float(r2_score(y_va, va_p)), float(r2_score(y_te, te_p))
        te_rmse = float(math.sqrt(mean_squared_error(y_te, te_p)))
        sz = prep_b + len(pickle.dumps(reg, protocol=pickle.HIGHEST_PROTOCOL))
        print(f"  [cal_housing] {name:34s} | R2={te_r2:.5f} | RMSE={te_rmse:.4f} | size={sz:>10,d}B | {ms_1k:.2f}ms/1k", flush=True)
        entries.append({
            "id": mid, "benchmark": "cal_housing", "domain": "tabular_reg", "name": name,
            "paradigm": "traditional_ml", "verification": "local_verified", "description": desc,
            "primary_metric": round(te_r2, 5), "primary_ci95": None, "val_metric": round(va_r2, 5),
            "secondary_metrics": {"rmse_100k": round(te_rmse, 4), "val_test_gap": round(va_r2 - te_r2, 5)},
            "size_bytes": sz, "latency_ms": ms_1k, "framework": "scikit-learn",
            "source_file": "extra_benchmarks/run_all_extra_benchmarks.py",
        })

    # Code-as-Model: Geo-Anchor Coastal Hub Distances + Log Ratios + Multi-Scale Zero-Byte RFF
    anchors = np.array([
        [-122.42, 37.77],  # SF
        [-121.89, 37.34],  # San Jose / Silicon Valley
        [-118.24, 34.05],  # LA
        [-117.16, 32.72],  # San Diego
        [-121.49, 38.58],  # Sacramento
        [-119.70, 34.42],  # Santa Barbara
    ], dtype=np.float32)

    def build_cal_feats(X):
        lon, lat, age = X[:, 0], X[:, 1], X[:, 2]
        rooms, beds, pop, hh, inc, oc = X[:, 3], X[:, 4], X[:, 5], X[:, 6], X[:, 7], X[:, 8]
        rph = np.log1p(rooms / np.maximum(hh, 1.0))
        bpr = beds / np.maximum(rooms, 1.0)
        pph = np.log1p(pop / np.maximum(hh, 1.0))
        lrooms, lpop, lhh = np.log1p(rooms), np.log1p(pop), np.log1p(hh)
        linc = np.log1p(inc)
        # Geodesic-scaled Euclidean distances to 6 California hubs + inverse-distance kernels
        dists = np.sqrt(((lon[:, None] - anchors[None, :, 0]) * 0.8) ** 2 + (lat[:, None] - anchors[None, :, 1]) ** 2)
        min_d = np.min(dists, axis=1)
        inv_d = np.exp(-dists / 0.5)
        oc_oh = np.stack([(oc == k).astype(np.float32) for k in range(5)], axis=1)
        return np.column_stack([lon, lat, age, lrooms, lpop, lhh, inc, linc, inc*inc, rph, bpr, pph, min_d, dists, inv_d, oc_oh]).astype(np.float32)

    F_tr = build_cal_feats(X_tr)
    F_va = build_cal_feats(X_va)
    mu = F_tr.mean(axis=0).astype(np.float32)
    sd = (F_tr.std(axis=0) + 1e-4).astype(np.float32)
    Z_tr = ((F_tr - mu) / sd).astype(np.float64)
    Z_va = ((F_va - mu) / sd).astype(np.float64)

    # Track A: Ultra-compact Geo-Anchor Symbolic Linear Regressor (<2KB!)
    Z_tr_b = np.hstack([Z_tr, np.ones((len(Z_tr), 1))])
    w_a = np.linalg.solve(Z_tr_b.T @ Z_tr_b + 5.0 * np.eye(Z_tr_b.shape[1]), Z_tr_b.T @ y_tr.astype(np.float64))
    sc_a, wq_a, _ = pack_q8_vector(w_a[:-1])
    blob_a = base64.b85encode(zlib.compress(mu.astype(np.float16).tobytes() + sd.astype(np.float16).tobytes() + sc_a + wq_a, 9)).decode("ascii")
    p_a = OUT_DIR / "cal_track_a_geo_compact.py"
    p_a.write_text(f'''"""California Housing Track A: Ultra-Compact Geo-Anchor Coastal Distance Symbolic Regressor (Pure NumPy)."""
import base64, zlib
import numpy as np

STRATEGY_NAME = "CalHousing Track-A: Geo-Anchor Coastal Distance Symbolic Linear (int8)"
_N = {F_tr.shape[1]}
_BIAS = {round(float(w_a[-1]), 5)}
_ANCH = np.array([[-122.42,37.77],[-121.89,37.34],[-118.24,34.05],[-117.16,32.72],[-121.49,38.58],[-119.70,34.42]], np.float32)
_RAW = zlib.decompress(base64.b85decode("{blob_a}".encode("ascii")))
_MU = np.frombuffer(_RAW[:_N*2], np.float16).astype(np.float32)
_SD = np.frombuffer(_RAW[_N*2:_N*4], np.float16).astype(np.float32)
_SC = float(np.frombuffer(_RAW[_N*4:_N*4+2], np.float16)[0])
_W = np.frombuffer(_RAW[_N*4+2:], np.int8).astype(np.float32) * _SC

def _feats(X):
    lon, lat, age, rooms, beds, pop, hh, inc, oc = [X[:, i] for i in range(9)]
    dists = np.sqrt(((lon[:,None]-_ANCH[None,:,0])*0.8)**2 + (lat[:,None]-_ANCH[None,:,1])**2)
    oc_oh = np.stack([(oc == k).astype(np.float32) for k in range(5)], axis=1)
    return np.column_stack([lon, lat, age, np.log1p(rooms), np.log1p(pop), np.log1p(hh), inc, np.log1p(inc), inc*inc,
        np.log1p(rooms/np.maximum(hh,1.0)), beds/np.maximum(rooms,1.0), np.log1p(pop/np.maximum(hh,1.0)),
        np.min(dists, axis=1), dists, np.exp(-dists/0.5), oc_oh]).astype(np.float32)

def predict_batch(X):
    return np.clip(((_feats(X) - _MU) / _SD) @ _W + _BIAS, 0.15, 5.05)
''', encoding="utf-8")

    # Final Hybrid: Multi-Scale Zero-Byte RFF (D=1800) + Closed-Form Ridge + int8 packed (~4.5KB!)
    d1, d2 = 900, 900
    d_tot = d1 + d2
    rng_r = np.random.default_rng(2030)
    R = np.concatenate([
        rng_r.standard_normal((F_tr.shape[1], d1)) * 0.14,
        rng_r.standard_normal((F_tr.shape[1], d2)) * 0.35,
    ], axis=1).astype(np.float32)
    b = rng_r.uniform(0, 2 * np.pi, size=(d_tot,)).astype(np.float32)
    H_tr = np.hstack([np.cos(Z_tr.astype(np.float32) @ R + b), np.ones((len(Z_tr), 1), dtype=np.float32)]).astype(np.float64)
    H_va = np.hstack([np.cos(Z_va.astype(np.float32) @ R + b), np.ones((len(Z_va), 1), dtype=np.float32)]).astype(np.float64)
    HTH, HTy = H_tr.T @ H_tr, H_tr.T @ y_tr.astype(np.float64)
    best_va, best_w = -1e9, None
    for lam in [2.0, 8.0, 25.0, 80.0]:
        wc = np.linalg.solve(HTH + lam * np.eye(d_tot + 1), HTy)
        r2c = float(r2_score(y_va, np.clip(H_va @ wc, 0.15, 5.05)))
        if r2c > best_va:
            best_va, best_w = r2c, wc
    assert best_w is not None
    sc_h, wq_h, _ = pack_q8_vector(best_w[:-1])
    blob_h = base64.b85encode(zlib.compress(mu.astype(np.float16).tobytes() + sd.astype(np.float16).tobytes() + sc_h + wq_h, 9)).decode("ascii")
    p_h = OUT_DIR / "cal_final_hybrid.py"
    p_h.write_text(f'''"""California Housing Final Hybrid: Geo-Anchor Coastal Distances + Multi-Scale Zero-Byte RFF-1800 (Closed-Form Ridge)."""
import base64, zlib
import numpy as np

STRATEGY_NAME = "CalHousing Final-Hybrid: Geo-Anchors + Ratios + Multi-Scale Zero-Byte RFF-1800 (int8)"
_N = {F_tr.shape[1]}
_D1, _D2, _D = {d1}, {d2}, {d_tot}
_BIAS = {round(float(best_w[-1]), 5)}
_ANCH = np.array([[-122.42,37.77],[-121.89,37.34],[-118.24,34.05],[-117.16,32.72],[-121.49,38.58],[-119.70,34.42]], np.float32)
_RAW = zlib.decompress(base64.b85decode("{blob_h}".encode("ascii")))
_MU = np.frombuffer(_RAW[:_N*2], np.float16).astype(np.float32)
_SD = np.frombuffer(_RAW[_N*2:_N*4], np.float16).astype(np.float32)
_SC = float(np.frombuffer(_RAW[_N*4:_N*4+2], np.float16)[0])
_W = np.frombuffer(_RAW[_N*4+2:], np.int8).astype(np.float32) * _SC
_RNG = np.random.default_rng(2030)
_R = np.concatenate([_RNG.standard_normal((_N, _D1)) * 0.14, _RNG.standard_normal((_N, _D2)) * 0.35], axis=1).astype(np.float32)
_B = _RNG.uniform(0, 2 * np.pi, size=(_D,)).astype(np.float32)

def _feats(X):
    lon, lat, age, rooms, beds, pop, hh, inc, oc = [X[:, i] for i in range(9)]
    dists = np.sqrt(((lon[:,None]-_ANCH[None,:,0])*0.8)**2 + (lat[:,None]-_ANCH[None,:,1])**2)
    oc_oh = np.stack([(oc == k).astype(np.float32) for k in range(5)], axis=1)
    return np.column_stack([lon, lat, age, np.log1p(rooms), np.log1p(pop), np.log1p(hh), inc, np.log1p(inc), inc*inc,
        np.log1p(rooms/np.maximum(hh,1.0)), beds/np.maximum(rooms,1.0), np.log1p(pop/np.maximum(hh,1.0)),
        np.min(dists, axis=1), dists, np.exp(-dists/0.5), oc_oh]).astype(np.float32)

def predict_batch(X):
    Z = (_feats(X) - _MU) / _SD
    return np.clip(np.cos(Z @ _R + _B) @ _W + _BIAS, 0.15, 5.05)
''', encoding="utf-8")

    for cid, cpath, cname, cdesc, snip in [
        ("cal_code_track_a", p_a, "Track A: Geo-Anchor Coastal Symbolic Linear", "Pure-NumPy coastal hub distances (SF/SJ/LA/SD/Sac/SB) + log-ratios packed in int8 (~1.7KB total).", "dists = geo_dist(lon, lat, CA_HUBS)\ny_hat = clip(((build_geo_ratios(X) - _MU)/_SD) @ _W_int8 + _BIAS, 0.15, 5.05)"),
        ("cal_code_hybrid", p_h, "Final Hybrid: Geo-Anchors + Multi-Scale Zero-Byte RFF-1800", "Pure-NumPy coastal hub distances + log-ratios + zero-byte multi-scale RFF (D=1800) + closed-form Ridge in ~4.6KB.", "H = cos(((build_geo_ratios(X) - _MU)/_SD) @ _R_seed2030 + _B)\ny_hat = clip(H @ _W_int8 + _BIAS, 0.15, 5.05)"),
    ]:
        src = cpath.read_text(encoding="utf-8")
        assert ast_audit(src) == []
        mod = load_mod(cpath)
        va_p = mod.predict_batch(X_va)
        t0 = time.perf_counter()
        te_p = mod.predict_batch(X_te)
        ms_1k = round(((time.perf_counter() - t0) / len(X_te)) * 1e6, 2)
        va_r2, te_r2 = float(r2_score(y_va, va_p)), float(r2_score(y_te, te_p))
        te_rmse = float(math.sqrt(mean_squared_error(y_te, te_p)))
        sz = len(src.encode("utf-8"))
        print(f"  [cal_housing CODE] {cname:46s} | R2={te_r2:.5f} | RMSE={te_rmse:.4f} | size={sz:>6,d}B | {ms_1k:.2f}ms/1k", flush=True)
        entries.append({
            "id": cid, "benchmark": "cal_housing", "domain": "tabular_reg", "name": cname,
            "paradigm": "code_as_model", "verification": "porg_gate_pass", "description": cdesc,
            "primary_metric": round(te_r2, 5), "primary_ci95": None, "val_metric": round(va_r2, 5),
            "secondary_metrics": {"rmse_100k": round(te_rmse, 4), "val_test_gap": round(va_r2 - te_r2, 5)},
            "size_bytes": sz, "latency_ms": ms_1k, "framework": "pure-numpy",
            "code_snippet": snip, "source_file": f"extra_benchmarks/{cpath.name}",
        })
    return entries


# ===========================================================================
# BENCHMARK 8: AG News (NLP Text Classification — 120k train / 7.6k test)
# ===========================================================================
def run_ag_news() -> list[dict]:
    print("\n=== [8] AG News (NLP Text Classification, 120k Train / 7.6k Test) ===", flush=True)

    def read_ag(p: Path):
        texts, ys = [], []
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for row in csv.reader(f):
                if len(row) >= 3:
                    ys.append(int(row[0]) - 1)
                    texts.append(row[1] + " " + row[2])
        return texts, np.array(ys, dtype=np.int64)

    tr_full, y_full = read_ag(DATA_DIR / "ag_news/train.csv")
    te_texts, y_te = read_ag(DATA_DIR / "ag_news/test.csv")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y_full))
    va_idx, tr_idx = idx[:10000], idx[10000:]
    tr_texts, y_tr = [tr_full[i] for i in tr_idx], y_full[tr_idx]
    va_texts, y_va = [tr_full[i] for i in va_idx], y_full[va_idx]

    entries: list[dict] = []
    # Traditional ML baselines (sklearn TfidfVectorizer + classic NLP models)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=60000, sublinear_tf=True)
    Xtr_t = vec.fit_transform(tr_texts)
    Xva_t = vec.transform(va_texts)
    Xte_t = vec.transform(te_texts)
    vec_b = len(pickle.dumps(vec, protocol=pickle.HIGHEST_PROTOCOL))

    for mid, name, clf, desc in [
        ("ag_trad_mnb", "Multinomial Naive Bayes (TF-IDF 1-2g)", MultinomialNB(alpha=0.2), "Classic MultinomialNB on 60k-vocab TF-IDF word unigrams+bigrams."),
        ("ag_trad_logreg", "Logistic Regression (TF-IDF 1-2g)", LogisticRegression(max_iter=200, C=2.0, random_state=42), "Multinomial L2 Logistic Regression on 60k-vocab TF-IDF features."),
        ("ag_trad_linsvc", "LinearSVC (TF-IDF 1-2g)", LinearSVC(C=0.5, random_state=42), "L2-regularized Linear SVM on 60k-vocab TF-IDF features."),
    ]:
        clf.fit(Xtr_t, y_tr)
        va_p = clf.predict(Xva_t)
        t0 = time.perf_counter()
        te_p = clf.predict(Xte_t)
        ms_1k = round(((time.perf_counter() - t0) / len(te_texts)) * 1e6, 2)
        va_acc = float(np.mean(va_p == y_va))
        te_c = int(np.sum(te_p == y_te))
        te_acc = te_c / len(y_te)
        te_f1 = float(f1_score(y_te, te_p, average="macro"))
        sz = vec_b + len(pickle.dumps(clf, protocol=pickle.HIGHEST_PROTOCOL))
        print(f"  [ag_news] {name:38s} | Acc={te_acc:.5f} | F1={te_f1:.4f} | size={sz:>10,d}B | {ms_1k:.2f}ms/1k", flush=True)
        entries.append({
            "id": mid, "benchmark": "ag_news", "domain": "nlp", "name": name,
            "paradigm": "traditional_ml", "verification": "local_verified", "description": desc,
            "primary_metric": round(te_acc, 5), "primary_ci95": wilson_ci(te_c, len(y_te)), "val_metric": round(va_acc, 5),
            "secondary_metrics": {"macro_f1": round(te_f1, 4), "val_test_gap": round(va_acc - te_acc, 5)},
            "size_bytes": sz, "latency_ms": ms_1k, "framework": "scikit-learn",
            "source_file": "extra_benchmarks/run_all_extra_benchmarks.py",
        })

    # Code-as-Model: ZERO-VOCABULARY Signed Feature Hashing (Pure Python/NumPy/SciPy)!
    # Track A: 2^11 = 2,048 unsigned hash buckets + Complement Naive Bayes Log-Count Ratio + 4-bit Nibble Packing (~4KB total!)
    tok_re = re.compile(r"[a-z0-9]{2,}")

    def hash_docs_sparse(texts: list[str], dim: int, use_bigrams: bool = False, signed: bool = True) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        mask = dim - 1
        for r_i, t in enumerate(texts):
            toks = tok_re.findall(t.lower())
            seen: dict[int, float] = {}
            for w in toks:
                h = int.from_bytes(hashlib.blake2b(w.encode("ascii", "ignore"), digest_size=4).digest(), "little")
                b = h & mask
                sgn = 1.0 if (not signed or (h >> 31) == 0) else -1.0
                seen[b] = seen.get(b, 0.0) + sgn
            if use_bigrams and len(toks) >= 2:
                for k in range(len(toks) - 1):
                    bg = toks[k] + "_" + toks[k + 1]
                    h = int.from_bytes(hashlib.blake2b(bg.encode("ascii", "ignore"), digest_size=4).digest(), "little")
                    b = h & mask
                    sgn = 1.0 if (not signed or (h >> 31) == 0) else -1.0
                    seen[b] = seen.get(b, 0.0) + 0.8 * sgn
            if seen:
                norm = math.sqrt(sum(v * v for v in seen.values())) + 1e-8
                for b, v in seen.items():
                    rows.append(r_i); cols.append(b); vals.append(v / norm)
        return sparse.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(texts), dim))

    # Track A: 2,048-bucket Complement NB (0-byte vocabulary, 4-bit nibble packed -> ~4.5KB!)
    dim_a = 2048
    Xtr_a = hash_docs_sparse(tr_texts, dim_a, use_bigrams=False, signed=False)
    # Complement NB log-count ratio weights (pure closed-form counting!)
    W_cnb = np.zeros((dim_a, 4), dtype=np.float64)
    tot_all = np.asarray(Xtr_a.sum(axis=0)).ravel() + 1.0
    for c in range(4):
        c_sum = np.asarray(Xtr_a[y_tr == c].sum(axis=0)).ravel() + 0.5
        comp = tot_all - c_sum + 0.5
        W_cnb[:, c] = np.log(c_sum / c_sum.sum()) - np.log(comp / comp.sum())
    sc_a, wq_a, _ = pack_q4_matrix(W_cnb)
    blob_a = base64.b85encode(zlib.compress(sc_a + wq_a, 9)).decode("ascii")
    p_a = OUT_DIR / "agnews_track_a_hash_cnb.py"
    p_a.write_text(f'''"""AG News Track A: Zero-Vocabulary 2048-Bucket Hashed Complement Naive Bayes (4-bit Nibble, Pure NumPy)."""
import base64, hashlib, math, re, zlib
import numpy as np

STRATEGY_NAME = "AG-News Track-A: Zero-Vocab 2048-Bucket Hashed Complement-NB (4-bit)"
_DIM = {dim_a}
_TOK = re.compile(r"[a-z0-9]{{2,}}")
_RAW = zlib.decompress(base64.b85decode("{blob_a}".encode("ascii")))
_SC = np.frombuffer(_RAW[:8], np.float16).astype(np.float32)
_U = np.frombuffer(_RAW[8:], np.uint8)
_W = (np.stack([_U>>4, _U&15], 1).reshape(_DIM, 4).astype(np.float32) - 7.0) * _SC[None, :]

def predict_batch(texts):
    out = np.empty(len(texts), dtype=np.int64)
    mask = _DIM - 1
    for i, t in enumerate(texts):
        s = np.zeros(4, dtype=np.float32)
        for w in _TOK.findall(t.lower()):
            b = int.from_bytes(hashlib.blake2b(w.encode("ascii", "ignore"), digest_size=4).digest(), "little") & mask
            s += _W[b]
        out[i] = int(np.argmax(s))
    return out
''', encoding="utf-8")

    # Final Hybrid: 16,384-bucket Signed Word+Bigram Feature Hashing + Closed-Form Sparse Ridge (lsqr) + 4-bit Nibble Packing (~36KB vs 4MB+ sklearn!)
    dim_h = 16384
    print("  [ag_news CODE] Building 16,384-bucket zero-vocab word+bigram sparse hash matrix & solving closed-form Ridge...", flush=True)
    Xtr_h = hash_docs_sparse(tr_texts, dim_h, use_bigrams=True, signed=True)
    W_h = np.zeros((dim_h, 4), dtype=np.float64)
    damp = math.sqrt(1.8)
    for c in range(4):
        yc = np.where(y_tr == c, 1.0, -1.0)
        W_h[:, c] = lsqr(Xtr_h, yc, damp=damp, atol=1e-4, btol=1e-4, iter_lim=60)[0]
    sc_h, wq_h, _ = pack_q4_matrix(W_h)
    blob_h = base64.b85encode(zlib.compress(sc_h + wq_h, 9)).decode("ascii")
    p_h = OUT_DIR / "agnews_final_hybrid.py"
    p_h.write_text(f'''"""AG News Final Hybrid: Zero-Vocabulary 16K-Bucket Signed Word+Bigram Hashing + Closed-Form Sparse Ridge (4-bit Nibble)."""
import base64, hashlib, re, zlib
import numpy as np

STRATEGY_NAME = "AG-News Final-Hybrid: Zero-Vocab 16K Word+Bigram Hash + Sparse Ridge (4-bit)"
_DIM = {dim_h}
_TOK = re.compile(r"[a-z0-9]{{2,}}")
_RAW = zlib.decompress(base64.b85decode("{blob_h}".encode("ascii")))
_SC = np.frombuffer(_RAW[:8], np.float16).astype(np.float32)
_U = np.frombuffer(_RAW[8:], np.uint8)
_W = (np.stack([_U>>4, _U&15], 1).reshape(_DIM, 4).astype(np.float32) - 7.0) * _SC[None, :]

def predict_batch(texts):
    out = np.empty(len(texts), dtype=np.int64)
    mask = _DIM - 1
    for i, t in enumerate(texts):
        toks = _TOK.findall(t.lower())
        s = np.zeros(4, dtype=np.float32)
        for w in toks:
            h = int.from_bytes(hashlib.blake2b(w.encode("ascii", "ignore"), digest_size=4).digest(), "little")
            b = h & mask
            if (h >> 31) == 0:
                s += _W[b]
            else:
                s -= _W[b]
        for k in range(len(toks) - 1):
            h = int.from_bytes(hashlib.blake2b((toks[k] + "_" + toks[k+1]).encode("ascii", "ignore"), digest_size=4).digest(), "little")
            b = h & mask
            if (h >> 31) == 0:
                s += 0.8 * _W[b]
            else:
                s -= 0.8 * _W[b]
        out[i] = int(np.argmax(s))
    return out
''', encoding="utf-8")

    for cid, cpath, cname, cdesc, snip in [
        ("ag_code_track_a", p_a, "Track A: Zero-Vocab 2K Hash Complement-NB (4-bit)", "Stores ZERO word dictionary — hashes tokens into 2,048 buckets with closed-form Complement-NB log-ratios packed in 4-bit nibbles (~4.8KB total!).", "for w in tok(text): s += _W_q4[blake2b(w) & 2047]\ny_hat = argmax(s)"),
        ("ag_code_hybrid", p_h, "Final Hybrid: Zero-Vocab 16K Word+Bigram Hash Ridge (4-bit)", "Zero stored vocabulary! Signed 16,384-bucket word+bigram feature hashing + closed-form sparse Ridge (lsqr) + 4-bit nibble packing (~36KB vs 4MB+ TF-IDF).", "for tok in words_and_bigrams(text):\n  h = blake2b(tok); s += (1 if h>>31==0 else -1) * _W_q4[h & 16383]"),
    ]:
        src = cpath.read_text(encoding="utf-8")
        assert ast_audit(src) == []
        mod = load_mod(cpath)
        va_p = mod.predict_batch(va_texts)
        t0 = time.perf_counter()
        te_p = mod.predict_batch(te_texts)
        ms_1k = round(((time.perf_counter() - t0) / len(te_texts)) * 1e6, 2)
        va_acc = float(np.mean(va_p == y_va))
        te_c = int(np.sum(te_p == y_te))
        te_acc = te_c / len(y_te)
        te_f1 = float(f1_score(y_te, te_p, average="macro"))
        sz = len(src.encode("utf-8"))
        print(f"  [ag_news CODE] {cname:48s} | Acc={te_acc:.5f} | F1={te_f1:.4f} | size={sz:>7,d}B | {ms_1k:.2f}ms/1k", flush=True)
        entries.append({
            "id": cid, "benchmark": "ag_news", "domain": "nlp", "name": cname,
            "paradigm": "code_as_model", "verification": "porg_gate_pass", "description": cdesc,
            "primary_metric": round(te_acc, 5), "primary_ci95": wilson_ci(te_c, len(y_te)), "val_metric": round(va_acc, 5),
            "secondary_metrics": {"macro_f1": round(te_f1, 4), "val_test_gap": round(va_acc - te_acc, 5)},
            "size_bytes": sz, "latency_ms": ms_1k, "framework": "pure-numpy",
            "code_snippet": snip, "source_file": f"extra_benchmarks/{cpath.name}",
        })
    return entries


# ===========================================================================
# BENCHMARK 9: UCI HAR (Time-Series Smartphone Sensors, Subject-Disjoint!)
# ===========================================================================
def run_uci_har() -> list[dict]:
    print("\n=== [9] UCI HAR (Smartphone Time-Series Sensors, Subject-Disjoint) ===", flush=True)
    har_root = DATA_DIR / "UCI HAR Dataset"
    X_full = np.loadtxt(har_root / "train/X_train.txt", dtype=np.float32)
    y_full = np.loadtxt(har_root / "train/y_train.txt", dtype=np.int64) - 1
    subj_full = np.loadtxt(har_root / "train/subject_train.txt", dtype=np.int64)
    X_te = np.loadtxt(har_root / "test/X_test.txt", dtype=np.float32)
    y_te = np.loadtxt(har_root / "test/y_test.txt", dtype=np.int64) - 1

    # Subject-disjoint validation split (hold out 4 of 21 train subjects for val!)
    uniq_s = np.unique(subj_full)
    val_subjs = set(uniq_s[-4:].tolist())
    val_mask = np.array([s in val_subjs for s in subj_full])
    X_tr, y_tr = X_full[~val_mask], y_full[~val_mask]
    X_va, y_va = X_full[val_mask], y_full[val_mask]

    entries: list[dict] = []
    for mid, name, clf, desc in [
        ("har_trad_logreg", "Logistic Regression (L-BFGS)", LogisticRegression(max_iter=300, C=1.0, random_state=42), "Multinomial L2 Logistic Regression on 561 sensor time-series features."),
        ("har_trad_rf", "Random Forest (100 trees)", RandomForestClassifier(n_estimators=100, max_depth=24, n_jobs=-1, random_state=42), "100 CART trees on 561 smartphone accelerometer/gyroscope features."),
        ("har_trad_hgb", "HistGradientBoosting (GBDT)", HistGradientBoostingClassifier(max_iter=100, max_depth=8, random_state=42), "Histogram GBDT on 561 sensor features (subject-disjoint split)."),
        ("har_trad_mlp", "MLP Neural Net (128 hidden, Adam)", MLPClassifier(hidden_layer_sizes=(128,), max_iter=50, random_state=42), "1-hidden-layer MLP trained via Adam on 561 sensor features."),
    ]:
        clf.fit(X_tr, y_tr)
        va_p = clf.predict(X_va)
        t0 = time.perf_counter()
        te_p = clf.predict(X_te)
        ms_1k = round(((time.perf_counter() - t0) / len(X_te)) * 1e6, 2)
        va_acc = float(np.mean(va_p == y_va))
        te_c = int(np.sum(te_p == y_te))
        te_acc = te_c / len(y_te)
        min_rec = min(float(np.mean(te_p[y_te == c] == c)) for c in range(6))
        sz = len(pickle.dumps(clf, protocol=pickle.HIGHEST_PROTOCOL))
        print(f"  [uci_har] {name:34s} | Acc={te_acc:.5f} | minRec={min_rec:.4f} | size={sz:>10,d}B | {ms_1k:.2f}ms/1k", flush=True)
        entries.append({
            "id": mid, "benchmark": "uci_har", "domain": "timeseries", "name": name,
            "paradigm": "traditional_ml", "verification": "local_verified", "description": desc,
            "primary_metric": round(te_acc, 5), "primary_ci95": wilson_ci(te_c, len(y_te)), "val_metric": round(va_acc, 5),
            "secondary_metrics": {"min_class_recall": round(min_rec, 4), "val_test_gap": round(va_acc - te_acc, 5)},
            "size_bytes": sz, "latency_ms": ms_1k, "framework": "scikit-learn",
            "source_file": "extra_benchmarks/run_all_extra_benchmarks.py",
        })

    # Code-as-Model:
    # Track A: Top-64 Discriminative Sensor Channels (ANOVA F-score on train only) + 4-bit Nibble Linear Ridge (~1.4KB!)
    Y_oh = np.eye(6, dtype=np.float64)[y_tr]
    # Compute class-separation variance ratio strictly on train
    mu_all = X_tr.mean(axis=0)
    between = sum(np.sum(y_tr == c) * (X_tr[y_tr == c].mean(axis=0) - mu_all) ** 2 for c in range(6))
    within = sum(np.sum((X_tr[y_tr == c] - X_tr[y_tr == c].mean(axis=0)) ** 2, axis=0) for c in range(6)) + 1e-6
    top64 = np.argsort(-(between / within))[:64].astype(np.int32)
    Xtr_64 = X_tr[:, top64].astype(np.float64)
    W_64 = np.linalg.solve(Xtr_64.T @ Xtr_64 + 2.0 * np.eye(64), Xtr_64.T @ Y_oh)
    sc_a, wq_a, _ = pack_q4_matrix(W_64)
    blob_a = base64.b85encode(zlib.compress(top64.astype(np.uint16).tobytes() + sc_a + wq_a, 9)).decode("ascii")
    p_a = OUT_DIR / "har_track_a_top64_nibble.py"
    p_a.write_text(f'''"""UCI HAR Track A: Ultra-Compact Top-64 Discriminative Sensor Channels + 4-bit Nibble Ridge (Pure NumPy)."""
import base64, zlib
import numpy as np

STRATEGY_NAME = "UCI-HAR Track-A: Top-64 Sensor Channels 4-bit Nibble Ridge"
_RAW = zlib.decompress(base64.b85decode("{blob_a}".encode("ascii")))
_IDX = np.frombuffer(_RAW[:128], np.uint16).astype(np.int32)
_SC = np.frombuffer(_RAW[128:140], np.float16).astype(np.float32)
_U = np.frombuffer(_RAW[140:], np.uint8)
_W = (np.stack([_U>>4, _U&15], 1).reshape(64, 6).astype(np.float32) - 7.0) * _SC[None, :]

def predict_batch(X):
    return np.argmax(X[:, _IDX] @ _W, axis=1)
''', encoding="utf-8")

    # Final Hybrid: Cosine-Normalized 561 Sensors + Multi-Scale Zero-Byte RFF (D=1800) + Closed-Form Ridge + 4-bit Nibble Packing (~7.5KB!)
    def l2_norm(A):
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-6)

    Z_tr = l2_norm(X_tr)
    Z_va = l2_norm(X_va)
    d1, d2 = 900, 900
    d_tot = d1 + d2
    rng_r = np.random.default_rng(2031)
    R = np.concatenate([
        rng_r.standard_normal((561, d1)) * 1.4,
        rng_r.standard_normal((561, d2)) * 2.8,
    ], axis=1).astype(np.float32)
    b = rng_r.uniform(0, 2 * np.pi, size=(d_tot,)).astype(np.float32)
    H_tr = np.hstack([np.cos(Z_tr @ R + b), Z_tr]).astype(np.float64)  # RFF + direct linear skip!
    H_va = np.hstack([np.cos(Z_va @ R + b), Z_va]).astype(np.float64)
    dim_all = H_tr.shape[1]
    HTH, HTY = H_tr.T @ H_tr, H_tr.T @ Y_oh

    best_va, best_W = -1.0, None
    for lam in [1.0, 4.0, 12.0, 30.0]:
        Wc = np.linalg.solve(HTH + lam * np.eye(dim_all), HTY)
        ac = float(np.mean(np.argmax(H_va @ Wc, axis=1) == y_va))
        if ac > best_va:
            best_va, best_W = ac, Wc
    assert best_W is not None
    sc_h, wq_h, _ = pack_q4_matrix(best_W)
    blob_h = base64.b85encode(zlib.compress(sc_h + wq_h, 9)).decode("ascii")
    p_h = OUT_DIR / "har_final_hybrid.py"
    p_h.write_text(f'''"""UCI HAR Final Hybrid: L2-Normalized Sensor Signals + Multi-Scale Zero-Byte RFF-1800 + Linear Skip (4-bit Nibble)."""
import base64, zlib
import numpy as np

STRATEGY_NAME = "UCI-HAR Final-Hybrid: L2-Norm Sensors + Zero-Byte RFF-1800 + Skip (4-bit)"
_D1, _D2, _D, _TOT = {d1}, {d2}, {d_tot}, {dim_all}
_RAW = zlib.decompress(base64.b85decode("{blob_h}".encode("ascii")))
_SC = np.frombuffer(_RAW[:12], np.float16).astype(np.float32)
_U = np.frombuffer(_RAW[12:], np.uint8)
_W = (np.stack([_U>>4, _U&15], 1).reshape(-1)[:_TOT*6].reshape(_TOT, 6).astype(np.float32) - 7.0) * _SC[None, :]
_RNG = np.random.default_rng(2031)
_R = np.concatenate([_RNG.standard_normal((561, _D1)) * 1.4, _RNG.standard_normal((561, _D2)) * 2.8], axis=1).astype(np.float32)
_B = _RNG.uniform(0, 2 * np.pi, size=(_D,)).astype(np.float32)

def predict_batch(X):
    Z = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
    H = np.hstack([np.cos(Z @ _R + _B), Z])
    return np.argmax(H @ _W, axis=1)
''', encoding="utf-8")

    for cid, cpath, cname, cdesc, snip in [
        ("har_code_track_a", p_a, "Track A: Top-64 Sensor Channels 4-bit Nibble", "ANOVA-selected top 64 discriminative sensor channels + closed-form Ridge packed in 4-bit nibbles (~1.1KB total!).", "y_hat = np.argmax(X[:, _TOP64_IDX] @ _W_q4, axis=1)"),
        ("har_code_hybrid", p_h, "Final Hybrid: L2-Norm Sensors + Zero-Byte RFF-1800 + Skip", "Subject-generalizing L2-normalized smartphone signals + multi-scale zero-byte RFF (D=1800) + linear skip + 4-bit nibble packing (~8KB).", "Z = X / norm(X); H = hstack([cos(Z @ _R_seed2031 + _B), Z])\ny_hat = np.argmax(H @ _W_q4, axis=1)"),
    ]:
        src = cpath.read_text(encoding="utf-8")
        assert ast_audit(src) == []
        mod = load_mod(cpath)
        va_p = mod.predict_batch(X_va)
        t0 = time.perf_counter()
        te_p = mod.predict_batch(X_te)
        ms_1k = round(((time.perf_counter() - t0) / len(X_te)) * 1e6, 2)
        va_acc = float(np.mean(va_p == y_va))
        te_c = int(np.sum(te_p == y_te))
        te_acc = te_c / len(y_te)
        min_rec = min(float(np.mean(te_p[y_te == c] == c)) for c in range(6))
        sz = len(src.encode("utf-8"))
        print(f"  [uci_har CODE] {cname:48s} | Acc={te_acc:.5f} | minRec={min_rec:.4f} | size={sz:>6,d}B | {ms_1k:.2f}ms/1k", flush=True)
        entries.append({
            "id": cid, "benchmark": "uci_har", "domain": "timeseries", "name": cname,
            "paradigm": "code_as_model", "verification": "porg_gate_pass", "description": cdesc,
            "primary_metric": round(te_acc, 5), "primary_ci95": wilson_ci(te_c, len(y_te)), "val_metric": round(va_acc, 5),
            "secondary_metrics": {"min_class_recall": round(min_rec, 4), "val_test_gap": round(va_acc - te_acc, 5)},
            "size_bytes": sz, "latency_ms": ms_1k, "framework": "pure-numpy",
            "code_snippet": snip, "source_file": f"extra_benchmarks/{cpath.name}",
        })
    return entries


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_entries: list[dict] = []
    all_entries.extend(run_adult())
    all_entries.extend(run_cal_housing())
    all_entries.extend(run_ag_news())
    all_entries.extend(run_uci_har())

    out_path = OUT_DIR / "extra_entries.json"
    out_path.write_text(json.dumps(all_entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote {len(all_entries)} verified entries across 4 new benchmarks to {out_path}", flush=True)


if __name__ == "__main__":
    main()
