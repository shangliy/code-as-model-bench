#!/usr/bin/env python3
"""Run real Traditional ML Baselines (scikit-learn / classic CF) on the EXACT same zero-leakage splits
as our Code-as-Model benchmarks across all 5 datasets:
  - CV: MNIST, Fashion-MNIST, CIFAR-10 (LogisticRegression, RandomForest, HistGradientBoosting, MLP)
  - RecSys: MovieLens-100K, MovieLens-1M (User-kNN, NMF)

Measures exact held-out test metrics, 95% CIs, serialized model size (pickle bytes), and CPU latency!
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cv_mnist_gate = None
cv_hard_gate = None
rec100k_gate = None
rec1m_gate = None


def _init_gates() -> None:
    global cv_mnist_gate, cv_hard_gate, rec100k_gate, rec1m_gate
    for sub in ("cv_mnist", "cv_hard", "recsys_ml100k", "recsys_ml1m"):
        p = str(BENCH_DIR / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    cv_mnist_gate = _load_mod("cv_mnist_gate", BENCH_DIR / "cv_mnist/eval_gate.py")
    cv_hard_gate = _load_mod("cv_hard_gate", BENCH_DIR / "cv_hard/eval_gate.py")
    rec100k_gate = _load_mod("rec100k_gate", BENCH_DIR / "recsys_ml100k/eval_gate.py")
    rec1m_gate = _load_mod("rec1m_gate", BENCH_DIR / "recsys_ml1m/eval_gate.py")


def wilson_ci(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / max(n, 1)
    d = 1.0 + z * z / max(n, 1)
    c = (p + z * z / (2.0 * max(n, 1))) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * max(n, 1))) / max(n, 1)) / d
    return [round(max(0.0, c - h), 5), round(min(1.0, c + h), 5)]


def eval_sklearn_cv(dataset: str, x_tr, y_tr, x_val, y_val, x_test, y_test, models: list[tuple[str, str, Any, str]]) -> list[dict]:
    Xtr = x_tr.reshape(len(x_tr), -1).astype(np.float32)
    Xva = x_val.reshape(len(x_val), -1).astype(np.float32)
    Xte = x_test.reshape(len(x_test), -1).astype(np.float32)

    results = []
    for mid, name, clf, desc in models:
        t0 = time.perf_counter()
        clf.fit(Xtr, y_tr)
        fit_s = round(time.perf_counter() - t0, 2)

        val_p = clf.predict(Xva)
        t1 = time.perf_counter()
        test_p = clf.predict(Xte)
        inf_ms_1k = round(((time.perf_counter() - t1) / len(Xte)) * 1000.0 * 1000.0, 2)

        val_acc = float(np.mean(val_p == y_val))
        test_c = int(np.sum(test_p == y_test))
        test_acc = test_c / len(y_test)
        min_rec = min(float(np.mean(test_p[y_test == c] == c)) for c in range(10))
        model_bytes = len(pickle.dumps(clf, protocol=pickle.HIGHEST_PROTOCOL))

        print(f"[{dataset}] {name:28s} | test={test_acc:.4f} | val={val_acc:.4f} | size={model_bytes:>10,d}B | {inf_ms_1k:7.2f}ms/1k | fit={fit_s}s", flush=True)
        results.append({
            "id": mid,
            "benchmark": dataset,
            "domain": "cv",
            "name": name,
            "paradigm": "traditional_ml",
            "verification": "local_verified",
            "description": desc,
            "primary_metric": round(test_acc, 5),
            "primary_ci95": wilson_ci(test_c, len(y_test)),
            "val_metric": round(val_acc, 5),
            "secondary_metrics": {
                "min_class_recall": round(min_rec, 4),
                "val_test_gap": round(val_acc - test_acc, 5),
                "fit_sec": fit_s,
            },
            "size_bytes": model_bytes,
            "latency_ms": inf_ms_1k,
            "framework": "scikit-learn",
        })
    return results


def eval_recsys_extra_baselines() -> list[dict]:
    out = []

    # 1. MovieLens-100K: User-kNN (Cosine) & NMF (k=24)
    d100 = rec100k_gate.load_ml100k_chronological()
    n_u, n_i = d100["n_users"], d100["n_items"]
    X = np.zeros((n_u, n_i), dtype=np.float32)
    for u, i, r, ts in d100["train_rows"]:
        X[u, i] = 1.0

    # User-kNN (Cosine)
    t0 = time.perf_counter()
    un = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    U_sim = un @ un.T
    np.fill_diagonal(U_sim, 0.0)
    S_uknn = U_sim @ X
    ms_uknn = round((time.perf_counter() - t0) * 1000.0, 2)
    vm_uk = rec100k_gate.rank_metrics_at_k(S_uknn, d100["train_seen"], d100["val_targets"], d100["tail_items"], k=10)
    tm_uk = rec100k_gate.rank_metrics_at_k(S_uknn, d100["val_seen_all"], d100["test_targets"], d100["tail_items"], k=10)
    print(f"[ml-100k] User-kNN (Cosine) | test_ndcg={tm_uk['ndcg@10']:.5f} | recall={tm_uk['recall@10']:.5f} | cov={tm_uk['catalog_coverage@10']:.4f}", flush=True)
    out.append({
        "id": "ml100k_trad_user_knn",
        "benchmark": "ml-100k",
        "domain": "recsys",
        "name": "User-kNN (Cosine CF)",
        "paradigm": "traditional_ml",
        "verification": "local_verified",
        "description": "Classic user-based collaborative filtering via cosine user-user similarity matrix.",
        "primary_metric": tm_uk["ndcg@10"],
        "primary_ci95": tm_uk["ndcg@10_ci95"],
        "val_metric": vm_uk["ndcg@10"],
        "secondary_metrics": {
            "recall@10": tm_uk["recall@10"],
            "hit_rate@10": tm_uk["hit_rate@10"],
            "tail_recall@10": tm_uk["tail_recall@10"],
            "catalog_coverage@10": tm_uk["catalog_coverage@10"],
        },
        "size_bytes": int(U_sim.nbytes),
        "latency_ms": ms_uknn,
        "framework": "numpy/classic-cf",
    })

    # NMF (k=24)
    t0 = time.perf_counter()
    nmf = NMF(n_components=24, init="nndsvda", max_iter=150, random_state=42)
    W_nmf = nmf.fit_transform(X)
    H_nmf = nmf.components_
    S_nmf = W_nmf @ H_nmf
    ms_nmf = round((time.perf_counter() - t0) * 1000.0, 2)
    vm_nmf = rec100k_gate.rank_metrics_at_k(S_nmf, d100["train_seen"], d100["val_targets"], d100["tail_items"], k=10)
    tm_nmf = rec100k_gate.rank_metrics_at_k(S_nmf, d100["val_seen_all"], d100["test_targets"], d100["tail_items"], k=10)
    sz_nmf = len(pickle.dumps((W_nmf.astype(np.float32), H_nmf.astype(np.float32)), protocol=pickle.HIGHEST_PROTOCOL))
    print(f"[ml-100k] NMF (k=24)        | test_ndcg={tm_nmf['ndcg@10']:.5f} | recall={tm_nmf['recall@10']:.5f} | cov={tm_nmf['catalog_coverage@10']:.4f}", flush=True)
    out.append({
        "id": "ml100k_trad_nmf",
        "benchmark": "ml-100k",
        "domain": "recsys",
        "name": "NMF Matrix Factorization (k=24)",
        "paradigm": "traditional_ml",
        "verification": "local_verified",
        "description": "Non-negative Matrix Factorization (sklearn NMF, 24 latent factors) on chronological train split.",
        "primary_metric": tm_nmf["ndcg@10"],
        "primary_ci95": tm_nmf["ndcg@10_ci95"],
        "val_metric": vm_nmf["ndcg@10"],
        "secondary_metrics": {
            "recall@10": tm_nmf["recall@10"],
            "hit_rate@10": tm_nmf["hit_rate@10"],
            "tail_recall@10": tm_nmf["tail_recall@10"],
            "catalog_coverage@10": tm_nmf["catalog_coverage@10"],
        },
        "size_bytes": sz_nmf,
        "latency_ms": ms_nmf,
        "framework": "scikit-learn",
    })

    # 2. MovieLens-1M: User-kNN & NMF (k=32)
    d1m = rec1m_gate.load_ml1m_chronological()
    u, i, r, ts = d1m["train_arrays"]
    n_u1, n_i1 = d1m["n_users"], d1m["n_items"]
    X1 = sparse.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)), shape=(n_u1, n_i1))

    # User-kNN (Cosine, batched!)
    t0 = time.perf_counter()
    u_norms = np.sqrt(np.asarray(X1.sum(axis=1)).ravel()) + 1e-8
    X1n = X1.multiply((1.0 / u_norms)[:, None]).tocsr()
    # Keep top-100 cosine neighbors or full dense U_sim (6040x6040 fp32 = 146MB, fast!)
    U1_sim = (X1n @ X1n.T).toarray().astype(np.float32)
    np.fill_diagonal(U1_sim, 0.0)
    ms_u1 = round((time.perf_counter() - t0) * 1000.0, 2)
    fn_u1 = lambda s, e: U1_sim[s:e] @ X1
    vm_u1 = rec1m_gate.rank_metrics_batched(fn_u1, n_u1, n_i1, d1m["train_seen"], d1m["val_targets"], d1m["tail_items"], k=10)
    tm_u1 = rec1m_gate.rank_metrics_batched(fn_u1, n_u1, n_i1, d1m["val_seen_all"], d1m["test_targets"], d1m["tail_items"], k=10)
    print(f"[ml-1m]   User-kNN (Cosine) | test_ndcg={tm_u1['ndcg@10']:.5f} | recall={tm_u1['recall@10']:.5f} | cov={tm_u1['catalog_coverage@10']:.4f}", flush=True)
    out.append({
        "id": "ml1m_trad_user_knn",
        "benchmark": "ml-1m",
        "domain": "recsys",
        "name": "User-kNN (Cosine CF)",
        "paradigm": "traditional_ml",
        "verification": "local_verified",
        "description": "Classic user-based cosine collaborative filtering on 6,040 x 3,706 MovieLens-1M matrix.",
        "primary_metric": tm_u1["ndcg@10"],
        "primary_ci95": tm_u1["ndcg@10_ci95"],
        "val_metric": vm_u1["ndcg@10"],
        "secondary_metrics": {
            "recall@10": tm_u1["recall@10"],
            "hit_rate@10": tm_u1["hit_rate@10"],
            "tail_recall@10": tm_u1["tail_recall@10"],
            "catalog_coverage@10": tm_u1["catalog_coverage@10"],
        },
        "size_bytes": int(U1_sim.nbytes),
        "latency_ms": ms_u1,
        "framework": "scipy/classic-cf",
    })

    # NMF (k=32) on ML-1M
    t0 = time.perf_counter()
    nmf1 = NMF(n_components=32, init="nndsvda", max_iter=100, random_state=42)
    W1 = nmf1.fit_transform(X1).astype(np.float32)
    H1 = nmf1.components_.astype(np.float32)
    ms_n1 = round((time.perf_counter() - t0) * 1000.0, 2)
    fn_n1 = lambda s, e: W1[s:e] @ H1
    vm_n1 = rec1m_gate.rank_metrics_batched(fn_n1, n_u1, n_i1, d1m["train_seen"], d1m["val_targets"], d1m["tail_items"], k=10)
    tm_n1 = rec1m_gate.rank_metrics_batched(fn_n1, n_u1, n_i1, d1m["val_seen_all"], d1m["test_targets"], d1m["tail_items"], k=10)
    sz_n1 = len(pickle.dumps((W1, H1), protocol=pickle.HIGHEST_PROTOCOL))
    print(f"[ml-1m]   NMF (k=32)        | test_ndcg={tm_n1['ndcg@10']:.5f} | recall={tm_n1['recall@10']:.5f} | cov={tm_n1['catalog_coverage@10']:.4f}", flush=True)
    out.append({
        "id": "ml1m_trad_nmf",
        "benchmark": "ml-1m",
        "domain": "recsys",
        "name": "NMF Matrix Factorization (k=32)",
        "paradigm": "traditional_ml",
        "verification": "local_verified",
        "description": "Non-negative Matrix Factorization (sklearn NMF, 32 latent factors) on MovieLens-1M chronological train.",
        "primary_metric": tm_n1["ndcg@10"],
        "primary_ci95": tm_n1["ndcg@10_ci95"],
        "val_metric": vm_n1["ndcg@10"],
        "secondary_metrics": {
            "recall@10": tm_n1["recall@10"],
            "hit_rate@10": tm_n1["hit_rate@10"],
            "tail_recall@10": tm_n1["tail_recall@10"],
            "catalog_coverage@10": tm_n1["catalog_coverage@10"],
        },
        "size_bytes": sz_n1,
        "latency_ms": ms_n1,
        "framework": "scikit-learn",
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Traditional ML baselines (scikit-learn / classic CF) on the exact zero-leakage splits."
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or ./data)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "leaderboard",
        help="Output directory for traditional_baselines.json",
    )
    args = ap.parse_args()
    if args.data_dir is not None:
        os.environ["CODEASMODEL_DATA_DIR"] = str(args.data_dir)
    _init_gates()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    # 1. MNIST sklearn baselines
    x_tr, y_tr, x_val, y_val, x_te, y_te = cv_mnist_gate.load_mnist_splits(args.data_dir)
    all_rows.extend(eval_sklearn_cv(
        "mnist", x_tr, y_tr, x_val, y_val, x_te, y_te,
        [
            ("mnist_trad_logreg", "Logistic Regression (L-BFGS)", LogisticRegression(max_iter=100, C=1.0, random_state=42), "Multinomial L2 Logistic Regression on 784 raw pixels."),
            ("mnist_trad_rf", "Random Forest (100 trees)", RandomForestClassifier(n_estimators=100, max_depth=24, n_jobs=-1, random_state=42), "Ensemble of 100 CART decision trees on raw pixels."),
            ("mnist_trad_hgb", "HistGradientBoosting (GBDT)", HistGradientBoostingClassifier(max_iter=100, max_depth=8, random_state=42), "Histogram-based Gradient Boosted Decision Trees (LightGBM-style) on raw pixels."),
            ("mnist_trad_mlp", "MLP Neural Net (128 hidden, SGD/Adam)", MLPClassifier(hidden_layer_sizes=(128,), max_iter=25, random_state=42), "1-hidden-layer 128-unit neural network trained via Adam backpropagation."),
        ],
    ))

    # 2. Fashion-MNIST sklearn baselines
    x_tr, y_tr, x_val, y_val, x_te, y_te = cv_hard_gate.load_fmnist_splits(args.data_dir)
    all_rows.extend(eval_sklearn_cv(
        "fmnist", x_tr, y_tr, x_val, y_val, x_te, y_te,
        [
            ("fmnist_trad_logreg", "Logistic Regression (L-BFGS)", LogisticRegression(max_iter=100, C=0.5, random_state=42), "Multinomial L2 Logistic Regression on 784 raw clothing pixels."),
            ("fmnist_trad_rf", "Random Forest (100 trees)", RandomForestClassifier(n_estimators=100, max_depth=24, n_jobs=-1, random_state=42), "Ensemble of 100 CART decision trees on raw Fashion-MNIST pixels."),
            ("fmnist_trad_hgb", "HistGradientBoosting (GBDT)", HistGradientBoostingClassifier(max_iter=100, max_depth=8, random_state=42), "Histogram Gradient Boosted Decision Trees on raw Fashion-MNIST pixels."),
            ("fmnist_trad_mlp", "MLP Neural Net (128 hidden, Adam)", MLPClassifier(hidden_layer_sizes=(128,), max_iter=25, random_state=42), "1-hidden-layer 128-unit neural network trained via Adam backpropagation."),
        ],
    ))

    # 3. CIFAR-10 sklearn baselines (use fast, representative traditional ML models on 3,072 raw RGB pixels)
    x_tr, y_tr, x_val, y_val, x_te, y_te = cv_hard_gate.load_cifar10_splits(args.data_dir)
    all_rows.extend(eval_sklearn_cv(
        "cifar10", x_tr, y_tr, x_val, y_val, x_te, y_te,
        [
            ("cifar10_trad_logreg", "Logistic Regression (L-BFGS)", LogisticRegression(max_iter=60, C=0.1, random_state=42), "Multinomial L2 Logistic Regression on 3,072 raw RGB pixels."),
            ("cifar10_trad_rf", "Random Forest (100 trees)", RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42), "Ensemble of 100 CART decision trees on 3,072 raw RGB pixels."),
            ("cifar10_trad_mlp", "MLP Neural Net (128 hidden, Adam)", MLPClassifier(hidden_layer_sizes=(128,), max_iter=20, random_state=42), "1-hidden-layer 128-unit neural network trained via Adam on raw RGB pixels."),
        ],
    ))

    # 4. RecSys extra baselines
    all_rows.extend(eval_recsys_extra_baselines())

    (out_dir / "traditional_baselines.json").write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {len(all_rows)} verified traditional ML baseline entries to {out_dir / 'traditional_baselines.json'}", flush=True)


if __name__ == "__main__":
    main()
