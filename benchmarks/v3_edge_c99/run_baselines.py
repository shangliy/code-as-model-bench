#!/usr/bin/env python3
"""Real Traditional ML Baselines for Benchmark #15 (edge_imu_c99: Raw 9x128 50Hz IMU Waveforms).

Fits strictly on the 17 train subjects (raw 9x128 = 1,152 waveform samples flattened),
evaluates on the 4 val subjects and the 9 completely unseen official test subjects (2,947 windows).
Measures exact test accuracy, Macro-F1, min_class_recall, 95% Wilson CI, serialized pickle size,
and single-threaded CPU inference latency in microseconds per window (us / win).
"""

from __future__ import annotations

import os

# Enforce fair single-threaded CPU inference to match single-threaded ANSI C99
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_gate import compute_macro_f1, load_raw_uci_har_splits, wilson_ci_95


def run_baselines(data_dir: Path | None = None, output_path: Path | None = None) -> list[dict[str, Any]]:
    X_tr, y_tr, X_val, y_val, X_test, y_test, split_meta = load_raw_uci_har_splits(data_dir=data_dir)

    X_tr_flat = np.ascontiguousarray(X_tr.reshape(len(X_tr), -1), dtype=np.float32)
    X_val_flat = np.ascontiguousarray(X_val.reshape(len(X_val), -1), dtype=np.float32)
    X_test_flat = np.ascontiguousarray(X_test.reshape(len(X_test), -1), dtype=np.float32)

    print(
        f"[edge_imu_c99 baselines] Raw flattened dim={X_tr_flat.shape[1]} | "
        f"train={len(y_tr)} (17 subj) | val={len(y_val)} (4 subj) | test={len(y_test)} (9 unseen subj)",
        flush=True,
    )

    specs = [
        (
            "edge_trad_logreg",
            "Logistic Regression (L-BFGS, Raw 1152D)",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=400, C=0.5, random_state=42),
            ),
            "StandardScaler + Multinomial L2 Logistic Regression directly on raw 9x128=1,152 IMU waveform samples.",
        ),
        (
            "edge_trad_rf",
            "Random Forest (100 trees, Raw 1152D)",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=24,
                n_jobs=1,
                random_state=42,
            ),
            "100 CART trees fit directly on raw 9x128=1,152 IMU waveform samples (single-threaded inference).",
        ),
        (
            "edge_trad_hgb",
            "HistGradientBoosting (GBDT, Raw 1152D)",
            HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=8,
                learning_rate=0.08,
                random_state=42,
            ),
            "Histogram GBDT fit directly on raw 9x128=1,152 IMU waveform samples (subject-disjoint).",
        ),
        (
            "edge_trad_mlp",
            "MLP Neural Net (128-64, Adam, Raw 1152D)",
            make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    max_iter=80,
                    alpha=1e-3,
                    early_stopping=True,
                    n_iter_no_change=10,
                    random_state=42,
                ),
            ),
            "StandardScaler + 2-hidden-layer MLP (128-64 ReLU, Adam) directly on raw 9x128=1,152 IMU waveforms.",
        ),
    ]

    entries: list[dict[str, Any]] = []
    for mid, name, clf, desc in specs:
        t_fit = time.perf_counter()
        clf.fit(X_tr_flat, y_tr)
        fit_sec = time.perf_counter() - t_fit

        val_preds = clf.predict(X_val_flat)
        _ = clf.predict(X_val_flat[:64])

        # Timed batch inference across all 2,947 test windows (median of repeated runs)
        t0 = time.perf_counter()
        test_preds = clf.predict(X_test_flat)
        first_elapsed = time.perf_counter() - t0
        repeats = 5 if first_elapsed < 0.25 else 3
        times = [first_elapsed]
        for _ in range(repeats - 1):
            ts = time.perf_counter()
            _ = clf.predict(X_test_flat)
            times.append(time.perf_counter() - ts)
        med_sec = float(np.median(times))
        us_per_win = round((med_sec / len(y_test)) * 1e6, 3)

        val_acc = float(np.mean(val_preds == y_val))
        te_correct = int(np.sum(test_preds == y_test))
        te_acc = te_correct / len(y_test)
        macro_f1 = compute_macro_f1(y_test, test_preds, n_classes=6)
        per_class_recall = {
            str(c): round(float(np.mean(test_preds[y_test == c] == c)), 4)
            for c in range(6)
        }
        min_rec = min(per_class_recall.values())
        size_bytes = len(pickle.dumps(clf, protocol=pickle.HIGHEST_PROTOCOL))

        print(
            f"  [{mid:16s}] Val={val_acc:.5f} | Test={te_acc:.5f} | F1={macro_f1:.5f} | "
            f"minRec={min_rec:.4f} | size={size_bytes:>10,d}B | {us_per_win:8.3f} us/win | fit={fit_sec:.1f}s",
            flush=True,
        )

        entries.append({
            "id": mid,
            "benchmark": "edge_imu_c99",
            "domain": "edge_dsp_c99",
            "name": name,
            "paradigm": "traditional_ml",
            "verification": "local_verified",
            "description": desc,
            "primary_metric": round(te_acc, 5),
            "primary_ci95": wilson_ci_95(te_correct, len(y_test)),
            "val_metric": round(val_acc, 5),
            "secondary_metrics": {
                "macro_f1": round(macro_f1, 5),
                "min_class_recall": min_rec,
                "val_test_gap": round(val_acc - te_acc, 5),
                "per_class_recall": per_class_recall,
                "latency_unit": "us / win",
                "fit_seconds": round(fit_sec, 2),
            },
            "size_bytes": size_bytes,
            "latency_ms": us_per_win,
            "framework": "scikit-learn",
            "source_file": "benchmarks/v3_edge_c99/run_baselines.py",
        })

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "benchmark": "edge_imu_c99",
            "split": split_meta,
            "latency_unit": "us / win",
            "entries": entries,
        }
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description="Traditional ML Baselines on Raw 9x128 UCI HAR Waveforms")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or REPO_ROOT/data)",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "out" / "baselines.json",
        help="Output JSON path for baseline results",
    )
    args = ap.parse_args()
    try:
        run_baselines(data_dir=args.data_dir, output_path=args.output)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
