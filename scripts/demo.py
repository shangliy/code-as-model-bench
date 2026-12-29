#!/usr/bin/env python3
"""Zero-download live inference demo for CodeAsModel-Bench standalone pure-NumPy models.

Requires ONLY `numpy` (no datasets, no scikit-learn, no PyTorch).
Runs 3 standalone pure-NumPy Code-as-Model files live in <100 ms:
  1. AG News NLP Classifier (`agnews_final_hybrid.py`, 22.8 KB, zero vocabulary file)
  2. MNIST Digit Classifier (`final_solution.py`, 14.3 KB, deskewed HOG + RFF)
  3. California Housing Regressor (`cal_final_hybrid.py`, 3.82 KB, spatial RFF + linear)

Usage:
  python3 scripts/demo.py
  python3 scripts/demo.py --text "SpaceX launches Starship orbital test flight from Texas"
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def _load(rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(p.stem, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, p.stat().st_size


def _make_digit_0() -> np.ndarray:
    yy, xx = np.mgrid[0:28, 0:28]
    r = ((xx - 13.5) / 6.5) ** 2 + ((yy - 13.5) / 8.5) ** 2
    return np.clip(np.exp(-((np.sqrt(r) - 1.0) ** 2) / 0.08), 0.0, 1.0).astype(np.float32)


def _make_digit_1() -> np.ndarray:
    img = np.zeros((28, 28), dtype=np.float32)
    img[4:24, 13:16] = 1.0
    img[5:8, 11:14] = 0.75
    return img


def _make_digit_7() -> np.ndarray:
    img = np.zeros((28, 28), dtype=np.float32)
    img[5:8, 7:21] = 1.0
    for row in range(7, 24):
        col = int(round(19.5 - (row - 7) * 0.55))
        img[row, max(0, col - 1) : min(28, col + 2)] = 1.0
    return img


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run live zero-download inference on 3 standalone pure-NumPy Code-as-Model programs."
    )
    ap.add_argument(
        "--text",
        type=str,
        default=None,
        help="Optional custom English news headline to classify with the 22.8 KB AG News pure-NumPy model.",
    )
    args = ap.parse_args()

    print("CodeAsModel-Bench — Zero-Download Pure-NumPy Live Inference Demo")
    print("=" * 66)

    # 1. AG News NLP (22.8 KB, zero vocabulary file)
    ag_mod, ag_bytes = _load("benchmarks/tabular_nlp_timeseries/agnews_final_hybrid.py")
    if args.text:
        headlines = [args.text]
    else:
        headlines = [
            "UN Security Council meets in Geneva over ceasefire negotiations",
            "Lakers rally in fourth quarter to beat Celtics in NBA overtime thriller",
            "Federal Reserve holds interest rates steady as quarterly earnings top forecasts",
            "Researchers release open-source compiler optimization for sparse matrix kernels",
        ]
    t0 = time.perf_counter()
    ag_preds = ag_mod.predict_batch(headlines)
    ag_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[1] NLP · AG News (`agnews_final_hybrid.py`, {ag_bytes:,} B = {ag_bytes/1024:.1f} KB, pure NumPy) | {ag_ms:.1f} ms")
    for text, pred in zip(headlines, ag_preds):
        print(f"    -> [{AG_LABELS[int(pred)]:8s}] {text}")

    # 2. MNIST Digit Classification (14.3 KB)
    mn_mod, mn_bytes = _load("benchmarks/cv_mnist/final_solution.py")
    digits = np.stack([_make_digit_0(), _make_digit_1(), _make_digit_7()], axis=0)
    t0 = time.perf_counter()
    mn_preds = mn_mod.predict_batch(digits)
    mn_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[2] CV  · MNIST (`final_solution.py`, {mn_bytes:,} B = {mn_bytes/1024:.1f} KB, pure NumPy) | {mn_ms:.1f} ms")
    for name, pred in zip(["synthetic '0'", "synthetic '1'", "synthetic '7'"], mn_preds):
        print(f"    -> {name} predicted as digit {int(pred)}")

    # 3. California Housing Regression (3.82 KB)
    cal_mod, cal_bytes = _load("benchmarks/tabular_nlp_timeseries/cal_final_hybrid.py")
    # Features: [lon, lat, med_age, total_rooms, total_bedrooms, population, households, med_income($10k), ocean_code]
    districts = [
        ("San Francisco Bay (high income, coastal)", [-122.42, 37.77, 42.0, 2400.0, 460.0, 1050.0, 440.0, 8.2, 3.0]),
        ("Los Angeles Basin (mid-high income, <1H ocean)", [-118.25, 34.05, 32.0, 2600.0, 520.0, 1400.0, 490.0, 5.1, 0.0]),
        ("Central Valley Inland (moderate income)", [-119.78, 36.74, 24.0, 2100.0, 430.0, 1300.0, 410.0, 2.8, 1.0]),
    ]
    X_cal = np.array([row for _, row in districts], dtype=np.float32)
    t0 = time.perf_counter()
    cal_preds = cal_mod.predict_batch(X_cal)
    cal_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[3] Tab · California Housing (`cal_final_hybrid.py`, {cal_bytes:,} B = {cal_bytes/1024:.2f} KB, pure NumPy) | {cal_ms:.1f} ms")
    for (label, _), pred in zip(districts, cal_preds):
        print(f"    -> ${float(pred) * 100_000:,.0f}  ({label})")

    print("\nAll 3 models ran locally with pure NumPy only (zero PyTorch / TensorFlow / sklearn).")
    print("Next: `python3 scripts/validate_repo.py` or see `docs/DATASETS.md` for full 13-benchmark verification.")


if __name__ == "__main__":
    main()
