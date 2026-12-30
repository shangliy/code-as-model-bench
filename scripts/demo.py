#!/usr/bin/env python3
"""Zero-download live inference & algorithm demo for CodeAsModel-Bench v3.

Requires ONLY `numpy` (no datasets, no scikit-learn, no PyTorch).
Runs 5 standalone Code-as-Model files live in <150 ms:
  1. AG News NLP Classifier (`agnews_final_hybrid.py`, 22.8 KB, zero vocabulary file)
  2. MNIST Digit Classifier (`final_solution.py`, 14.3 KB, deskewed HOG + RFF)
  3. California Housing Regressor (`cal_final_hybrid.py`, 3.82 KB, spatial RFF + linear)
  4. Systems Cache Eviction (`final_policy.py`, 7.43 KB stdlib-only RHG-Cache vs LRU)
  5. SciML OOD Kepler Physics (`final_physics.py`, 16.2 KB symbolic discovery vs Poly-3)

Usage:
  python3 scripts/demo.py
  python3 scripts/demo.py --text "SpaceX launches Starship orbital test flight from Texas"
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def _load(rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(f"demo_{p.parent.name}_{p.stem}", p)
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


def _run_lru(keys: list[int], cap: int) -> float:
    od: OrderedDict[int, None] = OrderedDict()
    hits = 0
    for k in keys:
        if k in od:
            od.move_to_end(k)
            hits += 1
        else:
            if len(od) >= cap:
                od.popitem(last=False)
            od[k] = None
    return hits / max(len(keys), 1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run live zero-download demos on 5 standalone Code-as-Model programs (v2 + v3)."
    )
    ap.add_argument(
        "--text",
        type=str,
        default=None,
        help="Optional custom English news headline to classify with the 22.8 KB AG News pure-NumPy model.",
    )
    args = ap.parse_args()

    print("CodeAsModel-Bench v3 — Zero-Download Pure-Python/NumPy Live Demo")
    print("=" * 68)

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

    # 4. v3 Systems · Cache Eviction (7.43 KB stdlib-only RHG-Cache vs LRU)
    cache_mod, cache_bytes = _load("benchmarks/v3_cache_eviction/final_policy.py")
    cap = 64
    # Deterministic looping working set (72 keys > cap=64) + one-hit-wonder scan bursts
    trace: list[int] = []
    scan_id = 10_000
    for step in range(4_000):
        if step % 10 < 7:
            trace.append(step % 72)
        else:
            scan_id += 1
            trace.append(scan_id)
    lru_hr = _run_lru(trace, cap)
    t0 = time.perf_counter()
    pol = cache_mod.CachePolicy(cap)
    rhg_hits = sum(1 for k in trace if pol.access(k))
    rhg_hr = rhg_hits / len(trace)
    cache_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[4] Sys · Cache Eviction (`final_policy.py`, {cache_bytes:,} B = {cache_bytes/1024:.2f} KB, stdlib-only) | {cache_ms:.1f} ms")
    print(f"    -> 4,000-op loop(72)+scan trace (cap={cap}): RHG-Cache hit rate {rhg_hr*100:.2f}% vs. LRU {lru_hr*100:.2f}% (+{(rhg_hr - lru_hr)*100:.2f} pp)")

    # 5. v3 SciML · OOD Symbolic Physics (16.2 KB pure NumPy, Kepler 1/r^2 extrapolation)
    phys_mod, phys_bytes = _load("benchmarks/v3_algo_ood/final_physics.py")
    rng = np.random.default_rng(2026)
    m1_tr = rng.uniform(1.0, 4.0, 220)
    m2_tr = rng.uniform(1.0, 4.0, 220)
    r_tr = rng.uniform(1.8, 3.6, 220)
    X_tr = np.column_stack([m1_tr, m2_tr, r_tr])
    y_tr = (6.674 * m1_tr * m2_tr / (r_tr ** 2)) * (1.0 + rng.normal(0.0, 0.01, 220))
    # Strict OOD regime: unseen near-field radius r in [0.7, 1.2] (up to 6x higher force!)
    m1_te = rng.uniform(1.0, 4.0, 120)
    m2_te = rng.uniform(1.0, 4.0, 120)
    r_te = rng.uniform(0.7, 1.2, 120)
    X_te = np.column_stack([m1_te, m2_te, r_te])
    y_te = 6.674 * m1_te * m2_te / (r_te ** 2)
    t0 = time.perf_counter()
    y_hat = phys_mod.fit_and_predict(X_tr, y_tr, X_te)
    phys_ms = (time.perf_counter() - t0) * 1000.0
    r2_code = 1.0 - float(np.sum((y_te - y_hat) ** 2) / np.sum((y_te - np.mean(y_te)) ** 2))
    # Compare against simple linear/quadratic polynomial fit on X_tr
    A_tr = np.column_stack([np.ones(len(X_tr)), X_tr, X_tr ** 2])
    A_te = np.column_stack([np.ones(len(X_te)), X_te, X_te ** 2])
    w_poly = np.linalg.lstsq(A_tr, y_tr, rcond=None)[0]
    y_poly = A_te @ w_poly
    r2_poly = 1.0 - float(np.sum((y_te - y_poly) ** 2) / np.sum((y_te - np.mean(y_te)) ** 2))
    print(f"\n[5] Sci · OOD Physics (`final_physics.py`, {phys_bytes:,} B = {phys_bytes/1024:.1f} KB, pure NumPy) | {phys_ms:.1f} ms")
    print(f"    -> Kepler F=G*m1*m2/r^2 (train r∈[1.8,3.6] -> unseen OOD r∈[0.7,1.2]): Code OOD R²={r2_code:.4f} vs. Poly-2 R²={r2_poly:.4f}")

    print("\nAll 5 models ran locally with pure Python/NumPy only (zero PyTorch / TensorFlow / sklearn).")
    print("Next: `python3 scripts/verify_all_results.py --only cache_eviction,bandit_drift,ood_physics --no-write` (zero downloads!)")


if __name__ == "__main__":
    main()
