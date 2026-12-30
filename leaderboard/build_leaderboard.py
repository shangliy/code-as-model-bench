#!/usr/bin/env python3
"""CodeAsModel-Bench v2.0 Leaderboard Generator.

Aggregates all 13 verified benchmarks (CV Classification/Keypoints/Segmentation, RecSys CF/Sequential/Social-Graph,
Tabular Classification/Regression, NLP, Time-Series), merges verified online published references
(`online_references.json`) and cryptographic re-verification receipts (`docs/verification_report.json`),
and generates a self-contained zero-CDN interactive HTML leaderboard with SSR fallback and JSON-LD for GitHub Pages.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
LB_DIR = REPO_ROOT / "leaderboard"
BENCH_DIR = REPO_ROOT / "benchmarks"
DOCS_DIR = REPO_ROOT / "docs"
GH_BASE = "https://github.com/shangliy/code-as-model-bench/blob/main"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_gate(path: Path) -> dict[str, Any]:
    raw = _load_json(path)
    if "metrics" in raw:
        return raw
    tail = (raw.get("cmd_result") or {}).get("output_tail") or ""
    if tail.strip().startswith("{"):
        inner = json.loads(tail)
        inner["porg_verdict"] = raw.get("verdict")
        return inner
    raise ValueError(f"Unrecognized gate report format in {path}")


def _compute_pareto_flags(entries: list[dict[str, Any]]) -> None:
    """Mark Pareto-optimal entries per benchmark on (primary_metric MAX, size_bytes MIN) over local verified entries."""
    by_bench: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        e["is_pareto"] = False
        if e["verification"] != "external_ref" and e.get("size_bytes") is not None:
            by_bench.setdefault(e["benchmark"], []).append(e)

    for _, rows in by_bench.items():
        rows_sorted = sorted(rows, key=lambda r: (r["size_bytes"], -r["primary_metric"]))
        best_so_far = -1e9
        for r in rows_sorted:
            if r["primary_metric"] > best_so_far + 1e-9:
                r["is_pareto"] = True
                best_so_far = r["primary_metric"]


def collect_entries() -> dict[str, Any]:
    entries: list[dict[str, Any]] = []

    # 1. Local sklearn baselines for initial 5 benchmarks
    trad_path = LB_DIR / "traditional_baselines.json"
    if trad_path.is_file():
        for row in _load_json(trad_path):
            if not row.get("source_file"):
                row["source_file"] = "leaderboard/run_traditional_baselines.py"
            entries.append(row)

    # 2. Extra 4 benchmarks (UCI Adult, California Housing, AG News, UCI HAR)
    extra_path = BENCH_DIR / "tabular_nlp_timeseries/extra_entries.json"
    if extra_path.is_file():
        for row in _load_json(extra_path):
            sf = row.get("source_file", "")
            if sf.startswith("extra_benchmarks/"):
                row["source_file"] = sf.replace("extra_benchmarks/", "benchmarks/tabular_nlp_timeseries/", 1)
            entries.append(row)

    # 3. Harder 4 benchmarks (COCO-Pose 17-KP, Penn-Fudan Seg, Amazon Sequential, Last.fm-2K Social)
    hard_path = BENCH_DIR / "hard_cv_recsys/hard_entries.json"
    if hard_path.is_file():
        entries.extend(_load_json(hard_path))

    # 3b. v3 Automated Algorithm Discovery tracks (Cache Eviction, Bare-Metal C99 IMU, Bandit Drift, OOD Physics)
    for v3_rel in (
        "v3_cache_eviction/out/entries.json",
        "v3_edge_c99/out/entries.json",
        "v3_algo_ood/out/entries.json",
    ):
        v3_path = BENCH_DIR / v3_rel
        if v3_path.is_file():
            raw_v3 = _load_json(v3_path)
            v3_rows = raw_v3.get("entries", []) if isinstance(raw_v3, dict) else raw_v3
            entries.extend(v3_rows)

    # 4. CV — MNIST
    mnist_base = _load_json(BENCH_DIR / "cv_mnist/out/baselines.json")
    entries.extend([
        {
            "id": "mnist_trad_nc", "benchmark": "mnist", "domain": "cv",
            "name": "Nearest Centroid (Raw 784 px)", "paradigm": "traditional_ml",
            "verification": "local_verified", "description": "Euclidean distance to 10 class-mean 28x28 templates (float32).",
            "primary_metric": mnist_base["nearest_centroid_raw784"]["test_accuracy"], "primary_ci95": None,
            "val_metric": mnist_base["nearest_centroid_raw784"]["val_accuracy"],
            "secondary_metrics": {"val_test_gap": round(mnist_base["nearest_centroid_raw784"]["val_accuracy"] - mnist_base["nearest_centroid_raw784"]["test_accuracy"], 5)},
            "size_bytes": mnist_base["nearest_centroid_raw784"]["weight_bytes_fp32"], "latency_ms": None,
            "framework": "numpy/classic", "source_file": "benchmarks/cv_mnist/search_and_evolve.py",
        },
        {
            "id": "mnist_trad_ridge", "benchmark": "mnist", "domain": "cv",
            "name": "Linear Ridge Regression (Raw 784 px)", "paradigm": "traditional_ml",
            "verification": "local_verified", "description": "Closed-form L2 Ridge classifier directly on flattened 784 raw pixels (float32).",
            "primary_metric": mnist_base["linear_ridge_raw784"]["test_accuracy"], "primary_ci95": None,
            "val_metric": mnist_base["linear_ridge_raw784"]["val_accuracy"],
            "secondary_metrics": {"val_test_gap": round(mnist_base["linear_ridge_raw784"]["val_accuracy"] - mnist_base["linear_ridge_raw784"]["test_accuracy"], 5)},
            "size_bytes": mnist_base["linear_ridge_raw784"]["weight_bytes_fp32"], "latency_ms": None,
            "framework": "numpy/classic", "source_file": "benchmarks/cv_mnist/search_and_evolve.py",
        },
    ])
    for gid, fname, label, desc, snippet in [
        ("mnist_code_track_a", "gate_a.json", "Track A: Curvature-Spectral 4-bit Nibble",
         "Cranmer-inspired 57-dim X*d(d(X)) -> irfftn features with 4-bit nibble-packed weights + zlib/b85 (654B executable core; 2,090B annotated file).",
         "W = (stack([u>>4, u&15], 1).reshape(10,57) - 7.) * s\np = lambda X: argmax(W @ fft.irfftn(X * d(d(X))).T[:,:3].flat[:57])"),
        ("mnist_code_track_b", "gate_b.json", "Track B: Deskewed Micro-HOG + Zero-Byte RFF-800",
         "Pure-NumPy moment deskewing + 4x4/2x2 oriented gradients + 2D FFT + zero-byte-seed RFF (D=800) + closed-form Ridge.",
         "Z = (_extract_deskew_hog_fft(X) - _MU) / _SD\nH = np.cos(Z @ _R_from_seed + _B); y_hat = np.argmax(H @ _W_q5, axis=1)"),
        ("mnist_code_hybrid", "final_gate.json", "Final Hybrid: Deskew HOG + Curvature-Spectral + RFF-2000",
         "TOURNAMENT_JUDGE hybrid fusing Track A 57-dim curvature-spectral + Track B 245-dim deskewed HOG + multi-scale zero-byte RFF (D=2000) + 4-bit nibble packing.",
         "F = concat([pool7, hog4, hog2, fft2d, irfftn(X*d(d(X)))[:57]])\nH = np.cos(((F - _MU)/_SD) @ _R_multiscale_seed + _B); y_hat = np.argmax(H @ _W_q4_nibble, axis=1)"),
    ]:
        g = _load_gate(BENCH_DIR / "cv_mnist/out" / fname)
        m = g["metrics"]
        entries.append({
            "id": gid, "benchmark": "mnist", "domain": "cv", "name": label,
            "paradigm": "code_as_model", "verification": "porg_gate_pass" if g["passed"] else "local_verified",
            "description": desc, "primary_metric": m["test_accuracy"], "primary_ci95": m["test_ci95"],
            "val_metric": m["val_accuracy"],
            "secondary_metrics": {"min_class_recall": m["min_class_recall"], "val_test_gap": m["val_test_gap"], "file_bytes": m["file_bytes"]},
            "size_bytes": m["core_bytes"], "file_bytes": m["file_bytes"], "latency_ms": m["latency_ms_per_1k"],
            "framework": "pure-numpy", "code_snippet": snippet, "source_file": f"benchmarks/cv_mnist/{g['candidate']}",
        })

    # 5. CV — Fashion-MNIST & CIFAR-10
    hard_base = _load_json(BENCH_DIR / "cv_hard/out/baselines.json")
    entries.extend([
        {"id": "fmnist_trad_nc", "benchmark": "fmnist", "domain": "cv", "name": "Nearest Centroid (Raw 784 px)", "paradigm": "traditional_ml", "verification": "local_verified", "description": "Euclidean distance to 10 clothing-class mean templates (float32).", "primary_metric": hard_base["fmnist"]["nearest_centroid_test"], "primary_ci95": None, "val_metric": None, "secondary_metrics": {}, "size_bytes": 31360, "latency_ms": None, "framework": "numpy/classic", "source_file": "benchmarks/cv_hard/synthesize_hard_cv.py"},
        {"id": "fmnist_trad_ridge", "benchmark": "fmnist", "domain": "cv", "name": "Linear Ridge Regression (Raw 784 px)", "paradigm": "traditional_ml", "verification": "local_verified", "description": "Closed-form L2 Ridge directly on 784 raw Fashion-MNIST pixels (float32).", "primary_metric": hard_base["fmnist"]["linear_ridge_raw784_test"], "primary_ci95": None, "val_metric": None, "secondary_metrics": {}, "size_bytes": 31360, "latency_ms": None, "framework": "numpy/classic", "source_file": "benchmarks/cv_hard/synthesize_hard_cv.py"},
        {"id": "cifar10_trad_nc", "benchmark": "cifar10", "domain": "cv", "name": "Nearest Centroid (Raw 3072 RGB)", "paradigm": "traditional_ml", "verification": "local_verified", "description": "Euclidean distance to 10 RGB natural-image class mean templates (float32).", "primary_metric": hard_base["cifar10"]["nearest_centroid_test"], "primary_ci95": None, "val_metric": None, "secondary_metrics": {}, "size_bytes": 122880, "latency_ms": None, "framework": "numpy/classic", "source_file": "benchmarks/cv_hard/synthesize_hard_cv.py"},
        {"id": "cifar10_trad_ridge", "benchmark": "cifar10", "domain": "cv", "name": "Linear Ridge Regression (Raw 3072 RGB)", "paradigm": "traditional_ml", "verification": "local_verified", "description": "Closed-form L2 Ridge directly on 3,072 raw RGB pixels (122.9KB float32 weights).", "primary_metric": hard_base["cifar10"]["linear_ridge_raw3072_test"], "primary_ci95": None, "val_metric": None, "secondary_metrics": {}, "size_bytes": 122880, "latency_ms": None, "framework": "numpy/classic", "source_file": "benchmarks/cv_hard/synthesize_hard_cv.py"},
    ])
    for gid, bench, fname, label, desc, snippet in [
        ("fmnist_code_track_a", "fmnist", "fmnist_track_a_gate.json", "Track A: Pool7 + FFT2D 4-bit Nibble",
         "Ultra-fast 85-dim spatial+spectral 4-bit nibble classifier (919B payload, 2.0KB file, 20ms/1k imgs).",
         "F = concat([X.reshape(n,7,4,7,4).mean((2,4)), abs(rfft2(X)[:,:6,:6])])\ny_hat = argmax(((F - _MU)/_SD) @ _W_q4, axis=1)"),
        ("fmnist_code_hybrid", "fmnist", "fmnist_final_gate.json", "Final Hybrid: No-Deskew HOG + Texture + Zero-Byte 5x5 Conv + RFF-2200",
         "Preserves vertical garment silhouettes; fuses texture std + HOG + zero-byte random 5x5 conv + multi-scale RFF (D=2200) + 4-bit packing.",
         "F = concat([pool7_mean, pool7_std, hog4, hog2, fft2d, split_relu_conv5x5(seed=1337)])\nH = cos(((F - _MU)/_SD) @ _R_seed2028 + _B); y_hat = argmax(H @ _W_q4, 1)"),
        ("cifar10_code_hybrid", "cifar10", "cifar10_final_gate.json", "Final Hybrid: Opponent-Color HOG + Zero-Byte 6x6x3 Conv + RFF-2600 + TTA",
         "Zero-PyTorch/Zero-SGD pure NumPy RGB vision program: Opponent-Color pyramid + HOG + FFT + zero-byte 6x6x3 random conv + RFF-2600 + hflip TTA in 21.9KB.",
         "Opp = [Lum, (R-G)/sqrt2, (R+G-2B)/sqrt6]\nF = concat([pyr4, pyr2, hog4, hog2, fft_opp, split_relu_conv6x6x3(seed=4096)])\ny_hat = argmax((H(X) + H(hflip(X))) @ _W_q4, axis=1)"),
    ]:
        g = _load_gate(BENCH_DIR / "cv_hard/out" / fname)
        m = g["metrics"]
        entries.append({
            "id": gid, "benchmark": bench, "domain": "cv", "name": label,
            "paradigm": "code_as_model", "verification": "porg_gate_pass" if g["passed"] else "local_verified",
            "description": desc, "primary_metric": m["test_accuracy"], "primary_ci95": m["test_ci95"],
            "val_metric": m["val_accuracy"],
            "secondary_metrics": {"min_class_recall": m["min_class_recall"], "val_test_gap": m["val_test_gap"], "file_bytes": m["file_bytes"]},
            "size_bytes": m["core_bytes"], "file_bytes": m["file_bytes"], "latency_ms": m["latency_ms_per_1k"],
            "framework": "pure-numpy", "code_snippet": snippet, "source_file": f"benchmarks/cv_hard/{g['candidate']}",
        })

    # 6. RecSys — MovieLens-100K
    r100_base = _load_json(BENCH_DIR / "recsys_ml100k/out/baselines.json")
    for key, bid, name, sz, desc in [
        ("most_popular", "ml100k_trad_pop", "MostPopular (Frequency Ranker)", 1682 * 4, "Non-personalized global interaction frequency baseline."),
        ("cosine_item_knn", "ml100k_trad_iknn", "Cosine Item-kNN (Classic CF)", 1682 * 1682 * 4, "Classic item-based collaborative filtering via full 1,682x1,682 cosine similarity matrix."),
        ("truncated_svd_k24", "ml100k_trad_svd", "Truncated SVD (rank=24)", (943 * 24 + 1682 * 24) * 4, "Low-rank spectral matrix factorization (rank 24) on binary interaction matrix."),
    ]:
        tm, vm = r100_base[key]["test"], r100_base[key]["val"]
        entries.append({
            "id": bid, "benchmark": "ml-100k", "domain": "recsys", "name": name,
            "paradigm": "traditional_ml", "verification": "local_verified", "description": desc,
            "primary_metric": tm["ndcg@10"], "primary_ci95": tm["ndcg@10_ci95"], "val_metric": vm["ndcg@10"],
            "secondary_metrics": {"recall@10": tm["recall@10"], "hit_rate@10": tm["hit_rate@10"], "tail_recall@10": tm["tail_recall@10"], "catalog_coverage@10": tm["catalog_coverage@10"]},
            "size_bytes": sz, "latency_ms": None, "framework": "numpy/classic-cf", "source_file": "benchmarks/recsys_ml100k/search_and_evolve.py",
        })
    for gid, fname, label, desc, snippet in [
        ("ml100k_code_track_a", "gate_a.json", "Track A: User-Norm Temporal EASE^R (160B core)",
         "2-line pure-NumPy closed-form Gram inverse with user-degree normalization d_u^-0.35 and recency weighting (160B executable core; 1,440B annotated file).",
         "W = X / (X.sum(1,keepdims=1)+1e-8)**0.35 * (1 + 1.5*t)\nP = linalg.inv(W.T@W + 25*eye(I)); B = -P/diag(P); fill_diagonal(B,0); return W@B"),
        ("ml100k_code_track_b", "gate_b.json", "Track B: Symbolic Asymmetric IUF + Content",
         "Zero-inversion interpretable analytic formula: IUF co-occurrence / (d_i^0.65 d_j^0.65) + exponential recency + genre/era prior (11.3x kNN tail recall).",
         "W_co = X / du**0.25; Sim = (W_co.T @ W_co) / (di.T**0.65 * di**0.65)\nQ = X * exp(4*(t-1)) * (0.8 + 0.1*max(r-2,0)); S = norm(Q@Sim) + 0.08*norm(Q_n@C_sim)"),
        ("ml100k_code_hybrid", "final_gate.json", "Final Hybrid: Temporal-EASE^R + IUF + Content",
         "Validation-calibrated row-ZScore blend of global negative-correlation EASE^R + local recency IUF co-occurrence + content prior; #1 on all 4 metrics.",
         "S = 0.20*rz(Q@B_ease) + 0.72*rz(Q@Sim_iuf) + 0.08*rz(Q_n@C_sim)"),
    ]:
        g = _load_gate(BENCH_DIR / "recsys_ml100k/out" / fname)
        m = g["metrics"]
        tm, vm = m["test"], m["val"]
        entries.append({
            "id": gid, "benchmark": "ml-100k", "domain": "recsys", "name": label,
            "paradigm": "code_as_model", "verification": "porg_gate_pass" if g["passed"] else "local_verified",
            "description": desc, "primary_metric": tm["ndcg@10"], "primary_ci95": tm["ndcg@10_ci95"], "val_metric": vm["ndcg@10"],
            "secondary_metrics": {"recall@10": tm["recall@10"], "hit_rate@10": tm["hit_rate@10"], "tail_recall@10": tm["tail_recall@10"], "catalog_coverage@10": tm["catalog_coverage@10"]},
            "size_bytes": m["core_bytes"], "file_bytes": m.get("file_bytes", m["core_bytes"]), "latency_ms": m["fit_and_score_ms"],
            "framework": "pure-numpy", "code_snippet": snippet, "source_file": f"benchmarks/recsys_ml100k/{g['candidate']}",
        })

    # 7. RecSys — MovieLens-1M
    r1m_base = _load_json(BENCH_DIR / "recsys_ml1m/out/baselines.json")
    for key, bid, name, sz, desc in [
        ("most_popular", "ml1m_trad_pop", "MostPopular (Frequency Ranker)", 3706 * 4, "Global frequency baseline across 3,706 MovieLens-1M titles."),
        ("cosine_item_knn", "ml1m_trad_iknn", "Cosine Item-kNN (Classic CF)", 3706 * 3706 * 4, "Full 3,706x3,706 item-item cosine similarity matrix (54.9MB fp32; fails 15% coverage guardrail)."),
        ("truncated_svd_k32", "ml1m_trad_svd", "Truncated SVD (rank=32)", (6040 * 32 + 3706 * 32) * 4, "Sparse truncated SVD (k=32) on 6,040 x 3,706 interaction matrix."),
    ]:
        tm, vm = r1m_base[key]["test"], r1m_base[key]["val"]
        entries.append({
            "id": bid, "benchmark": "ml-1m", "domain": "recsys", "name": name,
            "paradigm": "traditional_ml", "verification": "local_verified", "description": desc,
            "primary_metric": tm["ndcg@10"], "primary_ci95": tm["ndcg@10_ci95"], "val_metric": vm["ndcg@10"],
            "secondary_metrics": {"recall@10": tm["recall@10"], "hit_rate@10": tm["hit_rate@10"], "tail_recall@10": tm["tail_recall@10"], "catalog_coverage@10": tm["catalog_coverage@10"]},
            "size_bytes": sz, "latency_ms": None, "framework": "scipy/classic-cf", "source_file": "benchmarks/recsys_ml1m/synthesize_ml1m.py",
        })
    for gid, fname, label, desc, snippet in [
        ("ml1m_code_track_a", "gate_a.json", "Track A (R2): Non-Starving Sparse EASE^R (142B core)",
         "Sparse CSR closed-form EASE^R with bounded recency [1.0, 1.4] preventing long-term history starvation (142B executable core; 1,299B annotated file).",
         "def ease(W): P = linalg.inv((W.T@W).toarray() + 1100*eye(I))\nB = (-P/diag(P)).astype(float32); fill_diagonal(B,0); return B"),
        ("ml1m_code_track_b", "gate_b.json", "Track B (R2): Non-Starving Mild-IUF + Content",
         "Bounded recency [1.0, 1.5] mild-IUF balanced co-occurrence + content prior; #1 on head Test NDCG@10 (0.13388, beating Cosine kNN).",
         "W_co = csr(du^-0.20); Sim = (W_co.T@W_co)/(di^0.5 * dj^0.5)\nQ = csr((1+0.5*rec)*(0.8+0.1*max(r-2,0))); S = norm(Q@Sim) + 0.03*(Qn@C_sim)"),
        ("ml1m_code_hybrid", "final_gate.json", "Final Hybrid (R2): Non-Starving EASE^R + IUF + Content",
         "Multi-horizon Pareto winner: #1 Test Recall@10 (0.06111), 5.3x kNN TailRecall@10, 26.6% Coverage (985 items), +10.1% over Round-1 aggressive decay.",
         "S(s,e) = 0.55*rz(Q[s:e]@B_ease) + 0.42*rz(Q[s:e]@Sim_iuf) + 0.03*rz(Qn[s:e]@C_sim)"),
    ]:
        g = _load_gate(BENCH_DIR / "recsys_ml1m/out" / fname)
        m = g["metrics"]
        tm, vm = m["test"], m["val"]
        entries.append({
            "id": gid, "benchmark": "ml-1m", "domain": "recsys", "name": label,
            "paradigm": "code_as_model", "verification": "porg_gate_pass" if g["passed"] else "local_verified",
            "description": desc, "primary_metric": tm["ndcg@10"], "primary_ci95": tm["ndcg@10_ci95"], "val_metric": vm["ndcg@10"],
            "secondary_metrics": {"recall@10": tm["recall@10"], "hit_rate@10": tm["hit_rate@10"], "tail_recall@10": tm["tail_recall@10"], "catalog_coverage@10": tm["catalog_coverage@10"]},
            "size_bytes": m["core_bytes"], "file_bytes": m.get("file_bytes", m["core_bytes"]), "latency_ms": m["fit_ms"],
            "framework": "numpy+scipy.sparse", "code_snippet": snippet, "source_file": f"benchmarks/recsys_ml1m/{g['candidate']}",
        })

    # 8. Verified Same-Test-Set Online Existing Solutions (12 references with clickable URLs)
    online_path = LB_DIR / "online_references.json"
    if online_path.is_file():
        entries.extend(_load_json(online_path))

    # 9. Optional community submissions
    custom_path = LB_DIR / "custom_submissions.json"
    if custom_path.is_file():
        extra = _load_json(custom_path)
        if isinstance(extra, list):
            entries.extend(extra)

    # 10. Attach cryptographic SHA-256 verification receipts from docs/verification_report.json (if present)
    vreport_path = DOCS_DIR / "verification_report.json"
    vsummary: dict[str, Any] | None = None
    if vreport_path.is_file():
        vr = _load_json(vreport_path)
        vsummary = {k: vr[k] for k in ("verified_at", "total_standalone_models", "passed", "failed", "max_abs_delta", "elapsed_seconds") if k in vr}
        vmap = {m["id"]: m for m in vr.get("models", [])}
        for e in entries:
            if e["id"] in vmap:
                vm = vmap[e["id"]]
                e["verified_sha256"] = vm["sha256_16"]
                e["verified_delta"] = vm["abs_delta"]
                e["file_bytes"] = vm["file_bytes_disk"]
                e["byte_mode"] = vm["byte_mode"]

    _compute_pareto_flags(entries)

    benchmarks = [
        {"id": "mnist", "name": "MNIST (28×28)", "domain": "cv", "domain_group": "cv", "domain_label": "CV · Classification", "primary_label": "Test Accuracy", "metric_format": "pct", "split_protocol": "50k Train / 10k Val / 10k Official Held-Out Test (seed=42)", "dataset_desc": "10-class handwritten digits; ground zero for sub-KB Code-as-Model breakthroughs.", "latency_unit": "ms / 1k",
         "lit_links": [{"label": "Miles Cranmer 154B (Dec 2026)", "url": "https://eu.36kr.com/en/p/4131369041077760"}, {"label": "OpenAI Weng Jiayi Pure-Code Essay", "url": "https://finance.biggo.com/news/36bb2837-985b-446d-a425-5b62fa8bc644"}, {"label": "LeNet-5 (LeCun 1998)", "url": "https://com-cog-book.github.io/com-cog-book/features/cov-net.html"}]},
        {"id": "fmnist", "name": "Fashion-MNIST", "domain": "cv", "domain_group": "cv", "domain_label": "CV · Classification", "primary_label": "Test Accuracy", "metric_format": "pct", "split_protocol": "50k Train / 10k Val / 10k Official Held-Out Test (seed=42)", "dataset_desc": "10-class garment textures & vertical silhouettes; punishes naive digit-deskew heuristics.", "latency_unit": "ms / 1k",
         "lit_links": [{"label": "Zalando Official Benchmark", "url": "https://github.com/zalandoresearch/fashion-mnist"}]},
        {"id": "cifar10", "name": "CIFAR-10 (RGB)", "domain": "cv", "domain_group": "cv", "domain_label": "CV · Classification", "primary_label": "Test Accuracy", "metric_format": "pct", "split_protocol": "45k Train / 5k Val / 10k Official Held-Out Test (seed=42)", "dataset_desc": "32×32×3 natural RGB scenes; brutal stress test for zero-SGD pure-NumPy vision programs.", "latency_unit": "ms / 1k",
         "lit_links": [{"label": "ResNet-20 (He et al. 2016)", "url": "https://arxiv.org/abs/1512.03385"}, {"label": "cifar10-airbench94 (3.29s GPU)", "url": "https://github.com/KellerJordan/cifar10-airbench"}]},
        {"id": "coco_pose", "name": "COCO-Pose (17-KP)", "domain": "cv_pose", "domain_group": "cv", "domain_label": "CV · Top-Down Crop Keypoints", "primary_label": "Test PCK@0.15", "metric_format": "pct", "split_protocol": "Image-Disjoint 70/10/20 (773 Train / 105 Val / 253 Held-Out Test Crops, 3,585 Visible Joints)", "dataset_desc": "MS COCO 2017 top-down 48×48 RGB person-crop 17-keypoint regression (136 B constant mean-pose baseline = 73.70% PCK@0.15).", "latency_unit": "ms / 100",
         "lit_links": [{"label": "COCO Keypoints Dataset (HF)", "url": "https://huggingface.co/datasets/rom1x38/COCO_keypoints"}, {"label": "HRNet (Sun et al., CVPR 2019)", "url": "https://arxiv.org/abs/1902.09212"}]},
        {"id": "pennfudan_seg", "name": "Penn-Fudan Seg", "domain": "cv_seg", "domain_group": "cv", "domain_label": "CV · Semantic Segmentation", "primary_label": "Test mIoU", "metric_format": "dec4", "split_protocol": "Image-Disjoint 119 Train / 17 Val / 34 Held-Out Test (139,264 Dense Test Pixels @ 64×64)", "dataset_desc": "Dense pixel-level pedestrian foreground/background segmentation on real UPenn/Fudan street scenes.", "latency_unit": "ms / img",
         "lit_links": [{"label": "Penn-Fudan Official Dataset", "url": "https://www.cis.upenn.edu/~jshi/ped_html/"}, {"label": "SegFormer on Penn-Fudan Ref", "url": "https://debuggercafe.com/training-segformer-for-person-segmentation/"}]},
        {"id": "ml-100k", "name": "MovieLens-100K", "domain": "recsys", "domain_group": "recsys", "domain_label": "RecSys · Chronological CF", "primary_label": "Test NDCG@10", "metric_format": "dec4", "split_protocol": "Strict Chronological 70/10/20 Per-User · Full-Catalog 1,682 Items", "dataset_desc": "100K timestamped ratings (943 users × 1,682 movies + genres/years); zero future leakage. Pure-code entries are unfitted fit_scorer algorithms.", "latency_unit": "ms (fit+score)",
         "lit_links": [{"label": "EASE^R (Steck, WWW 2019)", "url": "https://arxiv.org/abs/1905.03375"}, {"label": "Dacrema et al. RecSys Reproducibility", "url": "https://arxiv.org/abs/1911.07698"}]},
        {"id": "ml-1m", "name": "MovieLens-1M", "domain": "recsys", "domain_group": "recsys", "domain_label": "RecSys · Chronological CF", "primary_label": "Test NDCG@10", "metric_format": "dec4", "split_protocol": "Strict Chronological 70/10/20 Per-User · Full-Catalog 3,706 Items", "dataset_desc": "1,000,209 timestamped ratings (6,040 users × 3,706 movies); pure-code entries are unfitted fit_scorer algorithms (+0.0012 vs Item-kNN has overlapping 95% CIs).", "latency_unit": "ms (fit)",
         "lit_links": [{"label": "EASE^R (Steck, WWW 2019)", "url": "https://arxiv.org/abs/1905.03375"}, {"label": "GroupLens MovieLens-1M", "url": "https://grouplens.org/datasets/movielens/1m/"}]},
        {"id": "amazon_seq", "name": "Amazon Music Seq", "domain": "recsys_seq", "domain_group": "recsys", "domain_label": "RecSys · Sequential Next-Item", "primary_label": "Test NDCG@10", "metric_format": "dec4", "split_protocol": "Strict Chronological Leave-One-Out Next-Item · Full-Catalog 797 Items (98.85% Sparsity)", "dataset_desc": "Amazon Digital Music 5-Core sequential purchase histories testing multi-lag transition graphs vs. Markov/CF (unfitted fit_scorer algorithms).", "latency_unit": "ms (fit)",
         "lit_links": [{"label": "UCSD Amazon Reviews v2", "url": "https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/"}, {"label": "SASRec (Kang & McAuley, ICDM 2018)", "url": "https://arxiv.org/abs/1808.09781"}]},
        {"id": "lastfm_social", "name": "Last.fm-2K Social", "domain": "recsys_graph", "domain_group": "recsys", "domain_label": "RecSys · Social + Tag Graph", "primary_label": "Test NDCG@10", "metric_format": "dec4", "split_protocol": "Per-User 70/10/20 + Zero-Leakage Tag Filter · Full-Catalog 4,614 Artists", "dataset_desc": "HetRec 2011 Last.fm tri-modal implicit play counts + 24,870 social edges + 1,623 artist tags. Pure-code fits a 4614×4614 inverse in RAM (~170 MB, 5.2s vs 0.34s Item-kNN).", "latency_unit": "ms (fit)",
         "lit_links": [{"label": "GroupLens HetRec 2011 Last.fm-2K", "url": "https://grouplens.org/datasets/hetrec-2011/"}, {"label": "RP3beta & Graph CF Study", "url": "https://arxiv.org/abs/1911.07698"}]},
        {"id": "adult", "name": "UCI Adult Census", "domain": "tabular_cls", "domain_group": "tabular", "domain_label": "Tabular Classification", "primary_label": "Test ROC-AUC", "metric_format": "dec4", "split_protocol": "Official adult.data (27.6k Train / 5k Val) + adult.test (16,281 Held-Out Test)", "dataset_desc": "48,842 mixed numeric & categorical census records (>50K income); classic GBDT stronghold.", "latency_unit": "ms / 1k",
         "lit_links": [{"label": "UCI Adult Census Dataset", "url": "https://archive.ics.uci.edu/dataset/2/adult"}, {"label": "TabPFN-2.5 (2025)", "url": "https://arxiv.org/abs/2407.04491"}]},
        {"id": "cal_housing", "name": "California Housing", "domain": "tabular_reg", "domain_group": "tabular", "domain_label": "Tabular Regression", "primary_label": "Test R²", "metric_format": "dec4", "split_protocol": "70% Train / 10% Val / 20% Held-Out Test (20,640 districts, seed=42)", "dataset_desc": "Spatial lat/lon + socioeconomic median house value regression ($100K units).", "latency_unit": "ms / 1k",
         "lit_links": [{"label": "Pace & Barry (1997) Dataset", "url": "https://github.com/ageron/handson-ml2"}]},
        {"id": "ag_news", "name": "AG News (127K NLP)", "domain": "nlp", "domain_group": "nlp", "domain_label": "NLP Text Classification", "primary_label": "Test Accuracy", "metric_format": "pct", "split_protocol": "Official 110k Train / 10k Val / 7,600 Held-Out Test (4 news topics)", "dataset_desc": "127,600 news articles testing zero-vocabulary feature hashing vs. 60k-vocab TF-IDF pipelines.", "latency_unit": "ms / 1k",
         "lit_links": [{"label": "fastText (Joulin et al., EACL 2017)", "url": "https://arxiv.org/abs/1607.01759"}, {"label": "StarSpace (Wu et al., AAAI 2018)", "url": "https://arxiv.org/pdf/1709.03856"}]},
        {"id": "uci_har", "name": "UCI HAR Sensors", "domain": "timeseries", "domain_group": "timeseries", "domain_label": "Time-Series / Sensors", "primary_label": "Test Accuracy", "metric_format": "pct", "split_protocol": "Official Subject-Disjoint Split (17 Train / 4 Val / 9 Unseen Test Subjects)", "dataset_desc": "10,299 smartphone accelerometer & gyroscope windows (561 features, 6 activities).", "latency_unit": "ms / 1k",
         "lit_links": [{"label": "Anguita et al. (ESANN 2013)", "url": "https://arxiv.org/html/2006.00367"}, {"label": "Separable CNN-GRU HAR (PMC 2022)", "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9712670/"}]},
        {"id": "cache_eviction", "name": "Cache Eviction (5 Regimes)", "domain": "systems_cache", "domain_group": "systems", "domain_label": "Systems · Cache Policy", "primary_label": "Mean Hit Ratio", "metric_format": "pct", "split_protocol": "Held-Out Test Seed=2026 (100k ops across 5 Regimes: Zipf, Scan, Loop, Phase-Shift, Burst; C=256)", "dataset_desc": "Zero-weight O(1) cache eviction algorithm discovery vs. FIFO, LRU, LFU, ARC, and S3-FIFO (SOSP'23); Belady MIN offline oracle = 73.99%.", "latency_unit": "µs / op",
         "lit_links": [{"label": "S3-FIFO (Yang et al., SOSP 2023)", "url": "https://s3fifo.com/"}, {"label": "ARC (Megiddo & Modha, FAST 2003)", "url": "https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache"}]},
        {"id": "edge_imu_c99", "name": "Edge IMU C99 (Raw 9×128)", "domain": "edge_dsp_c99", "domain_group": "edge_c99", "domain_label": "Edge · Bare-Metal ANSI C99", "primary_label": "Test Accuracy", "metric_format": "pct", "split_protocol": "Official Subject-Disjoint Raw 9×128 50Hz Waveforms (17 Train / 4 Val / 9 Unseen Test Subjects, N=2,947)", "dataset_desc": "Raw 9-channel 50Hz IMU waveforms (zero pre-engineered features). Single-file zero-malloc ANSI C99 (-Werror, UBSan+ASan PASS) beats sklearn on accuracy, size (315× smaller), AND speed (10.3× faster).", "latency_unit": "µs / win",
         "lit_links": [{"label": "UCI HAR Raw Inertial Signals", "url": "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones"}]},
        {"id": "bandit_drift", "name": "Non-Stationary Bandit", "domain": "online_bandit", "domain_group": "algo_ood", "domain_label": "Online · Contextual Bandit", "primary_label": "Reward Efficiency", "metric_format": "dec4", "split_protocol": "Causal Held-Out Test Stream Seed=2026 (T=10,000 steps, K=8 arms, d=12, 3 Abrupt Shifts + Continuous Drift)", "dataset_desc": "Zero-static-weight streaming bandit discovery (1 - CumRegret / RandomRegret). D-LinUCB + Page-Hinkley cuts regret -24.8% vs. Sliding-Window LinUCB at 6.4× less RAM & 1.5× faster.", "latency_unit": "µs / step",
         "lit_links": [{"label": "LinUCB (Li et al., WWW 2010)", "url": "https://arxiv.org/abs/1003.0146"}, {"label": "Discounted Linear Bandits (Russac et al., NeurIPS 2019)", "url": "https://arxiv.org/abs/1909.09146"}]},
        {"id": "ood_physics", "name": "OOD Symbolic Physics", "domain": "ood_symbolic", "domain_group": "algo_ood", "domain_label": "SciML · OOD Extrapolation", "primary_label": "OOD Test R²", "metric_format": "dec4", "split_protocol": "Strict Regime-Boundary Split Across 4 Nonlinear Laws (Train Low Regime -> Test 2.5–5× Unseen High Regime, 1% Noise)", "dataset_desc": "Generic data-driven symbolic regression (zero hardcoded formulas; passes column-permutation + scaling + random-constant audit at 0.9992) where GBDT (-5.20), RF (-5.19), and MLP (-3.82) collapse.", "latency_unit": "ms (fit+pred)",
         "lit_links": [{"label": "SINDy (Brunton et al., PNAS 2016)", "url": "https://www.pnas.org/doi/10.1073/pnas.1517384113"}, {"label": "SRBench (La Cava et al., NeurIPS 2021)", "url": "https://arxiv.org/abs/2107.14351"}]},
    ]

    return {
        "generated_at": "2026-12-30",
        "repo_url": "https://github.com/shangliy/code-as-model-bench",
        "gh_blob_base": GH_BASE,
        "verification_summary": vsummary,
        "benchmarks": benchmarks,
        "entries": entries,
    }


def _fmt_bytes(b: int | float | None) -> str:
    if b is None:
        return "—"
    if b < 1024:
        return f"{int(b)} B"
    if b < 1024 * 1024:
        return f"{b / 1024:.2f} KB" if b < 10240 else f"{b / 1024:.1f} KB"
    return f"{b / (1024 * 1024):.2f} MB"


def _fmt_metric(val: float | None, fmt: str) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%" if fmt == "pct" else f"{val:.4f}"


def _fmt_delta(delta: float, fmt: str) -> str:
    return f"{delta * 100:+.2f} pp" if fmt == "pct" else f"{delta:+.4f}"


ALGO_ONLY_GROUPS = frozenset({"recsys", "systems", "algo_ood"})


def _fmt_ratio(ratio: float, *, is_algo_only: bool = False) -> str:
    if is_algo_only:
        return "algo-as-code*"
    return f"{round(ratio):,}× smaller" if ratio >= 10 else f"{ratio:.1f}× smaller"


def _compute_summary_stats(payload: dict[str, Any]) -> dict[str, Any]:
    benchmarks = payload["benchmarks"]
    entries = payload["entries"]
    local = [e for e in entries if e["verification"] != "external_ref"]
    online = [e for e in entries if e["verification"] == "external_ref"]
    code_all = [e for e in local if e["paradigm"] == "code_as_model"]
    trad_all = [e for e in local if e["paradigm"] == "traditional_ml"]
    pareto_local = [e for e in local if e.get("is_pareto")]
    pareto_code = [e for e in pareto_local if e["paradigm"] == "code_as_model"]

    rows: list[dict[str, Any]] = []
    for b in benchmarks:
        bid = b["id"]
        b_code = [e for e in local if e["benchmark"] == bid and e["paradigm"] == "code_as_model"]
        b_trad = [e for e in local if e["benchmark"] == bid and e["paradigm"] == "traditional_ml"]
        b_online = [e for e in online if e["benchmark"] == bid]
        best_code = max(b_code, key=lambda x: x["primary_metric"]) if b_code else None
        best_trad = max(b_trad, key=lambda x: x["primary_metric"]) if b_trad else None
        best_online = max(b_online, key=lambda x: x["primary_metric"]) if b_online else None
        delta = (best_code["primary_metric"] - best_trad["primary_metric"]) if (best_code and best_trad) else 0.0
        ratio = (best_trad["size_bytes"] / max(best_code["size_bytes"], 1)) if (best_code and best_trad) else 1.0
        code_wins = bool(best_code and best_trad and best_code["primary_metric"] >= best_trad["primary_metric"])
        is_algo_only = b.get("domain_group") in ALGO_ONLY_GROUPS
        rows.append({
            "bench": b,
            "best_code": best_code,
            "best_trad": best_trad,
            "best_online": best_online,
            "delta": delta,
            "ratio": ratio,
            "is_algo_only": is_algo_only,
            "code_wins": code_wins,
        })

    wins = [r for r in rows if r["code_wins"]]
    losses = [r for r in rows if not r["code_wins"]]
    ser_rows = [r for r in rows if not r["is_algo_only"]]
    peak_serialized_row = max(ser_rows, key=lambda r: r["ratio"]) if ser_rows else None
    exact_file_entries = [e for e in code_all if e.get("byte_mode") == "exact_file"]
    core_slice_entries = [e for e in code_all if e.get("byte_mode") == "core_slice"]
    online_bench_names = [r["bench"]["name"] for r in rows if r["best_online"] is not None]
    n_domains = len({b["domain_group"] for b in benchmarks})

    return {
        "n_benches": len(benchmarks),
        "n_domains": n_domains,
        "n_serialized": len(ser_rows),
        "n_algo_only": len(rows) - len(ser_rows),
        "n_entries": len(entries),
        "n_local": len(local),
        "n_online": len(online),
        "n_code": len(code_all),
        "n_trad": len(trad_all),
        "n_pareto_local": len(pareto_local),
        "n_pareto_code": len(pareto_code),
        "pareto_pct": round(100 * len(pareto_code) / max(len(pareto_local), 1)),
        "rows": rows,
        "wins": wins,
        "losses": losses,
        "peak_serialized_row": peak_serialized_row,
        "exact_file_entries": exact_file_entries,
        "core_slice_entries": core_slice_entries,
        "online_bench_names": online_bench_names,
        "max_code_bytes": max((e["size_bytes"] for e in code_all), default=0),
        "min_code_bytes": min((e["size_bytes"] for e in code_all), default=0),
        "min_exact_file_bytes": min((e["size_bytes"] for e in exact_file_entries), default=0),
    }


def _build_faq_items(payload: dict[str, Any], stats: dict[str, Any]) -> list[tuple[str, str]]:
    vs = payload.get("verification_summary") or {}
    n_benches = stats["n_benches"]
    n_domains = stats["n_domains"]
    n_entries = stats["n_entries"]
    n_local = stats["n_local"]
    n_code = stats["n_code"]
    n_trad = stats["n_trad"]
    n_online = stats["n_online"]

    win_parts = [
        f"{r['bench']['name']} ({_fmt_delta(r['delta'], r['bench']['metric_format'])}, {_fmt_ratio(r['ratio'], is_algo_only=r['is_algo_only'])})"
        for r in stats["wins"]
    ]
    peak = stats["peak_serialized_row"]
    peak_str = f"{round(peak['ratio']):,}× smaller serialized artifact on {peak['bench']['name']}" if peak else "N/A"

    loss_parts = [
        (
            f"{r['bench']['name']}: {r['best_trad']['name']} "
            f"({_fmt_metric(r['best_trad']['primary_metric'], r['bench']['metric_format'])} vs "
            f"{_fmt_metric(r['best_code']['primary_metric'], r['bench']['metric_format'])}, "
            f"code is {_fmt_ratio(r['ratio'], is_algo_only=r['is_algo_only'])})"
        )
        for r in stats["losses"]
        if r["best_trad"] and r["best_code"]
    ]
    online_winners = [
        f"{r['best_online']['name']} on {r['bench']['name']} ({_fmt_metric(r['best_online']['primary_metric'], r['bench']['metric_format'])}, {_fmt_bytes(r['best_online']['size_bytes'])})"
        for r in stats["rows"]
        if r["best_online"] and r["best_code"] and r["best_online"]["primary_metric"] > r["best_code"]["primary_metric"]
    ]

    passed = vs.get("passed", n_code)
    total_standalone = vs.get("total_standalone_models", n_code)
    max_delta = vs.get("max_abs_delta", 0.0)
    verified_at = vs.get("verified_at", payload.get("generated_at", "2026-12-30"))

    core_desc = ", ".join(
        f"{e['id']} ({e['size_bytes']} B core / {e['file_bytes']:,} B file)"
        for e in stats["core_slice_entries"]
    )
    online_benches_str = ", ".join(stats["online_bench_names"])

    return [
        (
            "What is CodeAsModel-Bench?",
            (
                f"CodeAsModel-Bench (v3.0.0) is an open, zero-leakage Automated Algorithm Discovery & Code-as-Model "
                f"benchmark suite spanning {n_benches} benchmarks across {n_domains} domains: Computer Vision "
                f"(Classification/Crop Keypoints/Segmentation), Bare-Metal ANSI C99 Edge DSP, Systems Cache Eviction, "
                f"Online Non-Stationary Bandits, OOD Symbolic Physics, Recommender Systems (CF/Sequential/Social-Graph), "
                f"Tabular, NLP, and Time-Series. It contains {n_entries} entries: {n_local} locally verified models "
                f"({n_code} standalone pure-Python/NumPy/SciPy & ANSI C99 programs + {n_trad} Traditional ML / classic "
                f"systems baselines) plus {n_online} same-test-set online published references."
            ),
        ),
        (
            f"Where does Code-as-Model beat locally evaluated baselines across the {n_benches} benchmarks?",
            (
                f"Standalone pure-code & ANSI C99 programs rank #1 against all locally evaluated baselines on "
                f"{len(stats['wins'])} of {n_benches} benchmarks: "
                + "; ".join(win_parts)
                + f". Pure-code models account for {stats['n_pareto_code']} of {stats['n_pareto_local']} "
                f"({stats['pareto_pct']}%) locally verified non-dominated Pareto-frontier points, with peak "
                f"{peak_str}. In v3, bare-metal ANSI C99 (`edge_imu_c99`, 16.0 KB source / 13.2 KB .o) also reverses "
                f"the Python latency trap: 96.37% vs. 87.78% sklearn HGB (+8.59 pp), 315× smaller, AND 10.3× faster "
                f"(17.0 vs. 175.5 µs/win, UBSan+ASan PASS). Caveats: Python CV models remain 75–522× slower on CPU, "
                f"ml-1m +0.0012 has overlapping 95% CIs, and on Last.fm-2K Item-kNN still leads Recall@10/Coverage/speed."
            ),
        ),
        (
            "Where do Traditional ML models (GBDT, LinearSVC, Logistic Regression) and neural networks still win?",
            (
                f"Traditional ML retains the highest local test score on {len(stats['losses'])} of {n_benches} benchmarks: "
                + "; ".join(loss_parts)
                + ". On shared official held-out test splits, published deep neural networks and specialized external "
                "models also retain higher absolute accuracy: "
                + "; ".join(online_winners)
                + ". Even on these tasks, Code-as-Model entries remain non-dominated on the compact Pareto frontier."
            ),
        ),
        (
            "How are CodeAsModel-Bench results verified for purity, C99 safety, and reproducibility?",
            (
                f"Every standalone model passes two automated checks: (1) static AST purity (forbidding torch, tensorflow, "
                f"keras, jax, sklearn, xgboost, lightgbm, catboost, cv2, PIL, urllib, requests, http), ANSI C99 `-std=c99 "
                f"-Wall -Wextra -Werror` + zero-malloc/zero-IO symbol hygiene, and path hygiene in scripts/validate_repo.py; "
                f"and (2) independent end-to-end re-execution against held-out test splits (including UBSan+ASan on C99 "
                f"and random-permutation anti-hardcoding audit on OOD Physics) via scripts/verify_all_results.py. "
                f"All {passed}/{total_standalone} standalone models pass with max |Δ| = {max_delta} and SHA-256 receipts "
                f"in verification_report.json (verified {verified_at})."
            ),
        ),
        (
            "How is model byte footprint measured and compared fairly across serialized vs. algorithm-as-code tasks?",
            (
                f"All sizes use binary units (1 KB = 1,024 B, 1 MB = 1,048,576 B) excluding Python/NumPy/SciPy runtime "
                f"binaries. Standalone code sizes span {_fmt_bytes(stats['min_code_bytes'])} executable core "
                f"({_fmt_bytes(stats['min_exact_file_bytes'])} min exact file) to {_fmt_bytes(stats['max_code_bytes'])}. "
                f"We strictly separate two regimes: ({stats['n_serialized']} Serialized Inference Tasks — CV, Bare-Metal "
                f"C99 Edge IMU, Tabular, NLP, Sensors) which embed quantized weights directly (peak {peak_str}; C99 Edge "
                f"IMU also reports stripped .o text size 13.2 KB); vs. ({stats['n_algo_only']} Algorithm-as-Code Tasks — "
                f"Cache Eviction, Online Bandit, OOD Physics, and 4 RecSys tasks) which store zero pretrained weights and "
                f"instead execute or fit algorithms in RAM at runtime (never quoted as weight compression). "
                f"Specifically, {len(stats['exact_file_entries'])} of {n_code} standalone entries (including all "
                f"{len(stats['wins'])} local winners) report exact on-disk file bytes, while "
                f"{len(stats['core_slice_entries'])} Track A golf entries disclose both core and full file bytes: "
                f"{core_desc}. Online published references are plotted strictly on the {len(stats['online_bench_names'])} "
                f"benchmarks sharing identical official held-out test splits ({online_benches_str})."
            ),
        ),
    ]


def _build_json_ld(payload: dict[str, Any], stats: dict[str, Any], faq_items: list[tuple[str, str]]) -> str:
    base_url = "https://shangliy.github.io/code-as-model-bench/"
    repo_url = payload.get("repo_url", "https://github.com/shangliy/code-as-model-bench")
    mit_url = "https://opensource.org/licenses/MIT"
    creator = {"@type": "Person", "name": "shangliy", "url": "https://github.com/shangliy"}
    vs = payload.get("verification_summary") or {}
    passed = vs.get("passed", stats["n_code"])
    total_standalone = vs.get("total_standalone_models", stats["n_code"])
    max_delta = vs.get("max_abs_delta", 0.0)
    peak = stats["peak_serialized_row"]
    peak_ratio = round(peak["ratio"]) if peak else 1

    graph = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "SoftwareSourceCode",
                "@id": f"{base_url}#software",
                "name": "CodeAsModel-Bench",
                "version": "3.0.0",
                "description": (
                    f"Reproducible {stats['n_benches']}-benchmark Automated Algorithm Discovery & Code-as-Model Pareto "
                    f"suite comparing Traditional ML and classic systems baselines against zero-PyTorch Python/NumPy "
                    f"and bare-metal ANSI C99 programs across {stats['n_domains']} domains."
                ),
                "license": mit_url,
                "programmingLanguage": ["Python", "C"],
                "runtimePlatform": "NumPy / SciPy / ANSI C99",
                "codeRepository": repo_url,
                "url": base_url,
                "author": creator,
                "dateModified": payload.get("generated_at", "2026-12-30"),
            },
            {
                "@type": "Dataset",
                "@id": f"{base_url}#dataset",
                "name": "CodeAsModel-Bench v3: 17-Benchmark Traditional ML, Systems & Algorithm Discovery Dataset",
                "description": (
                    f"Verified benchmark dataset spanning {stats['n_benches']} benchmarks and {stats['n_entries']} "
                    f"entries ({stats['n_local']} locally verified: {stats['n_code']} standalone pure-Python/NumPy & "
                    f"ANSI C99 programs + {stats['n_trad']} Traditional ML / systems baselines; {stats['n_online']} "
                    f"same-test-set online published references). Pure-code ranks #1 against locally evaluated "
                    f"baselines on {len(stats['wins'])}/{stats['n_benches']} tasks, with up to {peak_ratio:,}× smaller "
                    f"serialized inference footprint (CIFAR-10) and 10.3× faster bare-metal C99 inference than sklearn "
                    f"on raw IMU waveforms; {passed}/{total_standalone} standalone models SHA-256 re-verified (max |Δ| = {max_delta})."
                ),
                "url": base_url,
                "version": "3.0.0",
                "dateModified": payload.get("generated_at", "2026-12-30"),
                "license": mit_url,
                "creator": creator,
                "isAccessibleForFree": True,
                "distribution": [
                    {
                        "@type": "DataDownload",
                        "name": "CodeAsModel-Bench Entries JSON",
                        "contentUrl": f"{base_url}entries.json",
                        "encodingFormat": "application/json",
                    },
                    {
                        "@type": "DataDownload",
                        "name": "SHA-256 Verification Report JSON",
                        "contentUrl": f"{base_url}verification_report.json",
                        "encodingFormat": "application/json",
                    },
                    {
                        "@type": "DataDownload",
                        "name": "LLMs.txt Concise Index",
                        "contentUrl": f"{base_url}llms.txt",
                        "encodingFormat": "text/markdown",
                    },
                    {
                        "@type": "DataDownload",
                        "name": "LLMs-Full.txt Full Benchmark Reference",
                        "contentUrl": f"{base_url}llms-full.txt",
                        "encodingFormat": "text/markdown",
                    },
                ],
                "keywords": [
                    "Code-as-Model",
                    "Automated Algorithm Discovery",
                    "Traditional ML",
                    "Cache Eviction",
                    "S3-FIFO",
                    "Bare-Metal C99",
                    "TinyML",
                    "Contextual Bandit",
                    "OOD Symbolic Regression",
                    "Pure NumPy",
                    "Zero-PyTorch",
                    "Pareto Frontier",
                    "SHA-256 Verified",
                ],
            },
            {
                "@type": "FAQPage",
                "@id": f"{base_url}#faq",
                "mainEntity": [
                    {
                        "@type": "Question",
                        "name": q,
                        "acceptedAnswer": {
                            "@type": "Answer",
                            "text": a,
                        },
                    }
                    for q, a in faq_items
                ],
            },
        ],
    }
    return json.dumps(graph, ensure_ascii=False, indent=2).replace("</", "<\\/")


def _build_ssr_fallback(payload: dict[str, Any], stats: dict[str, Any], faq_items: list[tuple[str, str]]) -> str:
    esc = lambda s: html_lib.escape(str(s), quote=True)
    vs = payload.get("verification_summary") or {}
    passed = vs.get("passed", stats["n_code"])
    total_standalone = vs.get("total_standalone_models", stats["n_code"])
    max_delta = vs.get("max_abs_delta", 0.0)
    peak = stats["peak_serialized_row"]
    peak_txt = f"{round(peak['ratio']):,}× on {peak['bench']['name']}" if peak else "N/A"

    tr_list: list[str] = []
    for r in stats["rows"]:
        b = r["bench"]
        bc = r["best_code"]
        bt = r["best_trad"]
        bo = r["best_online"]
        fmt = b["metric_format"]

        trad_cell = (
            f"{esc(bt['name'])} — <strong>{esc(_fmt_metric(bt['primary_metric'], fmt))}</strong> "
            f"<span class=\"muted font-mono\">({esc(_fmt_bytes(bt['size_bytes']))})</span>"
            if bt else "—"
        )
        code_sz = f"{_fmt_bytes(bc['size_bytes'])} src*" if r["is_algo_only"] else _fmt_bytes(bc["size_bytes"])
        code_cell = (
            f"{esc(bc['name'])} — <strong>{esc(_fmt_metric(bc['primary_metric'], fmt))}</strong> "
            f"<span class=\"muted font-mono\">({esc(code_sz)})</span>"
            if bc else "—"
        )
        delta_cell = esc(_fmt_delta(r["delta"], fmt))
        ratio_cell = esc(_fmt_ratio(r["ratio"], is_algo_only=r["is_algo_only"]))
        online_cell = (
            f"{esc(bo['name'])} — <strong>{esc(_fmt_metric(bo['primary_metric'], fmt))}</strong> "
            f"<span class=\"muted font-mono\">({esc(_fmt_bytes(bo['size_bytes']))})</span>"
            if bo else "—"
        )
        tr_list.append(
            "              <tr>"
            f"<td><strong>{esc(b['name'])}</strong></td>"
            f"<td class=\"muted\">{esc(b['domain_label'])}</td>"
            f"<td>{esc(b['primary_label'])}</td>"
            f"<td>{trad_cell}</td>"
            f"<td>{code_cell}</td>"
            f"<td class=\"font-mono\">{delta_cell}</td>"
            f"<td class=\"font-mono\"><strong>{ratio_cell}</strong></td>"
            f"<td>{online_cell}</td>"
            "</tr>"
        )

    faq_blocks = "\n".join(
        f"""          <details open style="border:1px solid var(--border); border-radius:10px; padding:10px 12px; background:var(--background);">
            <summary style="cursor:pointer; font-weight:600; font-size:13px;">{esc(q)}</summary>
            <p class="muted" style="margin:6px 0 0; font-size:12.5px;">{esc(a)}</p>
          </details>"""
        for q, a in faq_items
    )

    return f"""
      <section class="card" id="ssr-fallback" style="display:flex; flex-direction:column; gap:12px;">
        <div>
          <h2 style="margin:0 0 4px; font-size:16px; font-weight:700;">{stats['n_benches']}-Benchmark Verified Summary: Traditional ML &amp; Systems vs. Code-as-Model</h2>
          <p class="muted" style="margin:0; font-size:12.5px;">
            {stats['n_benches']} benchmarks across {stats['n_domains']} domains · {stats['n_entries']} total entries ({stats['n_local']} locally verified + {stats['n_online']} same-test-set online refs) ·
            Pure-code ranks #1 vs. local baselines on <strong>{len(stats['wins'])}/{stats['n_benches']}</strong> benchmarks ({stats['n_pareto_code']}/{stats['n_pareto_local']}, {stats['pareto_pct']}% of local Pareto frontier; peak serialized compression {esc(peak_txt)}) ·
            {passed}/{total_standalone} standalone pure-Python/NumPy &amp; ANSI C99 programs SHA-256 re-verified (max |Δ| = {esc(max_delta)}).
          </p>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>Benchmark</th>
                <th>Domain</th>
                <th>Primary Metric</th>
                <th>Best Local Baseline</th>
                <th>Best Code-as-Model (Pure NumPy / C99)</th>
                <th>Metric Δ</th>
                <th>Footprint Note</th>
                <th>Top Online Published Ref</th>
              </tr>
            </thead>
            <tbody>
{chr(10).join(tr_list)}
            </tbody>
          </table>
        </div>
        <p class="muted" style="margin:0; font-size:11.5px;">
          *Algorithm-as-Code entries (<code>cache_eviction</code>, <code>bandit_drift</code>, <code>ood_physics</code>, and 4 RecSys benchmarks) store zero pretrained weights and execute/fit algorithms in RAM at runtime. Serialized inference entries ({stats['n_serialized']} tasks, including bare-metal ANSI C99 <code>edge_imu_c99</code>) embed quantized weights directly.
        </p>
      </section>
      <section class="card" id="ssr-faq" style="display:flex; flex-direction:column; gap:10px;">
        <h2 style="margin:0 0 4px; font-size:16px; font-weight:700;">Frequently Asked Questions</h2>
        <div style="display:flex; flex-direction:column; gap:8px;">
{faq_blocks}
        </div>
      </section>"""


def render_html(payload: dict[str, Any]) -> str:
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    stats = _compute_summary_stats(payload)
    faq_items = _build_faq_items(payload, stats)
    ssr_fallback = _build_ssr_fallback(payload, stats, faq_items)
    vs = payload.get("verification_summary")
    verify_pill_text = (
        f"✓ {vs['passed']}/{vs['total_standalone_models']} Standalone Models Re-Verified (max Δ={vs['max_abs_delta']})"
        if vs else "✓ SHA-256 Re-Verified"
    )

    json_ld = _build_json_ld(payload, stats, faq_items)
    head_extra = f"""
  <link rel="canonical" href="https://shangliy.github.io/code-as-model-bench/" />
  <link rel="alternate" type="text/markdown" title="CodeAsModel-Bench LLMs.txt" href="llms.txt" />
  <meta name="description" content="17-Benchmark Automated Algorithm Discovery & Code-as-Model Pareto Leaderboard comparing Traditional ML & Systems vs. Pure-NumPy and Bare-Metal ANSI C99 programs." />
  <meta property="og:type" content="website" />
  <meta property="og:title" content="CodeAsModel-Bench v3 — 17-Benchmark Traditional ML, Systems & Pure-Code Leaderboard" />
  <meta property="og:description" content="17 benchmarks (131 entries, 40/40 SHA-256 verified): Cache Eviction beating S3-FIFO, 16KB ANSI C99 IMU 10.3x faster than sklearn, Online Bandits, OOD Physics (0.9993 R²), CV, RecSys, Tabular, NLP." />
  <meta property="og:url" content="https://shangliy.github.io/code-as-model-bench/" />
  <meta property="og:image" content="https://shangliy.github.io/code-as-model-bench/og-banner.png" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="CodeAsModel-Bench v3 — Automated Algorithm Discovery & Code-as-Model (17 Benchmarks)" />
  <meta name="twitter:description" content="17 benchmarks comparing sklearn, CF & S3-FIFO vs. <30KB pure-Python/NumPy & bare-metal ANSI C99 programs. 12/17 Local #1, 15,177x peak serialized compression, C99 10.3x faster than sklearn." />
  <meta name="twitter:image" content="https://shangliy.github.io/code-as-model-bench/og-banner.png" />
  <script type="application/ld+json">
{json_ld}
  </script>
  <style>""" + """
    :root {
      --background: #f6f8fc;
      --card: #ffffff;
      --card-subtle: #f1f5f9;
      --border: #e2e8f0;
      --foreground: #0f172a;
      --muted-foreground: #475569;
      --primary: #2563eb;
      --primary-foreground: #ffffff;
      --accent: #eff6ff;
      --link: #2563eb;
      --success: #059669;
      --warning: #d97706;
      --code-foreground: #0f172a;
      --chart-1: #2563eb;
      --chart-2: #ea580c;
      --chart-3: #9333ea;
      --hero-glow: radial-gradient(900px 260px at 18% 0%, rgba(37,99,235,0.10), transparent 70%), radial-gradient(700px 240px at 85% 0%, rgba(147,51,234,0.08), transparent 70%);
    }
    html.dark {
      --background: #070d19;
      --card: #0f172a;
      --card-subtle: #111c33;
      --border: #1e293b;
      --foreground: #f1f5f9;
      --muted-foreground: #94a3b8;
      --primary: #38bdf8;
      --primary-foreground: #070d19;
      --accent: #16243d;
      --link: #38bdf8;
      --success: #34d399;
      --warning: #fbbf24;
      --code-foreground: #e2e8f0;
      --chart-1: #38bdf8;
      --chart-2: #fb923c;
      --chart-3: #c084fc;
      --hero-glow: radial-gradient(900px 260px at 18% 0%, rgba(56,189,248,0.14), transparent 70%), radial-gradient(700px 240px at 85% 0%, rgba(192,132,252,0.11), transparent 70%);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--background); color: var(--foreground);
      background-image: var(--hero-glow); background-repeat: no-repeat;
      font-size: 14px; line-height: 1.5; -webkit-font-smoothing: antialiased;
    }
    code, pre, .font-mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    .wrap { max-width: 1280px; margin: 0 auto; padding: 24px 18px 56px; }
    .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .between { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 12px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
    .hero-card { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 22px 24px; }
    .grid-kpi { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
    .grid-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
    .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr)); gap: 10px; }
    .btn {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 7px 13px; border-radius: 9px; font-size: 12.5px; font-weight: 500; cursor: pointer;
      border: 1px solid var(--border); background: var(--card); color: var(--foreground);
      text-decoration: none; transition: all 0.14s ease;
    }
    .btn:hover { background: var(--accent); border-color: var(--primary); text-decoration: none; }
    .btn-primary { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); font-weight: 600; }
    .btn-primary:hover { opacity: 0.92; background: var(--primary); color: var(--primary-foreground); }
    .tab-active { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); font-weight: 600; }
    .chip-active { background: var(--accent); color: var(--foreground); border-color: var(--primary); font-weight: 600; }
    .tabs-strip { display: flex; gap: 7px; overflow-x: auto; white-space: nowrap; padding: 4px 2px 8px; scrollbar-width: thin; }
    .pill { display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px; border-radius: 999px; font-size: 12px; border: 1px solid var(--border); background: var(--background); }
    .badge-ok { color: var(--success); border: 1px solid var(--border); background: var(--background); border-radius: 6px; padding: 2px 7px; font-size: 11.5px; font-weight: 600; }
    .badge-warn { color: var(--warning); border: 1px solid var(--border); background: var(--background); border-radius: 6px; padding: 2px 7px; font-size: 11.5px; font-weight: 600; }
    .badge-ext { color: var(--chart-3); border: 1px solid var(--border); background: var(--background); border-radius: 6px; padding: 2px 7px; font-size: 11.5px; font-weight: 600; }
    .badge-muted { color: var(--muted-foreground); border: 1px solid var(--border); background: var(--background); border-radius: 6px; padding: 2px 7px; font-size: 11.5px; }
    .badge-pareto { color: var(--primary); border: 1px solid var(--primary); background: var(--accent); border-radius: 6px; padding: 1px 7px; font-size: 11.5px; font-weight: 700; }
    .muted { color: var(--muted-foreground); }
    .tbl-wrap { overflow-x: auto; width: 100%; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; text-align: left; min-width: 760px; }
    th { color: var(--muted-foreground); font-weight: 600; padding: 9px 10px; border-bottom: 1px solid var(--border); user-select: none; }
    th.sortable { cursor: pointer; }
    th.sortable:hover { color: var(--foreground); }
    td { padding: 10px; border-top: 1px solid var(--border); vertical-align: middle; }
    tbody tr:hover { background: var(--accent); }
    .bar-bg { height: 8px; border-radius: 999px; background: var(--background); border: 1px solid var(--border); overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 999px; }
    .pareto-line { stroke: var(--chart-1); stroke-dasharray: 5 4; stroke-width: 2; fill: none; opacity: 0.85; }
    .dot-interactive { cursor: pointer; }
    .dot-interactive:hover { opacity: 1; }
    .hidden { display: none !important; }
    .modal-backdrop { position: fixed; inset: 0; z-index: 50; background: rgba(2,6,23,0.62); backdrop-filter: blur(3px); display: flex; align-items: center; justify-content: center; padding: 16px; }
    .modal-box { background: var(--card); border: 1px solid var(--border); border-radius: 16px; max-width: 760px; width: 100%; max-height: 88vh; overflow-y: auto; padding: 22px; }
    #tooltip { position: fixed; z-index: 40; pointer-events: none; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 13px; box-shadow: 0 10px 28px rgba(0,0,0,0.24); font-size: 12px; max-width: 300px; }
    input[type="search"], select { padding: 7px 11px; border-radius: 9px; font-size: 12.5px; background: var(--background); color: var(--foreground); border: 1px solid var(--border); }
    pre { background: var(--background); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; overflow-x: auto; font-size: 12px; color: var(--code-foreground); margin: 0; }
    a { color: var(--link); text-decoration: none; }
    a:hover { text-decoration: underline; }
    .bench-card { transition: transform 0.14s ease, border-color 0.14s ease; }
    .bench-card:hover { transform: translateY(-1px); border-color: var(--primary); }
  </style>"""
    theme_btn = (
        '<button id="btn-theme" class="btn">🌓 Theme</button>'
        '<a class="btn btn-primary" href="https://github.com/shangliy/code-as-model-bench" target="_blank" rel="noopener">★ Star on GitHub</a>'
    )
    theme_js = """
    const root = document.documentElement;
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) root.classList.add('dark');
    document.getElementById('btn-theme').addEventListener('click', () => root.classList.toggle('dark'));
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CodeAsModel-Bench v3 — 17-Benchmark Automated Algorithm Discovery &amp; Pure-Code Leaderboard</title>{head_extra}
</head>
<body>
  <div class="wrap" style="display:flex; flex-direction:column; gap:18px;">
    <header class="hero-card" style="display:flex; flex-direction:column; gap:14px;">
      <div class="between" style="align-items:flex-start;">
        <div style="display:flex; flex-direction:column; gap:6px; min-width:0; max-width:820px;">
          <div class="row">
            <span class="badge-pareto">CodeAsModel-Bench v3.0</span>
            <span id="verify-pill" class="badge-ok">{html_lib.escape(verify_pill_text)}</span>
            <span class="muted" style="font-size:12px;">17 Benchmarks · 8 Domains · Zero-Leakage Splits</span>
          </div>
          <h1 style="margin:2px 0 0; font-size:25px; font-weight:800; letter-spacing:-0.025em; line-height:1.2;">
            Traditional ML &amp; Systems vs. Code-as-Model Arena
          </h1>
          <p class="muted" style="margin:0; font-size:13.5px;">
            Comparing self-contained <strong>pure-Python/NumPy &amp; bare-metal ANSI C99 programs (&lt;30 KB, zero PyTorch / zero SGD)</strong> against local scikit-learn, CF, and S3-FIFO baselines plus same-test-set published references across <strong>Systems Cache Eviction, Bare-Metal C99 Edge IMU, Online Bandits, OOD Physics, CV, RecSys, Tabular, NLP, and Sensors</strong>.
          </p>
        </div>
        <div class="row">
          <button id="btn-reset-compare" class="btn hidden">Clear Compare (0/2)</button>
          <button id="btn-bibtex" class="btn">Cite / BibTeX</button>
          <button id="btn-toggle-schema" class="btn">+ Submit</button>
          {theme_btn}
        </div>
      </div>
      <div class="row" style="padding-top:10px; border-top:1px solid var(--border); font-size:12px;">
        <span class="muted" style="font-weight:600;">Quick Jump (v3 Algorithm Discovery &amp; Hard Tasks):</span>
        <button data-jump="edge_imu_c99" class="btn" style="padding:4px 10px;">⚙️ Bare-Metal C99 IMU</button>
        <button data-jump="cache_eviction" class="btn" style="padding:4px 10px;">⚡ Cache Eviction (vs S3-FIFO)</button>
        <button data-jump="bandit_drift" class="btn" style="padding:4px 10px;">🎯 Drift Bandit</button>
        <button data-jump="ood_physics" class="btn" style="padding:4px 10px;">🔭 OOD Physics</button>
        <button data-jump="cifar10" class="btn" style="padding:4px 10px;">🖼️ CIFAR-10</button>
        <button data-jump="pennfudan_seg" class="btn" style="padding:4px 10px;">🧩 Penn-Fudan Seg</button>
      </div>
    </header>

    <nav id="bench-tabs" class="tabs-strip" aria-label="Benchmarks"></nav>
    <section id="kpi-strip" class="grid-kpi"></section>
    <main id="main-view" style="display:flex; flex-direction:column; gap:18px; min-width:0;">{ssr_fallback}
    </main>

    <section id="schema-panel" class="card hidden" style="display:flex; flex-direction:column; gap:10px;">
      <div class="between">
        <strong style="font-size:14px;">Submit New Entry / Independent Verification CLI</strong>
        <button id="btn-close-schema" class="btn">Close ✕</button>
      </div>
      <p class="muted" style="margin:0; font-size:12.5px;">
        1) Verify AST / ANSI C99 purity &amp; zero-leakage split, 2) add your JSON row to <code>leaderboard/custom_submissions.json</code>, 3) run the verifier &amp; rebuild:
      </p>
      <pre><code>python3 scripts/demo.py                             # Zero-download live pure-NumPy &amp; algorithm demo (&lt;250 ms)
python3 scripts/verify_all_results.py --only cache_eviction,bandit_drift,ood_physics  # Zero-download v3 gate check
python3 scripts/verify_all_results.py /path/to/data  # Re-verifies all 40 standalone Python &amp; C99 models
python3 scripts/validate_repo.py                     # AST + C99 -Werror + path hygiene + rebuilds docs/index.html</code></pre>
    </section>

    <section id="bibtex-panel" class="card hidden" style="display:flex; flex-direction:column; gap:10px;">
      <div class="between">
        <strong style="font-size:14px;">Cite CodeAsModel-Bench</strong>
        <div class="row">
          <button id="btn-copy-bib" class="btn">Copy BibTeX</button>
          <button id="btn-close-bib" class="btn">Close ✕</button>
        </div>
      </div>
      <pre id="bibtex-code">@misc{{codeasmodelbench2026,
  title  = {{CodeAsModel-Bench: Traditional Machine Learning, Systems &amp; Automated Algorithm Discovery Across 17 Benchmarks}},
  author = {{shangliy}},
  year   = {{2026}},
  url    = {{https://github.com/shangliy/code-as-model-bench}}
}}</pre>
    </section>

    <div id="detail-modal" class="modal-backdrop hidden">
      <div class="modal-box" style="display:flex; flex-direction:column; gap:14px;">
        <div class="between" style="align-items:flex-start;">
          <div style="display:flex; flex-direction:column; gap:6px; min-width:0;">
            <div id="modal-badges" class="row"></div>
            <h3 id="modal-title" style="margin:0; font-size:18px; font-weight:700;"></h3>
            <p id="modal-desc" class="muted" style="margin:0; font-size:12.5px;"></p>
          </div>
          <button id="btn-close-modal" class="btn">✕</button>
        </div>
        <div id="modal-metrics" class="grid-3"></div>
        <div id="modal-code-wrap" class="hidden" style="display:flex; flex-direction:column; gap:6px;">
          <div class="between">
            <span class="muted" style="font-size:12px; font-weight:600;">Core Pure-Code / ANSI C99 Formula</span>
            <button id="btn-copy-snippet" class="btn" style="padding:3px 9px; font-size:11.5px;">Copy Snippet</button>
          </div>
          <pre id="modal-code"></pre>
        </div>
        <div id="modal-source" class="between muted" style="font-size:12px; border-top:1px solid var(--border); padding-top:10px;"></div>
      </div>
    </div>

    <div id="tooltip" class="hidden"></div>

    <footer class="between muted" style="font-size:12px; padding-top:14px; border-top:1px solid var(--border);">
      <div>
        <strong>CodeAsModel-Bench v3.0</strong> · MIT License · Orchestrated with <a href="https://github.com/shangliy/persona-org" target="_blank" rel="noopener">persona-org</a> · Honest Serialized vs. Algorithm-as-Code Accounting
      </div>
      <div class="row">
        <a href="https://github.com/shangliy/code-as-model-bench" target="_blank" rel="noopener">GitHub Repo</a> ·
        <a href="llms.txt" target="_blank" rel="noopener">llms.txt</a> ·
        <a href="llms-full.txt" target="_blank" rel="noopener">llms-full.txt</a> ·
        <a href="entries.json" target="_blank" rel="noopener">entries.json</a> ·
        <a href="verification_report.json" target="_blank" rel="noopener">SHA-256 Verification Receipt</a>
      </div>
    </footer>
  </div>

  <script>
    {theme_js}
    const DATA = {safe_json};
    const ALGO_ONLY_GROUPS = new Set(["recsys", "systems", "algo_ood"]);
    const state = {{
      activeBench: "overview",
      domainFilter: "all",
      paradigmFilter: "all",
      includeExternal: true,
      sortBy: "metric_desc",
      search: "",
      compareIds: [],
    }};
    const PARADIGM_META = {{
      code_as_model: {{ label: "Code-as-Model", colorVar: "var(--chart-1)", short: "Code" }},
      traditional_ml: {{ label: "Traditional ML / Classic", colorVar: "var(--chart-2)", short: "Baseline" }},
      external_ref: {{ label: "Online Published Ref", colorVar: "var(--chart-3)", short: "Online Ref" }},
    }};

    if (DATA.verification_summary) {{
      const vs = DATA.verification_summary;
      document.getElementById("verify-pill").textContent = `✓ ${{vs.passed}}/${{vs.total_standalone_models}} Standalone Models Re-Verified (max Δ=${{vs.max_abs_delta}})`;
    }}

    function fmtBytes(b) {{
      if (b === null || b === undefined) return "—";
      if (b < 1024) return `${{b}} B`;
      if (b < 1024 * 1024) return `${{(b / 1024).toFixed(b < 10240 ? 2 : 1)}} KB`;
      return `${{(b / (1024 * 1024)).toFixed(2)}} MB`;
    }}
    function fmtMetric(val, format) {{
      if (val === null || val === undefined) return "—";
      return format === "pct" ? `${{(val * 100).toFixed(2)}}%` : val.toFixed(4);
    }}
    function getBench(id) {{ return DATA.benchmarks.find(b => b.id === id); }}

    function getEntriesForBench(benchId, {{ respectFilters = true }} = {{}}) {{
      let rows = DATA.entries.filter(e => e.benchmark === benchId);
      if (respectFilters) {{
        if (!state.includeExternal) rows = rows.filter(e => e.paradigm !== "external_ref");
        if (state.paradigmFilter !== "all") rows = rows.filter(e => e.paradigm === state.paradigmFilter);
        if (state.search.trim()) {{
          const q = state.search.trim().toLowerCase();
          rows = rows.filter(e => (e.name + " " + (e.description || "") + " " + (e.framework || "")).toLowerCase().includes(q));
        }}
      }}
      const s = state.sortBy;
      return rows.slice().sort((a, b) => {{
        if (s === "size_asc") return (a.size_bytes ?? 1e12) - (b.size_bytes ?? 1e12);
        if (s === "latency_asc") return (a.latency_ms ?? 1e12) - (b.latency_ms ?? 1e12);
        if (s === "pareto_first") return (b.is_pareto - a.is_pareto) || (b.primary_metric - a.primary_metric);
        return b.primary_metric - a.primary_metric;
      }});
    }}

    function renderTabs() {{
      const nav = document.getElementById("bench-tabs");
      const tabs = [{{ id: "overview", label: `★ Overview (${{DATA.benchmarks.length}})` }}, ...DATA.benchmarks.map(b => ({{ id: b.id, label: b.name }}))];
      nav.innerHTML = tabs.map(t => `<button data-bench="${{t.id}}" class="btn ${{state.activeBench === t.id ? "tab-active" : ""}}">${{t.label}}</button>`).join("");
      nav.querySelectorAll("button").forEach(btn => btn.addEventListener("click", () => {{ state.activeBench = btn.dataset.bench; state.compareIds = []; renderAll(); }}));
    }}

    function renderKPIs() {{
      const el = document.getElementById("kpi-strip");
      if (state.activeBench === "overview") {{
        const local = DATA.entries.filter(e => e.verification !== "external_ref");
        const online = DATA.entries.filter(e => e.verification === "external_ref");
        const paretoLocal = local.filter(e => e.is_pareto);
        const paretoCode = paretoLocal.filter(e => e.paradigm === "code_as_model");
        let wins = 0, maxSerRatio = 1, maxSerBench = "", nSer = 0;
        for (const b of DATA.benchmarks) {{
          const bestC = local.filter(e => e.benchmark === b.id && e.paradigm === "code_as_model").sort((x, y) => y.primary_metric - x.primary_metric)[0];
          const bestT = local.filter(e => e.benchmark === b.id && e.paradigm === "traditional_ml").sort((x, y) => y.primary_metric - x.primary_metric)[0];
          if (bestC && bestT) {{
            if (bestC.primary_metric >= bestT.primary_metric) wins++;
            if (!ALGO_ONLY_GROUPS.has(b.domain_group)) {{
              nSer++;
              const r = bestT.size_bytes / Math.max(bestC.size_bytes, 1);
              if (r > maxSerRatio) {{ maxSerRatio = r; maxSerBench = b.name; }}
            }}
          }}
        }}
        el.innerHTML = [
          {{ k: "Benchmarks & Entries", v: `${{DATA.benchmarks.length}} / ${{DATA.entries.length}}`, sub: `${{local.length}} locally verified + ${{online.length}} online published refs` }},
          {{ k: "#1 vs. Local Baselines", v: `${{wins}} / ${{DATA.benchmarks.length}}`, sub: "4/4 v3 Discovery + 8/13 v2 ML/RecSys wins" }},
          {{ k: "Pareto Frontier Share", v: `${{Math.round(100 * paretoCode.length / Math.max(paretoLocal.length, 1))}}%`, sub: `${{paretoCode.length}} / ${{paretoLocal.length}} non-dominated local points are Pure-Code` }},
          {{ k: "Peak Serialized Compression", v: `${{Math.round(maxSerRatio).toLocaleString()}}×`, sub: `${{nSer}} serialized tasks (${{maxSerBench}}; C99 IMU 10.3× faster)` }},
        ].map(c => `<div class="card"><div class="muted" style="font-size:12px;">${{c.k}}</div><div class="font-mono" style="font-size:22px; font-weight:800; margin:4px 0; color:var(--foreground);">${{c.v}}</div><div class="muted" style="font-size:12px;">${{c.sub}}</div></div>`).join("");
        return;
      }}
      const b = getBench(state.activeBench);
      const isAlgoOnly = ALGO_ONLY_GROUPS.has(b.domain_group);
      const local = DATA.entries.filter(e => e.benchmark === b.id && e.verification !== "external_ref");
      const bestC = local.filter(e => e.paradigm === "code_as_model").sort((x, y) => y.primary_metric - x.primary_metric)[0];
      const bestT = local.filter(e => e.paradigm === "traditional_ml").sort((x, y) => y.primary_metric - x.primary_metric)[0];
      const bestO = DATA.entries.filter(e => e.benchmark === b.id && e.paradigm === "external_ref").sort((x, y) => y.primary_metric - x.primary_metric)[0];
      const d = (bestC && bestT) ? bestC.primary_metric - bestT.primary_metric : 0;
      const dStr = b.metric_format === "pct" ? `${{d >= 0 ? "+" : ""}}${{(d * 100).toFixed(2)}} pp` : `${{d >= 0 ? "+" : ""}}${{d.toFixed(4)}}`;
      const ratio = (bestC && bestT && bestC.size_bytes) ? bestT.size_bytes / bestC.size_bytes : 1;
      const ratioSub = isAlgoOnly
        ? "Zero pretrained weights (algorithm-as-code in RAM)"
        : (ratio >= 1 ? `Code winner is ${{ratio >= 10 ? Math.round(ratio).toLocaleString() : ratio.toFixed(1)}}× smaller (serialized)` : `Baseline is ${{(1 / ratio).toFixed(1)}}× smaller`);
      el.innerHTML = [
        {{ k: `Best Code-as-Model (${{b.primary_label}})`, v: fmtMetric(bestC?.primary_metric, b.metric_format), sub: `${{bestC?.name}} (${{fmtBytes(bestC?.size_bytes)}}${{isAlgoOnly ? " src" : ""}})` }},
        {{ k: `Best Local Baseline (${{b.primary_label}})`, v: fmtMetric(bestT?.primary_metric, b.metric_format), sub: `${{bestT?.name}} (${{fmtBytes(bestT?.size_bytes)}})` }},
        {{ k: "Code vs. Local Baseline Δ", v: dStr, sub: ratioSub }},
        bestO
          ? {{ k: "Top Online Published Ref", v: fmtMetric(bestO.primary_metric, b.metric_format), sub: `${{bestO.name}} (${{fmtBytes(bestO.size_bytes)}})` }}
          : {{ k: "Smallest Pure-Code Model", v: fmtBytes(local.filter(e => e.paradigm === "code_as_model").sort((x, y) => x.size_bytes - y.size_bytes)[0]?.size_bytes), sub: "Self-contained pure Python/NumPy or ANSI C99" }},
      ].map(c => `<div class="card"><div class="muted" style="font-size:12px;">${{c.k}}</div><div class="font-mono" style="font-size:21px; font-weight:800; margin:4px 0;">${{c.v}}</div><div class="muted" style="font-size:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${{c.sub}}">${{c.sub}}</div></div>`).join("");
    }}

    function buildGlobalOverviewSVG(benches) {{
      const rowH = 29, padL = 175, padR = 148, padT = 26, padB = 26;
      const W = 840, H = padT + padB + benches.length * rowH;
      const innerW = W - padL - padR;
      const local = DATA.entries.filter(e => e.verification !== "external_ref");

      let rowsSvg = "";
      benches.forEach((b, i) => {{
        const y = padT + i * rowH + rowH * 0.5;
        const bestC = local.filter(e => e.benchmark === b.id && e.paradigm === "code_as_model").sort((x, y) => y.primary_metric - x.primary_metric)[0];
        const bestT = local.filter(e => e.benchmark === b.id && e.paradigm === "traditional_ml").sort((x, y) => y.primary_metric - x.primary_metric)[0];
        const bestO = DATA.entries.filter(e => e.benchmark === b.id && e.paradigm === "external_ref").sort((x, y) => y.primary_metric - x.primary_metric)[0];
        const scaleMax = b.metric_format === "pct" ? 1.0 : Math.max(bestC.primary_metric, bestT.primary_metric, bestO ? bestO.primary_metric : 0) * 1.15;
        const sx = v => padL + Math.min(1, Math.max(0, v / scaleMax)) * innerW;
        const xC = sx(bestC.primary_metric), xT = sx(bestT.primary_metric);
        const ratio = bestT.size_bytes / Math.max(bestC.size_bytes, 1);
        const codeWins = bestC.primary_metric >= bestT.primary_metric;
        const isAlgoOnly = ALGO_ONLY_GROUPS.has(b.domain_group);
        const ratioTxt = isAlgoOnly ? "algo-as-code*" : (ratio >= 10 ? Math.round(ratio).toLocaleString() + "× smaller" : ratio.toFixed(1) + "× smaller");
        const bg = i % 2 === 0 ? `<rect x="0" y="${{(padT + i * rowH).toFixed(1)}}" width="${{W}}" height="${{rowH}}" fill="var(--background)" opacity="0.45" />` : "";
        const oDot = bestO ? `<polygon points="${{sx(bestO.primary_metric).toFixed(1)}},${{(y-5).toFixed(1)}} ${{(sx(bestO.primary_metric)+5).toFixed(1)}},${{y.toFixed(1)}} ${{sx(bestO.primary_metric).toFixed(1)}},${{(y+5).toFixed(1)}} ${{(sx(bestO.primary_metric)-5).toFixed(1)}},${{y.toFixed(1)}}" fill="var(--chart-3)" opacity="0.9" />` : "";
        rowsSvg += `
          <g class="dot-interactive" data-open-bench="${{b.id}}">
            ${{bg}}
            <text x="${{padL - 10}}" y="${{(y + 4).toFixed(1)}}" text-anchor="end" fill="var(--foreground)" font-size="12" font-weight="600">${{b.name}}</text>
            <line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{W - padR}}" y2="${{y.toFixed(1)}}" stroke="var(--border)" stroke-width="1" stroke-dasharray="2 3" />
            <line x1="${{xT.toFixed(1)}}" y1="${{y.toFixed(1)}}" x2="${{xC.toFixed(1)}}" y2="${{y.toFixed(1)}}" stroke="${{codeWins ? "var(--chart-1)" : "var(--chart-2)"}}" stroke-width="3" opacity="0.85" />
            <rect x="${{(xT - 5).toFixed(1)}}" y="${{(y - 5).toFixed(1)}}" width="10" height="10" rx="2" fill="var(--chart-2)" />
            <circle cx="${{xC.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="5.5" fill="var(--chart-1)" />
            ${{oDot}}
            <text x="${{W - padR + 10}}" y="${{(y + 4).toFixed(1)}}" fill="${{isAlgoOnly ? "var(--chart-3)" : (codeWins ? "var(--success)" : "var(--muted-foreground)")}}" font-size="11.5" font-weight="700" font-family="ui-monospace, monospace">${{ratioTxt}}</text>
          </g>
        `;
      }});

      return `
        <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:auto; min-width:580px;" role="img" aria-label="Global 17-Benchmark Dumbbell Comparison">
          <text x="${{padL}}" y="15" fill="var(--muted-foreground)" font-size="11.5" font-weight="600">Normalized Primary Metric Scale (Right = Better →)</text>
          <text x="${{W - padR + 10}}" y="15" fill="var(--muted-foreground)" font-size="11.5" font-weight="600">Footprint Note</text>
          ${{rowsSvg}}
        </svg>
      `;
    }}

    function renderOverview(container) {{
      const cnt = g => g === "all" ? DATA.benchmarks.length : DATA.benchmarks.filter(b => b.domain_group === g).length;
      const domains = [
        {{ id: "all", label: `All Domains (${{cnt("all")}})` }},
        {{ id: "edge_c99", label: `Bare-Metal C99 (${{cnt("edge_c99")}})` }},
        {{ id: "systems", label: `Systems Cache (${{cnt("systems")}})` }},
        {{ id: "algo_ood", label: `Bandits & OOD Physics (${{cnt("algo_ood")}})` }},
        {{ id: "cv", label: `CV: Cls / Keypoints / Seg (${{cnt("cv")}})` }},
        {{ id: "recsys", label: `RecSys (${{cnt("recsys")}})` }},
        {{ id: "tabular", label: `Tabular (${{cnt("tabular")}})` }},
        {{ id: "nlp", label: `NLP (${{cnt("nlp")}})` }},
        {{ id: "timeseries", label: `Sensors (${{cnt("timeseries")}})` }},
      ];
      const shownBenches = state.domainFilter === "all" ? DATA.benchmarks : DATA.benchmarks.filter(b => b.domain_group === state.domainFilter);

      const cardsHtml = shownBenches.map(b => {{
        const local = DATA.entries.filter(e => e.benchmark === b.id && e.verification !== "external_ref");
        const onlineCnt = DATA.entries.filter(e => e.benchmark === b.id && e.verification === "external_ref").length;
        const bestC = local.filter(e => e.paradigm === "code_as_model").sort((x, y) => y.primary_metric - x.primary_metric)[0];
        const bestT = local.filter(e => e.paradigm === "traditional_ml").sort((x, y) => y.primary_metric - x.primary_metric)[0];
        const ratio = (bestT && bestC) ? bestT.size_bytes / bestC.size_bytes : 1;
        const isAlgoOnly = ALGO_ONLY_GROUPS.has(b.domain_group);
        const maxVal = b.metric_format === "pct" ? 1.0 : Math.max(bestC?.primary_metric || 0.2, bestT?.primary_metric || 0.2) * 1.15;
        const pctC = Math.min(100, Math.round(100 * (bestC?.primary_metric || 0) / maxVal));
        const pctT = Math.min(100, Math.round(100 * (bestT?.primary_metric || 0) / maxVal));
        const codeWins = (bestC?.primary_metric || 0) >= (bestT?.primary_metric || 0);
        const footerLeft = isAlgoOnly
          ? `Mode: <strong style="color:var(--chart-3);">Algo-as-Code*</strong>`
          : `Serialized: <strong style="color:var(--foreground);">${{ratio >= 10 ? Math.round(ratio).toLocaleString() + "×" : ratio.toFixed(1) + "×"}}</strong>`;
        return `
          <div class="card bench-card" style="display:flex; flex-direction:column; justify-content:space-between; gap:12px;">
            <div>
              <div class="between" style="align-items:center; margin-bottom:4px;">
                <span class="muted" style="font-size:11.5px; font-weight:600; text-transform:uppercase;">${{b.domain_label}}</span>
                <div class="row" style="gap:5px;">
                  ${{onlineCnt > 0 ? `<span class="badge-ext">+${{onlineCnt}} Online</span>` : ""}}
                  <span class="${{codeWins ? "badge-ok" : "badge-warn"}}">${{codeWins ? "Code Local #1" : "Pareto Compact"}}</span>
                </div>
              </div>
              <h3 style="margin:0 0 4px; font-size:16px; font-weight:700;">${{b.name}}</h3>
              <p class="muted" style="margin:0; font-size:12px;">${{b.dataset_desc}}</p>
            </div>
            <div style="display:flex; flex-direction:column; gap:9px;">
              <div>
                <div class="between" style="font-size:12px; margin-bottom:3px;">
                  <span style="color:var(--chart-1); font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:74%;">Code: ${{bestC?.name}}</span>
                  <strong class="font-mono">${{fmtMetric(bestC?.primary_metric, b.metric_format)}}</strong>
                </div>
                <div class="bar-bg"><div class="bar-fill" style="width:${{pctC}}%; background:var(--chart-1);"></div></div>
                <div class="muted font-mono" style="font-size:11.5px; margin-top:2px;">Footprint: ${{fmtBytes(bestC?.size_bytes)}}${{isAlgoOnly ? " (algo src)" : ""}}</div>
              </div>
              <div>
                <div class="between" style="font-size:12px; margin-bottom:3px;">
                  <span style="color:var(--chart-2); font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:74%;">Baseline: ${{bestT?.name}}</span>
                  <strong class="font-mono">${{fmtMetric(bestT?.primary_metric, b.metric_format)}}</strong>
                </div>
                <div class="bar-bg"><div class="bar-fill" style="width:${{pctT}}%; background:var(--chart-2);"></div></div>
                <div class="muted font-mono" style="font-size:11.5px; margin-top:2px;">Footprint: ${{fmtBytes(bestT?.size_bytes)}}</div>
              </div>
            </div>
            <div class="between" style="align-items:center; padding-top:8px; border-top:1px solid var(--border); font-size:12px;">
              <span class="muted font-mono">${{footerLeft}}</span>
              <button data-open-bench="${{b.id}}" class="btn" style="color:var(--link); padding:4px 10px;">Inspect Pareto →</button>
            </div>
          </div>
        `;
      }}).join("");

      const summaryRows = shownBenches.map(b => {{
        const local = DATA.entries.filter(e => e.benchmark === b.id && e.verification !== "external_ref");
        const bestC = local.filter(e => e.paradigm === "code_as_model").sort((x, y) => y.primary_metric - x.primary_metric)[0];
        const bestT = local.filter(e => e.paradigm === "traditional_ml").sort((x, y) => y.primary_metric - x.primary_metric)[0];
        const bestO = DATA.entries.filter(e => e.benchmark === b.id && e.paradigm === "external_ref").sort((x, y) => y.primary_metric - x.primary_metric)[0];
        const ratio = (bestT && bestC) ? bestT.size_bytes / bestC.size_bytes : 1;
        const isAlgoOnly = ALGO_ONLY_GROUPS.has(b.domain_group);
        const d = bestC.primary_metric - bestT.primary_metric;
        const dStr = b.metric_format === "pct" ? `${{d >= 0 ? "+" : ""}}${{(d * 100).toFixed(2)}} pp` : `${{d >= 0 ? "+" : ""}}${{d.toFixed(4)}}`;
        const ratioCell = isAlgoOnly ? "algo-as-code*" : (ratio >= 10 ? Math.round(ratio).toLocaleString() + "× smaller" : ratio.toFixed(1) + "× smaller");
        return `
          <tr style="cursor:pointer;" data-open-bench="${{b.id}}">
            <td><strong>${{b.name}}</strong></td>
            <td class="muted">${{b.domain_label}}</td>
            <td class="font-mono">${{fmtMetric(bestT.primary_metric, b.metric_format)}} <span class="muted">(${{fmtBytes(bestT.size_bytes)}})</span></td>
            <td class="font-mono" style="color:var(--chart-1); font-weight:700;">${{fmtMetric(bestC.primary_metric, b.metric_format)}} <span class="muted" style="font-weight:400;">(${{fmtBytes(bestC.size_bytes)}}${{isAlgoOnly ? " src" : ""}})</span></td>
            <td class="font-mono" style="color:${{d >= 0 ? "var(--success)" : "var(--warning)"}}; font-weight:700;">${{dStr}}</td>
            <td class="font-mono" style="font-weight:700;">${{ratioCell}}</td>
            <td class="font-mono muted">${{bestO ? fmtMetric(bestO.primary_metric, b.metric_format) + " (" + fmtBytes(bestO.size_bytes) + ")" : "—"}}</td>
          </tr>
        `;
      }}).join("");

      container.innerHTML = `
        <div class="row">
          ${{domains.map(d => `<button data-domain="${{d.id}}" class="btn ${{state.domainFilter === d.id ? "chip-active" : ""}}">${{d.label}}</button>`).join("")}}
        </div>
        <section class="card" style="display:flex; flex-direction:column; gap:10px;">
          <div class="between">
            <div>
              <strong style="font-size:14.5px;">Global Arena Snapshot: All ${{shownBenches.length}} Benchmarks at a Glance</strong>
              <div class="muted" style="font-size:12px;">Click any benchmark row to open its full Log-Byte Pareto scatter plot, standalone pure-NumPy code, and SHA-256 receipt.</div>
            </div>
            <div class="row muted" style="font-size:12px;">
              <span><span style="display:inline-block;width:9px;height:9px;border-radius:99px;background:var(--chart-1);margin-right:4px;"></span>Best Code-as-Model</span>
              <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:var(--chart-2);margin-right:4px;"></span>Best Trad ML</span>
              <span><span style="display:inline-block;width:8px;height:8px;transform:rotate(45deg);background:var(--chart-3);margin-right:4px;"></span>Online SOTA Ref</span>
            </div>
          </div>
          <div class="tbl-wrap">${{buildGlobalOverviewSVG(shownBenches)}}</div>
        </section>
        <section class="grid-cards">${{cardsHtml}}</section>
        <section class="card" style="display:flex; flex-direction:column; gap:10px;">
          <div class="between">
            <strong style="font-size:14.5px;">Cross-Benchmark Matrix: Traditional ML vs. Code-as-Model vs. Online Published Refs</strong>
            <span class="muted" style="font-size:12px;">Same zero-leakage splits for all local entries; online refs shown strictly for same official test sets</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead><tr><th>Benchmark</th><th>Domain</th><th>Best Traditional ML</th><th>Best Code-as-Model</th><th>Code vs. Trad Δ</th><th>Footprint Ratio</th><th>Online Ref (Same Test)</th></tr></thead>
              <tbody>${{summaryRows}}</tbody>
            </table>
          </div>
        </section>
      `;
      container.querySelectorAll("[data-domain]").forEach(btn => btn.addEventListener("click", () => {{ state.domainFilter = btn.dataset.domain; renderAll(); }}));
      container.querySelectorAll("[data-open-bench]").forEach(el => el.addEventListener("click", () => {{ state.activeBench = el.dataset.openBench; state.compareIds = []; renderAll(); }}));
    }}

    function buildParetoSVG(bench, rows) {{
      const plotRows = rows.filter(r => r.size_bytes && r.size_bytes > 0);
      const W = 820, H = 345, padL = 66, padR = 32, padT = 24, padB = 48;
      const innerW = W - padL - padR, innerH = H - padT - padB;
      const logSizes = plotRows.map(r => Math.log10(r.size_bytes));
      const metrics = plotRows.map(r => r.primary_metric);
      const minX = Math.floor(Math.min(...logSizes, 2));
      const maxX = Math.ceil(Math.max(...logSizes, 6));
      const minYRaw = Math.min(...metrics), maxYRaw = Math.max(...metrics);
      const padY = Math.max((maxYRaw - minYRaw) * 0.16, bench.metric_format === "pct" ? 0.03 : 0.015);
      const minY = Math.max(0, minYRaw - padY);
      const maxY = bench.metric_format === "pct" ? Math.min(1.02, maxYRaw + padY) : maxYRaw + padY;
      const sx = lv => padL + ((lv - minX) / Math.max(maxX - minX, 1)) * innerW;
      const sy = v => padT + innerH - ((v - minY) / Math.max(maxY - minY, 1e-6)) * innerH;
      const xLabels = p => {{ const b = Math.pow(10, p); return b < 1000 ? `${{b}}B` : (b < 1e6 ? `${{b/1000}}KB` : `${{b/1e6}}MB`); }};

      // Highlighted Ultra-Compact < 32KB Pure-Code Zone
      const x32k = Math.min(W - padR, Math.max(padL, sx(Math.log10(32768))));
      const compactZone = x32k > padL + 10
        ? `<rect x="${{padL}}" y="${{padT}}" width="${{(x32k - padL).toFixed(1)}}" height="${{innerH}}" fill="var(--chart-1)" opacity="0.06" />
           <line x1="${{x32k.toFixed(1)}}" y1="${{padT}}" x2="${{x32k.toFixed(1)}}" y2="${{H - padB}}" stroke="var(--chart-1)" stroke-width="1" stroke-dasharray="3 4" opacity="0.35" />
           <text x="${{(padL + 8).toFixed(1)}}" y="${{(padT + 14).toFixed(1)}}" fill="var(--chart-1)" font-size="11" font-weight="600" opacity="0.85">Ultra-Compact Zone (&lt;32 KB)</text>`
        : "";

      let gridX = "";
      for (let p = minX; p <= maxX; p++) {{
        const x = sx(p).toFixed(1);
        gridX += `<line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{H - padB}}" stroke="var(--border)" stroke-width="1" stroke-dasharray="2 3" /><text x="${{x}}" y="${{H - padB + 18}}" text-anchor="middle" fill="var(--muted-foreground)" font-size="11.5" font-family="ui-monospace, monospace">${{xLabels(p)}}</text>`;
      }}
      let gridY = "";
      for (let k = 0; k <= 4; k++) {{
        const v = minY + (k / 4) * (maxY - minY);
        const y = sy(v).toFixed(1);
        const lbl = bench.metric_format === "pct" ? `${{(v * 100).toFixed(0)}}%` : v.toFixed(3);
        gridY += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="var(--border)" stroke-width="1" stroke-dasharray="2 3" /><text x="${{padL - 8}}" y="${{(parseFloat(y) + 4).toFixed(1)}}" text-anchor="end" fill="var(--muted-foreground)" font-size="11.5" font-family="ui-monospace, monospace">${{lbl}}</text>`;
      }}
      const paretoPts = plotRows.filter(r => r.is_pareto).sort((a, b) => a.size_bytes - b.size_bytes);
      const pathD = paretoPts.length >= 2 ? paretoPts.map((r, i) => `${{i === 0 ? "M" : "L"}} ${{sx(Math.log10(r.size_bytes)).toFixed(1)}} ${{sy(r.primary_metric).toFixed(1)}}`).join(" ") : "";

      // Pick up to 4 key landmark points to label directly on the chart
      const keyIds = new Set();
      const topC = plotRows.filter(r => r.paradigm === "code_as_model").sort((a, b) => b.primary_metric - a.primary_metric)[0];
      const topT = plotRows.filter(r => r.paradigm === "traditional_ml").sort((a, b) => b.primary_metric - a.primary_metric)[0];
      const minC = plotRows.filter(r => r.paradigm === "code_as_model").sort((a, b) => a.size_bytes - b.size_bytes)[0];
      const topE = plotRows.filter(r => r.paradigm === "external_ref").sort((a, b) => b.primary_metric - a.primary_metric)[0];
      [topC, topT, minC, topE].filter(Boolean).forEach(x => keyIds.add(x.id));

      const placedLabels = [];
      const dots = plotRows.map(r => {{
        const cxN = sx(Math.log10(r.size_bytes)), cyN = sy(r.primary_metric);
        const cx = cxN.toFixed(1), cy = cyN.toFixed(1);
        const meta = PARADIGM_META[r.paradigm] || PARADIGM_META.traditional_ml;
        const isComp = state.compareIds.includes(r.id);
        const halo = r.is_pareto ? `<circle cx="${{cx}}" cy="${{cy}}" r="11.5" fill="none" stroke="${{meta.colorVar}}" stroke-width="1.6" stroke-dasharray="3 2" opacity="0.85" />` : "";
        let lbl = "";
        if (keyIds.has(r.id)) {{
          const shortName = r.name.split(":")[0].replace(/ \\(.*/, "").slice(0, 22);
          const tag = `${{shortName}} · ${{fmtBytes(r.size_bytes)}}`;
          const alignRight = cxN > W - padR - 175;
          let ly = cyN - 13;
          for (const prev of placedLabels) {{
            if (Math.abs(prev.x - cxN) < 150 && Math.abs(prev.y - ly) < 16) ly = cyN + 20;
          }}
          ly = Math.max(padT + 14, Math.min(H - padB - 6, ly));
          placedLabels.push({{ x: cxN, y: ly }});
          const lx = alignRight ? cxN - 10 : cxN + 10;
          lbl = `<text x="${{lx.toFixed(1)}}" y="${{ly.toFixed(1)}}" text-anchor="${{alignRight ? "end" : "start"}}" fill="${{meta.colorVar}}" font-size="11" font-weight="700" font-family="ui-monospace, monospace">${{tag}}</text>`;
        }}
        if (r.paradigm === "traditional_ml") return `<g class="dot-interactive" data-entry-id="${{r.id}}">${{halo}}<rect x="${{(cxN-6).toFixed(1)}}" y="${{(cyN-6).toFixed(1)}}" width="12" height="12" rx="2.5" fill="${{meta.colorVar}}" stroke="${{isComp ? "var(--foreground)" : "var(--background)"}}" stroke-width="${{isComp ? 2.5 : 1.5}}" />${{lbl}}</g>`;
        if (r.paradigm === "external_ref") return `<g class="dot-interactive" data-entry-id="${{r.id}}"><polygon points="${{cx}},${{(cyN-7.5).toFixed(1)}} ${{(cxN+7.5).toFixed(1)}},${{cy}} ${{cx}},${{(cyN+7.5).toFixed(1)}} ${{(cxN-7.5).toFixed(1)}},${{cy}}" fill="${{meta.colorVar}}" stroke="${{isComp ? "var(--foreground)" : "var(--background)"}}" stroke-width="${{isComp ? 2.5 : 1.5}}" />${{lbl}}</g>`;
        return `<g class="dot-interactive" data-entry-id="${{r.id}}">${{halo}}<circle cx="${{cx}}" cy="${{cy}}" r="6.8" fill="${{meta.colorVar}}" stroke="${{isComp ? "var(--foreground)" : "var(--background)"}}" stroke-width="${{isComp ? 2.5 : 1.5}}" />${{lbl}}</g>`;
      }}).join("");

      return `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:auto; min-width:560px;" role="img" aria-label="Pareto Frontier Scatter Plot">${{compactZone}}${{gridX}}${{gridY}}<line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{H - padB}}" stroke="var(--border)" stroke-width="1.5" /><line x1="${{padL}}" y1="${{H - padB}}" x2="${{W - padR}}" y2="${{H - padB}}" stroke="var(--border)" stroke-width="1.5" />${{pathD ? `<path d="${{pathD}}" class="pareto-line" />` : ""}}${{dots}}<text x="${{(padL + W - padR)/2}}" y="${{H - 8}}" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">Model Footprint (log10 Bytes — Smaller is Better ←)</text><text x="16" y="${{(padT + H - padB)/2}}" text-anchor="middle" fill="var(--muted-foreground)" font-size="12" transform="rotate(-90 16 ${{(padT + H - padB)/2}})">${{bench.primary_label}} (Higher ↑)</text></svg>`;
    }}

    function renderCompareBanner(bench) {{
      if (state.compareIds.length !== 2) return "";
      const [a, b] = state.compareIds.map(id => DATA.entries.find(e => e.id === id)).filter(Boolean);
      if (!a || !b) return "";
      const d = a.primary_metric - b.primary_metric;
      const dStr = bench.metric_format === "pct" ? `${{d >= 0 ? "+" : ""}}${{(d * 100).toFixed(2)}} pp` : `${{d >= 0 ? "+" : ""}}${{d.toFixed(4)}}`;
      const ratio = (a.size_bytes && b.size_bytes) ? (b.size_bytes / a.size_bytes) : null;
      const sizeTxt = ratio === null ? "—" : (ratio >= 1 ? `${{a.name.split(":")[0]}} is ${{ratio.toFixed(1)}}× smaller` : `${{b.name.split(":")[0]}} is ${{(1/ratio).toFixed(1)}}× smaller`);
      return `
        <section class="card" style="border:2px solid var(--primary); display:flex; flex-direction:column; gap:10px;">
          <div class="between"><strong style="font-size:12px; color:var(--primary); text-transform:uppercase;">Head-to-Head Compare</strong><button id="btn-clear-compare-inline" class="btn">Clear ✕</button></div>
          <div class="grid-3">
            <div class="card" style="padding:10px; background:var(--background);"><div style="font-weight:700; font-size:12.5px;">${{a.name}}</div><div class="font-mono" style="margin-top:4px;">${{bench.primary_label}}: <strong>${{fmtMetric(a.primary_metric, bench.metric_format)}}</strong></div><div class="muted font-mono" style="font-size:12px;">Footprint: ${{fmtBytes(a.size_bytes)}}</div></div>
            <div class="card" style="padding:10px; background:var(--background); text-align:center; display:flex; flex-direction:column; justify-content:center;"><div class="font-mono" style="font-size:16px; font-weight:800; color:${{d >= 0 ? "var(--success)" : "var(--warning)"}};">Δ ${{dStr}}</div><div class="muted" style="font-size:12px; margin-top:2px;">${{sizeTxt}}</div></div>
            <div class="card" style="padding:10px; background:var(--background);"><div style="font-weight:700; font-size:12.5px;">${{b.name}}</div><div class="font-mono" style="margin-top:4px;">${{bench.primary_label}}: <strong>${{fmtMetric(b.primary_metric, bench.metric_format)}}</strong></div><div class="muted font-mono" style="font-size:12px;">Footprint: ${{fmtBytes(b.size_bytes)}}</div></div>
          </div>
        </section>
      `;
    }}

    function secHeaderFor(bench) {{
      if (bench.domain === "recsys" || bench.domain === "recsys_graph") return "<th>Recall@10</th><th>TailRecall@10</th><th>Coverage@10</th>";
      if (bench.domain === "recsys_seq") return "<th>HitRate@10</th><th>MRR@10</th><th>Coverage@10</th>";
      if (bench.domain === "cv_pose") return "<th>NME ↓</th><th>PCK@0.10</th>";
      if (bench.domain === "cv_seg") return "<th>Fg IoU</th><th>Fg Dice</th><th>Pixel Acc</th>";
      if (bench.domain === "tabular_cls") return "<th>Accuracy</th><th>F1 Score</th>";
      if (bench.domain === "tabular_reg") return "<th>Test RMSE ($100k)</th>";
      if (bench.domain === "nlp") return "<th>Macro-F1</th>";
      return "<th>Min-Class Recall</th>";
    }}

    function secCellsFor(bench, r) {{
      const s = r.secondary_metrics || {{}};
      if (bench.domain === "recsys" || bench.domain === "recsys_graph") return `<td class="font-mono">${{s["recall@10"] !== undefined ? s["recall@10"].toFixed(4) : "—"}}</td><td class="font-mono">${{s["tail_recall@10"] !== undefined ? s["tail_recall@10"].toFixed(4) : "—"}}</td><td class="font-mono">${{s["catalog_coverage@10"] !== undefined ? (s["catalog_coverage@10"]*100).toFixed(1)+"%" : "—"}}</td>`;
      if (bench.domain === "recsys_seq") return `<td class="font-mono">${{s["hit_rate@10"] !== undefined ? (s["hit_rate@10"]*100).toFixed(2)+"%" : "—"}}</td><td class="font-mono">${{s["mrr@10"] !== undefined ? s["mrr@10"].toFixed(4) : "—"}}</td><td class="font-mono">${{s["catalog_coverage@10"] !== undefined ? (s["catalog_coverage@10"]*100).toFixed(1)+"%" : "—"}}</td>`;
      if (bench.domain === "cv_pose") return `<td class="font-mono">${{s.nme !== undefined ? s.nme.toFixed(4) : "—"}}</td><td class="font-mono">${{s.pck10 !== undefined ? (s.pck10*100).toFixed(2)+"%" : "—"}}</td>`;
      if (bench.domain === "cv_seg") return `<td class="font-mono">${{s.fg_iou !== undefined ? s.fg_iou.toFixed(4) : "—"}}</td><td class="font-mono">${{s.fg_dice !== undefined ? s.fg_dice.toFixed(4) : "—"}}</td><td class="font-mono">${{s.pixel_acc !== undefined ? (s.pixel_acc*100).toFixed(2)+"%" : "—"}}</td>`;
      if (bench.domain === "tabular_cls") return `<td class="font-mono">${{s.accuracy !== undefined ? (s.accuracy*100).toFixed(2)+"%" : "—"}}</td><td class="font-mono">${{s.f1 !== undefined ? s.f1.toFixed(4) : "—"}}</td>`;
      if (bench.domain === "tabular_reg") return `<td class="font-mono">${{s.rmse_100k !== undefined ? s.rmse_100k.toFixed(4) : "—"}}</td>`;
      if (bench.domain === "nlp") return `<td class="font-mono">${{s.macro_f1 !== undefined ? s.macro_f1.toFixed(4) : "—"}}</td>`;
      return `<td class="font-mono">${{s.min_class_recall !== undefined ? (s.min_class_recall*100).toFixed(1)+"%" : "—"}}</td>`;
    }}

    function renderBenchmarkDetail(container) {{
      const bench = getBench(state.activeBench);
      const rows = getEntriesForBench(bench.id, {{ respectFilters: true }});
      const hasExt = DATA.entries.some(e => e.benchmark === bench.id && e.paradigm === "external_ref");

      const tbody = rows.map((r, idx) => {{
        const meta = PARADIGM_META[r.paradigm] || PARADIGM_META.traditional_ml;
        const ciStr = r.primary_ci95 ? `<div class="muted font-mono" style="font-size:11px;">[${{fmtMetric(r.primary_ci95[0], bench.metric_format)}}, ${{fmtMetric(r.primary_ci95[1], bench.metric_format)}}]</div>` : "";
        let ver = `<span class="badge-muted">Local Verified</span>`;
        if (r.verified_sha256) ver = `<span class="badge-ok" title="Independently re-verified Δ=${{r.verified_delta}}, SHA-256=${{r.verified_sha256}}">✓ Verified</span>`;
        else if (r.verification === "porg_gate_pass") ver = `<span class="badge-ok">GATE_PASS</span>`;
        else if (r.verification === "external_ref") ver = r.ref_url ? `<a href="${{r.ref_url}}" target="_blank" rel="noopener" class="badge-ext">Online Ref ↗</a>` : `<span class="badge-ext">Online Ref</span>`;
        const chk = state.compareIds.includes(r.id) ? "checked" : "";
        const byteSub = (r.file_bytes && r.file_bytes !== r.size_bytes)
          ? `<div class="muted font-mono" style="font-size:10.5px;">core (file: ${{fmtBytes(r.file_bytes)}})</div>`
          : "";
        return `
          <tr>
            <td style="text-align:center;"><input type="checkbox" class="compare-cb" data-id="${{r.id}}" ${{chk}} /></td>
            <td class="font-mono muted">#${{idx + 1}}</td>
            <td>
              <button data-inspect-id="${{r.id}}" style="background:none; border:none; padding:0; text-align:left; cursor:pointer; color:var(--foreground);">
                <div class="row" style="gap:6px;"><strong style="font-size:13px;">${{r.name}}</strong>${{r.is_pareto ? `<span class="badge-pareto">★ Pareto</span>` : ""}}</div>
                <div class="muted" style="font-size:11.5px;">${{r.framework || ""}}${{r.protocol_note ? " · " + r.protocol_note : ""}}</div>
              </button>
            </td>
            <td><span class="pill"><span style="width:8px; height:8px; border-radius:999px; background:${{meta.colorVar}}; display:inline-block;"></span>${{meta.short}}</span></td>
            <td>${{ver}}</td>
            <td><div class="font-mono" style="font-weight:700; font-size:13px;">${{fmtMetric(r.primary_metric, bench.metric_format)}}</div>${{ciStr}}</td>
            ${{secCellsFor(bench, r)}}
            <td><div class="font-mono" style="font-weight:600;">${{fmtBytes(r.size_bytes)}}</div>${{byteSub}}</td>
            <td class="font-mono muted">${{r.latency_ms !== null && r.latency_ms !== undefined ? r.latency_ms.toFixed(1) : "—"}}</td>
          </tr>
        `;
      }}).join("");

      const litHtml = (bench.lit_links && bench.lit_links.length)
        ? `<section class="card between" style="padding:12px 16px; font-size:12px;"><span class="muted" style="font-weight:600;">Related Online Benchmarks &amp; Literature Context:</span><div class="row">${{bench.lit_links.map(l => `<a class="btn" style="padding:3px 9px; font-size:11.5px;" href="${{l.url}}" target="_blank" rel="noopener">${{l.label}} ↗</a>`).join("")}}</div></section>`
        : "";

      container.innerHTML = `
        <div class="card between" style="padding:12px 16px; font-size:12.5px;">
          <div><strong>${{bench.name}}</strong> <span class="muted">— ${{bench.split_protocol}}</span></div>
          <span class="badge-ok">Zero-Leakage Verified</span>
        </div>
        <section class="card" style="display:flex; flex-direction:column; gap:10px;">
          <div class="between">
            <div>
              <strong style="font-size:14.5px;">Pareto Frontier: ${{bench.primary_label}} vs. Model Footprint (Log10 Bytes)</strong>
              <div class="muted" style="font-size:12px;">Top-left is optimal. Dashed curve = locally verified Pareto envelope. Click any marker to inspect code, SHA-256 receipt &amp; source link.</div>
            </div>
            <div class="row muted" style="font-size:12px;">
              <span><span style="display:inline-block;width:10px;height:10px;border-radius:99px;background:var(--chart-1);margin-right:4px;"></span>Code-as-Model</span>
              <span><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--chart-2);margin-right:4px;"></span>Traditional ML</span>
              ${{hasExt ? `<span><span style="display:inline-block;width:9px;height:9px;transform:rotate(45deg);background:var(--chart-3);margin-right:4px;"></span>Online Published Ref</span>` : ""}}
            </div>
          </div>
          <div class="tbl-wrap">${{buildParetoSVG(bench, rows)}}</div>
        </section>
        ${{renderCompareBanner(bench)}}
        <section class="card" style="display:flex; flex-direction:column; gap:12px;">
          <div class="between">
            <div class="row">
              ${{["all", "code_as_model", "traditional_ml"].map(p => `<button data-paradigm="${{p}}" class="btn ${{state.paradigmFilter === p ? "chip-active" : ""}}">${{p === "all" ? "All Paradigms" : PARADIGM_META[p].label}}</button>`).join("")}}
              ${{hasExt ? `<label class="row muted" style="font-size:12px; cursor:pointer; margin-left:4px;"><input id="chk-ext" type="checkbox" ${{state.includeExternal ? "checked" : ""}} /> Include Online Refs</label>` : ""}}
            </div>
            <div class="row">
              <input id="inp-search" type="search" value="${{state.search}}" placeholder="Search model or technique..." />
              <select id="sel-sort">
                <option value="metric_desc" ${{state.sortBy === "metric_desc" ? "selected" : ""}}>Sort: ${{bench.primary_label}} ↓</option>
                <option value="size_asc" ${{state.sortBy === "size_asc" ? "selected" : ""}}>Sort: Smallest Footprint ↑</option>
                <option value="latency_asc" ${{state.sortBy === "latency_asc" ? "selected" : ""}}>Sort: Fastest Latency ↑</option>
                <option value="pareto_first" ${{state.sortBy === "pareto_first" ? "selected" : ""}}>Sort: Pareto Optimal First</option>
              </select>
            </div>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead><tr>
                <th style="text-align:center;">Cmp</th><th>#</th><th>Method / Model</th><th>Paradigm</th><th>Verification</th>
                <th class="sortable" data-sort="metric_desc">${{bench.primary_label}}</th>
                ${{secHeaderFor(bench)}}
                <th class="sortable" data-sort="size_asc">Footprint</th>
                <th class="sortable" data-sort="latency_asc">${{bench.latency_unit}}</th>
              </tr></thead>
              <tbody>${{tbody || '<tr><td colspan="10" class="muted" style="text-align:center; padding:20px;">No matching entries.</td></tr>'}}</tbody>
            </table>
          </div>
        </section>
        ${{litHtml}}
      `;

      container.querySelectorAll("[data-paradigm]").forEach(btn => btn.addEventListener("click", () => {{ state.paradigmFilter = btn.dataset.paradigm; renderAll(); }}));
      container.querySelectorAll("th[data-sort]").forEach(th => th.addEventListener("click", () => {{ state.sortBy = th.dataset.sort; renderAll(); }}));
      const chkExt = document.getElementById("chk-ext");
      if (chkExt) chkExt.addEventListener("change", () => {{ state.includeExternal = chkExt.checked; renderAll(); }});
      document.getElementById("sel-sort").addEventListener("change", ev => {{ state.sortBy = ev.target.value; renderAll(); }});
      const inp = document.getElementById("inp-search");
      inp.addEventListener("input", () => {{
        state.search = inp.value; renderBenchmarkDetail(container);
        const r = document.getElementById("inp-search");
        if (r) {{ r.focus(); r.setSelectionRange(r.value.length, r.value.length); }}
      }});
      container.querySelectorAll(".compare-cb").forEach(cb => cb.addEventListener("change", () => {{
        const id = cb.dataset.id;
        if (cb.checked) {{ if (state.compareIds.length >= 2) state.compareIds.shift(); state.compareIds.push(id); }}
        else state.compareIds = state.compareIds.filter(x => x !== id);
        renderAll();
      }}));
      const clr = document.getElementById("btn-clear-compare-inline");
      if (clr) clr.addEventListener("click", () => {{ state.compareIds = []; renderAll(); }});
      container.querySelectorAll("[data-inspect-id]").forEach(btn => btn.addEventListener("click", () => openModal(btn.dataset.inspectId)));

      const tip = document.getElementById("tooltip");
      container.querySelectorAll(".dot-interactive").forEach(g => {{
        const entry = DATA.entries.find(e => e.id === g.dataset.entryId);
        if (!entry) return;
        g.addEventListener("mouseenter", ev => {{
          tip.innerHTML = `<div style="font-weight:700;">${{entry.name}}</div><div class="font-mono" style="margin-top:3px;">${{bench.primary_label}}: <strong>${{fmtMetric(entry.primary_metric, bench.metric_format)}}</strong></div><div class="muted font-mono">Footprint: ${{fmtBytes(entry.size_bytes)}}${{entry.file_bytes && entry.file_bytes !== entry.size_bytes ? " (file: " + fmtBytes(entry.file_bytes) + ")" : ""}}</div>${{entry.is_pareto ? '<div style="color:var(--primary); font-weight:700; margin-top:3px;">★ Local Pareto Optimal</div>' : ''}}${{entry.verified_sha256 ? `<div style="color:var(--success); font-size:11px; margin-top:2px;">✓ Re-Verified SHA-256: ${{entry.verified_sha256}}</div>` : ''}}`;
          tip.classList.remove("hidden"); positionTip(ev, tip);
        }});
        g.addEventListener("mousemove", ev => positionTip(ev, tip));
        g.addEventListener("mouseleave", () => tip.classList.add("hidden"));
        g.addEventListener("click", () => {{ tip.classList.add("hidden"); openModal(entry.id); }});
      }});
    }}

    function positionTip(ev, tip) {{
      tip.style.left = `${{Math.max(8, Math.min(window.innerWidth - tip.offsetWidth - 12, ev.clientX + 14))}}px`;
      tip.style.top = `${{Math.max(8, Math.min(window.innerHeight - tip.offsetHeight - 12, ev.clientY + 14))}}px`;
    }}

    function openModal(id) {{
      const e = DATA.entries.find(x => x.id === id);
      if (!e) return;
      const bench = getBench(e.benchmark);
      const meta = PARADIGM_META[e.paradigm] || PARADIGM_META.traditional_ml;
      document.getElementById("modal-badges").innerHTML = `<span class="pill" style="color:${{meta.colorVar}}; font-weight:600;">${{meta.label}}</span><span class="pill">${{bench.name}}</span>${{e.is_pareto ? '<span class="badge-pareto">★ Pareto Optimal</span>' : ''}}${{e.verified_sha256 ? `<span class="badge-ok">✓ SHA-256: ${{e.verified_sha256}}</span>` : ''}}`;
      document.getElementById("modal-title").textContent = e.name;
      document.getElementById("modal-desc").textContent = e.description || "";
      const cards = [
        {{ k: bench.primary_label, v: fmtMetric(e.primary_metric, bench.metric_format) }},
        {{ k: "Validation", v: fmtMetric(e.val_metric, bench.metric_format) }},
        {{ k: e.byte_mode === "core_slice" ? "Core Bytes (File)" : "Exact Footprint", v: e.file_bytes && e.file_bytes !== e.size_bytes ? `${{fmtBytes(e.size_bytes)}} (${{fmtBytes(e.file_bytes)}})` : fmtBytes(e.size_bytes) }},
        {{ k: bench.latency_unit, v: e.latency_ms !== null && e.latency_ms !== undefined ? `${{e.latency_ms.toFixed(2)}} ms` : "—" }},
        {{ k: "Framework", v: e.framework || "—" }},
        {{ k: "Verification", v: e.verified_sha256 ? `Re-Verified (Δ=${{e.verified_delta}})` : e.verification }},
      ];
      for (const [sk, sv] of Object.entries(e.secondary_metrics || {{}})) {{
        if (sk === "file_bytes") continue;
        cards.push({{ k: sk, v: typeof sv === "number" ? (Math.abs(sv) <= 1 ? sv.toFixed(4) : String(sv)) : String(sv) }});
      }}
      document.getElementById("modal-metrics").innerHTML = cards.map(c => `<div class="card" style="padding:10px; background:var(--background);"><div class="muted" style="font-size:11.5px;">${{c.k}}</div><div class="font-mono" style="font-weight:700; margin-top:2px;">${{c.v}}</div></div>`).join("");
      const cw = document.getElementById("modal-code-wrap");
      if (e.code_snippet) {{ document.getElementById("modal-code").textContent = e.code_snippet; cw.classList.remove("hidden"); }}
      else cw.classList.add("hidden");

      const srcLink = e.ref_url
        ? `<a class="btn" href="${{e.ref_url}}" target="_blank" rel="noopener">Open Published Reference ↗</a>`
        : (e.source_file && !e.source_file.startsWith("external://")
          ? `<a class="btn" href="${{DATA.gh_blob_base}}/${{e.source_file}}" target="_blank" rel="noopener">View Source on GitHub ↗</a>`
          : "");
      document.getElementById("modal-source").innerHTML = `<span>Split: ${{bench.split_protocol}}</span>${{srcLink}}`;
      document.getElementById("detail-modal").classList.remove("hidden");
    }}

    function renderAll() {{
      renderTabs(); renderKPIs();
      const main = document.getElementById("main-view");
      if (state.activeBench === "overview") renderOverview(main);
      else renderBenchmarkDetail(main);
      const btn = document.getElementById("btn-reset-compare");
      if (state.compareIds.length > 0) {{ btn.classList.remove("hidden"); btn.textContent = `Clear Compare (${{state.compareIds.length}}/2)`; }}
      else btn.classList.add("hidden");
    }}

    document.querySelectorAll("[data-jump]").forEach(btn => btn.addEventListener("click", () => {{
      state.activeBench = btn.dataset.jump; state.compareIds = []; renderAll();
    }}));
    document.getElementById("btn-reset-compare").addEventListener("click", () => {{ state.compareIds = []; renderAll(); }});
    document.getElementById("btn-toggle-schema").addEventListener("click", () => {{ document.getElementById("bibtex-panel").classList.add("hidden"); document.getElementById("schema-panel").classList.toggle("hidden"); }});
    document.getElementById("btn-close-schema").addEventListener("click", () => document.getElementById("schema-panel").classList.add("hidden"));
    document.getElementById("btn-bibtex").addEventListener("click", () => {{ document.getElementById("schema-panel").classList.add("hidden"); document.getElementById("bibtex-panel").classList.toggle("hidden"); }});
    document.getElementById("btn-close-bib").addEventListener("click", () => document.getElementById("bibtex-panel").classList.add("hidden"));
    document.getElementById("btn-copy-bib").addEventListener("click", () => {{
      navigator.clipboard?.writeText(document.getElementById("bibtex-code").textContent || "");
      document.getElementById("btn-copy-bib").textContent = "Copied ✓";
      setTimeout(() => document.getElementById("btn-copy-bib").textContent = "Copy BibTeX", 1500);
    }});
    document.getElementById("btn-copy-snippet").addEventListener("click", () => {{
      navigator.clipboard?.writeText(document.getElementById("modal-code").textContent || "");
      document.getElementById("btn-copy-snippet").textContent = "Copied ✓";
      setTimeout(() => document.getElementById("btn-copy-snippet").textContent = "Copy Snippet", 1500);
    }});
    document.getElementById("btn-close-modal").addEventListener("click", () => document.getElementById("detail-modal").classList.add("hidden"));
    document.getElementById("detail-modal").addEventListener("click", ev => {{ if (ev.target.id === "detail-modal") document.getElementById("detail-modal").classList.add("hidden"); }});
    renderAll();
  </script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 13-Benchmark CodeAsModel-Bench Leaderboard v2.0")
    ap.add_argument("--html-out", type=Path, default=DOCS_DIR / "index.html")
    ap.add_argument("--json-out", type=Path, default=DOCS_DIR / "entries.json")
    args = ap.parse_args()

    payload = collect_entries()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    html = render_html(payload)
    args.html_out.parent.mkdir(parents=True, exist_ok=True)
    args.html_out.write_text(html, encoding="utf-8")
    print(f"[build_leaderboard] Wrote {args.json_out} ({len(payload['entries'])} entries across {len(payload['benchmarks'])} benchmarks)")
    print(f"[build_leaderboard] Wrote {args.html_out} ({len(html.encode('utf-8')):,} bytes)")


if __name__ == "__main__":
    main()
