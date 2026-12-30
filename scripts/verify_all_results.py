#!/usr/bin/env python3
"""Independent End-to-End Verification Audit for CodeAsModel-Bench v3.

Re-executes ALL 40 standalone pure-Python/NumPy/SciPy & ANSI C99 Code-as-Model files across all
17 benchmarks directly against real/deterministic held-out test splits, verifies exact numerical
reproducibility (delta <= 1e-4) and exact byte accounting, computes SHA-256 receipts, and emits
`docs/verification_report.json` when running the full 40-model suite.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.metrics import r2_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent

ALL_BENCHMARKS = [
    "mnist",
    "fmnist",
    "cifar10",
    "ml-100k",
    "ml-1m",
    "adult",
    "cal_housing",
    "ag_news",
    "uci_har",
    "pennfudan_seg",
    "coco_pose",
    "amazon_seq",
    "lastfm_social",
    "cache_eviction",
    "edge_imu_c99",
    "bandit_drift",
    "ood_physics",
]

REQUIRED_PATHS: dict[str, list[str]] = {
    "mnist": ["mnist.npz"],
    "fmnist": [
        "fmnist/train-images-idx3-ubyte.gz",
        "fmnist/train-labels-idx1-ubyte.gz",
        "fmnist/t10k-images-idx3-ubyte.gz",
        "fmnist/t10k-labels-idx1-ubyte.gz",
    ],
    "cifar10": ["cifar10/cifar-10-batches-py/test_batch"],
    "ml-100k": ["ml-100k/u.data", "ml-100k/u.item"],
    "ml-1m": ["ml-1m/ratings.dat", "ml-1m/movies.dat"],
    "adult": ["adult/adult.test"],
    "cal_housing": ["cal_housing/housing.csv"],
    "ag_news": ["ag_news/test.csv"],
    "uci_har": ["UCI HAR Dataset/test/X_test.txt", "UCI HAR Dataset/test/y_test.txt"],
    "pennfudan_seg": ["pennfudan/PennFudanPed/PNGImages", "pennfudan/PennFudanPed/PedMasks"],
    "coco_pose": ["coco_pose_mini.npz"],
    "amazon_seq": ["amazon_music/Digital_Music_5.json.gz"],
    "lastfm_social": [
        "lastfm2k/user_artists.dat",
        "lastfm2k/user_friends.dat",
        "lastfm2k/user_taggedartists.dat",
    ],
    # v3 benchmarks: cache_eviction, bandit_drift, ood_physics require zero external downloads!
    "cache_eviction": [],
    "edge_imu_c99": [
        "UCI HAR Dataset/train/Inertial Signals/body_acc_x_train.txt",
        "UCI HAR Dataset/test/Inertial Signals/body_acc_x_test.txt",
    ],
    "bandit_drift": [],
    "ood_physics": [],
}


def _default_data_dir() -> Path:
    env_dir = os.environ.get("CODEASMODEL_DATA_DIR")
    return Path(env_dir) if env_dir else REPO_ROOT / "data"


def _load_mod(path: Path):
    spec = importlib.util.spec_from_file_location(f"verify_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _run_gate_json(gate_py: Path, args: list[str]) -> dict[str, Any]:
    res = subprocess.run([sys.executable, str(gate_py), *args], capture_output=True, text=True, check=False)
    out = res.stdout.strip()
    if not out.startswith("{"):
        raise RuntimeError(f"Gate {gate_py.name} failed (rc={res.returncode}): {res.stderr or res.stdout}")
    return json.loads(out)


def _preflight_data_dir(data_dir: Path, selected: list[str]) -> list[str]:
    needs_disk = any(REQUIRED_PATHS[bid] for bid in selected)
    if not needs_disk:
        return []
    if not data_dir.is_dir():
        return [f"Data directory does not exist: {data_dir}"]
    missing: list[str] = []
    for bid in selected:
        for rel in REQUIRED_PATHS[bid]:
            if not (data_dir / rel).exists():
                missing.append(f"[{bid}] missing {data_dir / rel}")
    return missing


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Independently re-execute standalone pure-Python/NumPy & ANSI C99 models against held-out test splits.",
        epilog="See docs/DATASETS.md for the expected dataset directory layout. Zero-download v3 suites can be run via `--only cache_eviction,bandit_drift,ood_physics`.",
    )
    ap.add_argument(
        "data_dir",
        nargs="?",
        type=Path,
        default=None,
        help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or ./data)",
    )
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="BENCHMARK",
        help=(
            "Verify only specific benchmark(s) (repeatable or comma-separated). "
            f"Valid IDs: {', '.join(ALL_BENCHMARKS)}"
        ),
    )
    ap.add_argument(
        "--no-write",
        action="store_true",
        help="Do not overwrite docs/verification_report.json",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_dir = args.data_dir if args.data_dir is not None else _default_data_dir()

    if args.only:
        requested = [tok.strip() for item in args.only for tok in item.split(",") if tok.strip()]
        invalid = [b for b in requested if b not in REQUIRED_PATHS]
        if invalid:
            print(
                f"Error: unknown benchmark ID(s): {', '.join(invalid)}. Valid: {', '.join(ALL_BENCHMARKS)}",
                file=sys.stderr,
            )
            sys.exit(2)
        selected = [b for b in ALL_BENCHMARKS if b in requested]
    else:
        selected = list(ALL_BENCHMARKS)

    missing = _preflight_data_dir(data_dir, selected)
    if missing:
        print("Error: dataset preflight check failed:", file=sys.stderr)
        for line in missing:
            print(f"  - {line}", file=sys.stderr)
        print(
            "\nNext step: download/stage datasets per docs/DATASETS.md, pass a valid DATA_DIR, "
            "or verify zero-download suites with `--only cache_eviction,bandit_drift,ood_physics` (or run `python3 scripts/demo.py`).",
            file=sys.stderr,
        )
        sys.exit(2)

    entries_data = json.loads((REPO_ROOT / "docs/entries.json").read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in entries_data["entries"]}

    report_rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    def record(eid: str, recomputed: float, tol: float = 1e-4) -> None:
        e = by_id[eid]
        sf = REPO_ROOT / e["source_file"]
        fbytes = sf.stat().st_size
        rep = float(e["primary_metric"])
        delta = abs(float(recomputed) - rep)
        ok = delta <= tol
        row = {
            "id": eid,
            "benchmark": e["benchmark"],
            "source_file": e["source_file"],
            "sha256_16": _sha256(sf),
            "reported_metric": round(rep, 5),
            "recomputed_metric": round(float(recomputed), 5),
            "abs_delta": round(delta, 6),
            "size_bytes_reported": int(e["size_bytes"]),
            "file_bytes_disk": int(fbytes),
            "byte_mode": "exact_file" if int(e["size_bytes"]) == fbytes else "core_slice",
            "status": "PASS" if ok else "FAIL",
        }
        report_rows.append(row)
        print(
            f"  [{row['status']}] {e['benchmark']:14s} | {eid:24s} | rep={rep:.5f} rec={recomputed:.5f} "
            f"Δ={delta:.6f} | bytes={e['size_bytes']:,}/{fbytes:,} | sha={row['sha256_16']}",
            flush=True,
        )

    print(f"=== Verifying Standalone Code-as-Model Files ({len(selected)}/{len(ALL_BENCHMARKS)} Benchmarks) ===")
    print(f"    data_dir = {data_dir}", flush=True)

    # 1. MNIST (3 models via official eval_gate.py)
    if "mnist" in selected:
        for eid in ["mnist_code_track_a", "mnist_code_track_b", "mnist_code_hybrid"]:
            sf = REPO_ROOT / by_id[eid]["source_file"]
            g = _run_gate_json(
                REPO_ROOT / "benchmarks/cv_mnist/eval_gate.py",
                ["--candidate", str(sf), "--data-dir", str(data_dir)],
            )
            record(eid, g["metrics"]["test_accuracy"])

    # 2. Fashion-MNIST & CIFAR-10 (3 models via official eval_gate.py)
    cv_hard_targets: list[tuple[str, str]] = []
    if "fmnist" in selected:
        cv_hard_targets.extend([("fmnist_code_track_a", "fmnist"), ("fmnist_code_hybrid", "fmnist")])
    if "cifar10" in selected:
        cv_hard_targets.append(("cifar10_code_hybrid", "cifar10"))
    for eid, ds in cv_hard_targets:
        sf = REPO_ROOT / by_id[eid]["source_file"]
        g = _run_gate_json(
            REPO_ROOT / "benchmarks/cv_hard/eval_gate.py",
            ["--dataset", ds, "--candidate", str(sf), "--data-dir", str(data_dir)],
        )
        record(eid, g["metrics"]["test_accuracy"])

    # 3. MovieLens-100K (3 models via official eval_gate.py)
    if "ml-100k" in selected:
        for eid in ["ml100k_code_track_a", "ml100k_code_track_b", "ml100k_code_hybrid"]:
            sf = REPO_ROOT / by_id[eid]["source_file"]
            g = _run_gate_json(
                REPO_ROOT / "benchmarks/recsys_ml100k/eval_gate.py",
                ["--candidate", str(sf), "--data-dir", str(data_dir)],
            )
            record(eid, g["metrics"]["test"]["ndcg@10"])

    # 4. MovieLens-1M (3 models via official eval_gate.py)
    if "ml-1m" in selected:
        for eid in ["ml1m_code_track_a", "ml1m_code_track_b", "ml1m_code_hybrid"]:
            sf = REPO_ROOT / by_id[eid]["source_file"]
            g = _run_gate_json(
                REPO_ROOT / "benchmarks/recsys_ml1m/eval_gate.py",
                ["--candidate", str(sf), "--data-dir", str(data_dir)],
            )
            record(eid, g["metrics"]["test"]["ndcg@10"])

    # 5. UCI Adult Census (official adult.test, 16,281 rows)
    if "adult" in selected:
        num_cols = [0, 2, 4, 10, 11, 12]
        cat_cols = [1, 3, 5, 6, 7, 8, 9, 13]
        rows_n, rows_c, ys_ad = [], [], []
        for line in (data_dir / "adult/adult.test").read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("|"):
                continue
            parts = [x.strip() for x in line.split(",")]
            if len(parts) != 15:
                continue
            rows_n.append([float(parts[c]) for c in num_cols])
            rows_c.append([parts[c] for c in cat_cols])
            ys_ad.append(1 if parts[14].rstrip(".") == ">50K" else 0)
        Xn_te, Xc_te, y_te_ad = np.array(rows_n, dtype=np.float32), rows_c, np.array(ys_ad, dtype=np.int64)
        for eid in ["adult_code_track_a", "adult_code_hybrid"]:
            m = _load_mod(REPO_ROOT / by_id[eid]["source_file"])
            record(eid, float(roc_auc_score(y_te_ad, m.predict_proba(Xn_te, Xc_te))))

    # 6. California Housing (20% held-out test, seed=42)
    if "cal_housing" in selected:
        rows_x, rows_y = [], []
        ocean_map = {"<1H OCEAN": 0, "INLAND": 1, "NEAR OCEAN": 2, "NEAR BAY": 3, "ISLAND": 4}
        with (data_dir / "cal_housing/housing.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tb = float(row["total_bedrooms"]) if row["total_bedrooms"] else float(row["total_rooms"]) * 0.2
                rows_x.append([
                    float(row["longitude"]), float(row["latitude"]), float(row["housing_median_age"]),
                    float(row["total_rooms"]), tb, float(row["population"]),
                    float(row["households"]), float(row["median_income"]),
                    float(ocean_map.get(row["ocean_proximity"], 0)),
                ])
                rows_y.append(float(row["median_house_value"]) / 100000.0)
        X_cal, y_cal = np.array(rows_x, dtype=np.float32), np.array(rows_y, dtype=np.float32)
        idx_cal = np.random.default_rng(42).permutation(len(y_cal))
        te_cal = idx_cal[: int(0.20 * len(y_cal))]
        X_te_cal, y_te_cal = X_cal[te_cal], y_cal[te_cal]
        for eid in ["cal_code_track_a", "cal_code_hybrid"]:
            m = _load_mod(REPO_ROOT / by_id[eid]["source_file"])
            record(eid, float(r2_score(y_te_cal, m.predict_batch(X_te_cal))))

    # 7. AG News (official 7,600 test)
    if "ag_news" in selected:
        tx_te_ag, y_ag = [], []
        with (data_dir / "ag_news/test.csv").open("r", encoding="utf-8", errors="replace") as f:
            for row in csv.reader(f):
                if len(row) >= 3:
                    y_ag.append(int(row[0]) - 1)
                    tx_te_ag.append(row[1] + " " + row[2])
        y_te_ag = np.array(y_ag, dtype=np.int64)
        for eid in ["ag_code_track_a", "ag_code_hybrid"]:
            m = _load_mod(REPO_ROOT / by_id[eid]["source_file"])
            record(eid, float(np.mean(m.predict_batch(tx_te_ag) == y_te_ag)))

    # 8. UCI HAR (official 2,947 subject-disjoint test)
    if "uci_har" in selected:
        X_te_har = np.loadtxt(data_dir / "UCI HAR Dataset/test/X_test.txt", dtype=np.float32)
        y_te_har = np.loadtxt(data_dir / "UCI HAR Dataset/test/y_test.txt", dtype=np.int64) - 1
        for eid in ["har_code_track_a", "har_code_hybrid"]:
            m = _load_mod(REPO_ROOT / by_id[eid]["source_file"])
            record(eid, float(np.mean(m.predict_batch(X_te_har) == y_te_har)))

    # 9. Penn-Fudan Segmentation (2 models)
    if "pennfudan_seg" in selected:
        seg_mod = _load_mod(REPO_ROOT / "benchmarks/hard_cv_recsys/run_segmentation.py")
        X_pf, Y_pf = seg_mod.load_pennfudan(data_dir / "pennfudan/PennFudanPed")
        perm_pf = np.random.default_rng(42).permutation(len(X_pf))
        Xte_pf, Yte_pf = X_pf[perm_pf[136:]], Y_pf[perm_pf[136:]]
        for eid in ["pennfudan_code_track_a", "pennfudan_code_hybrid"]:
            m = _load_mod(REPO_ROOT / by_id[eid]["source_file"])
            record(eid, seg_mod.eval_seg_metrics(Yte_pf, m.predict_masks(Xte_pf))["miou"])

    # 10. COCO-Pose Mini (2 models)
    if "coco_pose" in selected:
        pose_mod = _load_mod(REPO_ROOT / "benchmarks/hard_cv_recsys/run_pose.py")
        cp = np.load(data_dir / "coco_pose_mini.npz")
        iids = cp["image_ids"].astype(np.int64)
        u_i = np.unique(iids)
        np.random.default_rng(42).shuffle(u_i)
        tr_v = set(u_i[: int(0.80 * len(u_i))].tolist())
        te_m = np.array([i not in tr_v for i in iids])
        Xte_cp = cp["images"][te_m].astype(np.float32) / 255.0
        Kte_cp, Vte_cp = cp["keypoints"][te_m].astype(np.float32), cp["vis"][te_m].astype(np.uint8)
        for eid in ["cocopose_code_track_a", "cocopose_code_hybrid"]:
            m = _load_mod(REPO_ROOT / by_id[eid]["source_file"])
            record(eid, pose_mod.eval_pose_metrics(m.predict_keypoints(Xte_cp), Kte_cp, Vte_cp)["pck15"])

    rec_mod = None
    if "amazon_seq" in selected or "lastfm_social" in selected:
        rec_mod = _load_mod(REPO_ROOT / "benchmarks/hard_cv_recsys/run_hard_recsys.py")

    # 11. Amazon Digital Music Sequential (2 models)
    if "amazon_seq" in selected:
        user_events: dict[str, dict[str, tuple[int, float]]] = defaultdict(dict)
        with gzip.open(data_dir / "amazon_music/Digital_Music_5.json.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                u, it, ts, rt = r["reviewerID"], r["asin"], int(r.get("unixReviewTime", 0)), float(r.get("overall", 5.0))
                if it not in user_events[u] or ts < user_events[u][it][0]:
                    user_events[u][it] = (ts, rt)
        seqs_raw = {u: sorted([(ts, it, rt) for it, (ts, rt) in ev.items()]) for u, ev in user_events.items()}
        for _ in range(5):
            ic = Counter(it for ev in seqs_raw.values() for _, it, _ in ev)
            keep_i = {it for it, c in ic.items() if c >= 12}
            seqs_raw = {u: [x for x in ev if x[1] in keep_i] for u, ev in seqs_raw.items()}
            seqs_raw = {u: ev for u, ev in seqs_raw.items() if len(ev) >= 6}
        u_list = sorted(seqs_raw.keys())
        i_list = sorted({it for ev in seqs_raw.values() for _, it, _ in ev})
        i2id = {it: i for i, it in enumerate(i_list)}
        U, I = len(u_list), len(i_list)
        tv_seqs, te_gt, seen_te = [], [], []
        for u in u_list:
            ev = [(i2id[it], rt) for _, it, rt in seqs_raw[u]]
            tv_seqs.append(ev[:-1]); te_gt.append([ev[-1][0]]); seen_te.append({it for it, _ in ev[:-1]})
        for eid in ["amzseq_code_track_a", "amzseq_code_hybrid"]:
            m = _load_mod(REPO_ROOT / by_id[eid]["source_file"])
            sc = m.fit_scorer(tv_seqs, U, I)
            record(eid, rec_mod.eval_full_catalog_ranking(sc, U, I, seen_te, te_gt, set())["ndcg@10"])

    # 12. Last.fm-2K Social+Tag Music (2 models)
    if "lastfm_social" in selected:
        lf_dir = data_dir / "lastfm2k"
        raw_ua = []
        with open(lf_dir / "user_artists.dat", encoding="latin-1") as f:
            next(f)
            for line in f:
                p = line.strip().split("\t")
                if len(p) == 3:
                    raw_ua.append((int(p[0]), int(p[1]), float(p[2])))
        ac = Counter(a for _, a, _ in raw_ua)
        keep_a = {a for a, c in ac.items() if c >= 3}
        ua_f = [(u, a, w) for u, a, w in raw_ua if a in keep_a]
        uc = Counter(u for u, _, _ in ua_f)
        keep_u = {u for u, c in uc.items() if c >= 10}
        ua_f = [(u, a, w) for u, a, w in ua_f if u in keep_u]
        u_l = sorted({u for u, _, _ in ua_f}); a_l = sorted({a for _, a, _ in ua_f})
        u2i = {u: i for i, u in enumerate(u_l)}; a2i = {a: i for i, a in enumerate(a_l)}
        U2, I2 = len(u_l), len(a_l)
        by_u = [[] for _ in range(U2)]
        for u, a, w in ua_f:
            by_u[u2i[u]].append((a2i[a], w))
        rng = np.random.default_rng(42)
        rows, cols, vals, te_gt2, seen_te2, tv_set = [], [], [], [], [], set()
        for u in range(U2):
            items = sorted(by_u[u], key=lambda x: x[0])
            items = [items[p] for p in rng.permutation(len(items))]
            n = len(items); n_te = max(1, int(round(0.20 * n)))
            tv, te = items[:-n_te], items[-n_te:]
            te_gt2.append([a for a, _ in te]); seen_te2.append({a for a, _ in tv})
            for a, w in tv:
                rows.append(u); cols.append(a); vals.append(float(np.log1p(w))); tv_set.add((u, a))
        X_tv_log = sparse.csr_matrix((vals, (rows, cols)), shape=(U2, I2), dtype=np.float32)
        fr_r, fr_c = [], []
        with open(lf_dir / "user_friends.dat", encoding="latin-1") as f:
            next(f)
            for line in f:
                p = line.strip().split("\t")
                if len(p) == 2 and int(p[0]) in u2i and int(p[1]) in u2i:
                    fr_r.append(u2i[int(p[0])]); fr_c.append(u2i[int(p[1])])
        A_fr = sparse.csr_matrix((np.ones(len(fr_r), dtype=np.float32), (fr_r, fr_c)), shape=(U2, U2))
        raw_t = []
        with open(lf_dir / "user_taggedartists.dat", encoding="latin-1") as f:
            next(f)
            for line in f:
                p = line.strip().split("\t")
                if len(p) >= 3 and int(p[0]) in u2i and int(p[1]) in a2i:
                    raw_t.append((u2i[int(p[0])], a2i[int(p[1])], int(p[2])))
        tc = Counter(tg for u, a, tg in raw_t if (u, a) in tv_set)
        keep_t = sorted(tg for tg, c in tc.items() if c >= 3)
        t2i = {tg: i for i, tg in enumerate(keep_t)}
        tr_r, tr_c, tr_v = [], [], []
        for u, a, tg in raw_t:
            if (u, a) in tv_set and tg in t2i:
                tr_r.append(a); tr_c.append(t2i[tg]); tr_v.append(1.0)
        Tm = sparse.csr_matrix((tr_v, (tr_r, tr_c)), shape=(I2, len(keep_t)), dtype=np.float32)
        Tm.data = np.log1p(Tm.data)
        df = np.asarray((Tm > 0).sum(axis=0)).ravel() + 1.0
        Tm = Tm @ sparse.diags(np.log((I2 + 1.0) / df).astype(np.float32))
        rn = np.sqrt(np.asarray(Tm.power(2).sum(axis=1)).ravel()) + 1e-8
        Tag_tv = (sparse.diags(1.0 / rn) @ Tm).tocsr()
        for eid in ["lastfm_code_track_a", "lastfm_code_hybrid"]:
            m = _load_mod(REPO_ROOT / by_id[eid]["source_file"])
            sc = m.fit_scorer(X_tv_log, A_fr, Tag_tv)
            record(eid, rec_mod.eval_full_catalog_ranking(sc, U2, I2, seen_te2, te_gt2, set())["ndcg@10"])

    # 13. v3 Cache Eviction (3 zero-weight stdlib policies)
    if "cache_eviction" in selected:
        for eid in ["cache_code_track_a", "cache_code_track_b", "cache_code_hybrid"]:
            sf = REPO_ROOT / by_id[eid]["source_file"]
            g = _run_gate_json(
                REPO_ROOT / "benchmarks/v3_cache_eviction/eval_gate.py",
                ["--candidate", str(sf), "--split", "test"],
            )
            mval = g.get("mean_hit_ratio", (g.get("metrics") or {}).get("mean_hit_ratio"))
            record(eid, float(mval))

    # 14. v3 Edge IMU C99 3D-Pareto (1 Python DSP ref + 2 ANSI C99 -Werror + UBSan models)
    if "edge_imu_c99" in selected:
        for eid in ["edge_code_track_a", "edge_code_track_b", "edge_code_final"]:
            sf = REPO_ROOT / by_id[eid]["source_file"]
            gargs = ["--candidate", str(sf), "--data-dir", str(data_dir)]
            if sf.suffix == ".c":
                gargs.append("--ubsan")
            g = _run_gate_json(REPO_ROOT / "benchmarks/v3_edge_c99/eval_gate.py", gargs)
            mval = g.get("test_accuracy", (g.get("metrics") or {}).get("test_accuracy"))
            record(eid, float(mval))

    # 15. v3 Non-Stationary Contextual Bandit (3 zero-static-weight online policies)
    if "bandit_drift" in selected:
        for eid in ["bandit_code_track_a", "bandit_code_track_b", "bandit_code_hybrid"]:
            sf = REPO_ROOT / by_id[eid]["source_file"]
            g = _run_gate_json(
                REPO_ROOT / "benchmarks/v3_algo_ood/eval_gate_bandit.py",
                [str(sf), "--split", "test"],
            )
            mval = g.get("reward_efficiency", (g.get("test") or g.get("metrics") or {}).get("reward_efficiency"))
            record(eid, float(mval))

    # 16. v3 OOD Symbolic Physics Extrapolation (3 generic symbolic/STLSQ solvers)
    if "ood_physics" in selected:
        for eid in ["ood_code_track_a", "ood_code_track_b", "ood_code_hybrid"]:
            sf = REPO_ROOT / by_id[eid]["source_file"]
            g = _run_gate_json(
                REPO_ROOT / "benchmarks/v3_algo_ood/eval_gate_physics.py",
                [str(sf)],
            )
            mval = g.get("mean_ood_r2_clipped", (g.get("canonical") or g.get("metrics") or {}).get("mean_ood_r2_clipped"))
            record(eid, float(mval))

    n_pass = sum(1 for r in report_rows if r["status"] == "PASS")
    max_delta = max((r["abs_delta"] for r in report_rows), default=0.0)
    elapsed = round(time.perf_counter() - t_all, 2)
    is_full_run = len(selected) == len(ALL_BENCHMARKS)
    if is_full_run and not args.no_write:
        summary = {
            "verified_at": datetime.date.today().isoformat(),
            "total_standalone_models": len(report_rows),
            "passed": n_pass,
            "failed": len(report_rows) - n_pass,
            "max_abs_delta": max_delta,
            "elapsed_seconds": elapsed,
            "models": report_rows,
        }
        out_path = REPO_ROOT / "docs/verification_report.json"
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\n[VERIFY] {n_pass}/{len(report_rows)} PASS | max_abs_delta={max_delta:.6f} | elapsed={elapsed}s -> {out_path}")
    else:
        print(f"\n[VERIFY] {n_pass}/{len(report_rows)} PASS | max_abs_delta={max_delta:.6f} | elapsed={elapsed}s (partial/no-write run)")
    if n_pass != len(report_rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
