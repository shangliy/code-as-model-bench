#!/usr/bin/env python3
"""Immutable Chronological Zero-Leakage Eval Gate for MovieLens-1M (1,000,209 ratings, 6,040 users).

Enforces:
  1. Strict chronological per-user 70% train / 10% val / 20% test split (assert max_train_ts <= min_val_ts <= min_test_ts).
  2. Full-catalog all-item Top-10 ranking (zero negative sampling) via memory-bounded user batches.
  3. Anti-popularity-collapse metrics: CatalogCoverage@10 and bottom-80% TailRecall@10.
  4. AST audit allowing only pure math/sparse primitives (numpy, scipy.sparse) and banning heavy ML/RecSys libraries.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FORBIDDEN_IMPORTS = frozenset({
    "torch", "tensorflow", "keras", "sklearn", "implicit", "lightfm", "surprise",
    "recbole", "cornac", "urllib", "requests", "http", "socket", "subprocess", "os", "pathlib",
})
_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def resolve_data_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("CODEASMODEL_DATA_DIR")
    return Path(env_dir) if env_dir else REPO_ROOT / "data"


def load_ml1m_chronological(data_dir: Path | None = None) -> dict[str, Any]:
    ml_dir = resolve_data_dir(data_dir) / "ml-1m"
    if not (ml_dir / "ratings.dat").is_file():
        raise FileNotFoundError(
            f"MovieLens-1M dataset not found under {ml_dir}. Pass --data-dir <dir> or set CODEASMODEL_DATA_DIR (see docs/DATASETS.md)."
        )
    raw_u: list[tuple[int, int, float, int]] = []
    user_ids: set[int] = set()
    item_ids: set[int] = set()
    with (ml_dir / "ratings.dat").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) == 4:
                u, i, r, ts = int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])
                raw_u.append((u, i, r, ts))
                user_ids.add(u)
                item_ids.add(i)

    u_map = {uid: idx for idx, uid in enumerate(sorted(user_ids))}
    i_map = {iid: idx for idx, iid in enumerate(sorted(item_ids))}
    n_users, n_items = len(u_map), len(i_map)

    # Parse genres & release year from movies.dat
    all_genres: set[str] = set()
    movie_meta: dict[int, tuple[list[str], float]] = {}
    with (ml_dir / "movies.dat").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) >= 3:
                iid = int(parts[0])
                if iid not in i_map:
                    continue
                gs = [g.strip() for g in parts[2].split("|") if g.strip()]
                all_genres.update(gs)
                m = _YEAR_RE.search(parts[1].strip())
                yr = float(m.group(1)) if m else 1995.0
                movie_meta[i_map[iid]] = (gs, yr)

    g_list = sorted(all_genres)
    g_map = {g: idx for idx, g in enumerate(g_list)}
    item_genres = np.zeros((n_items, len(g_list)), dtype=np.float32)
    item_years = np.full((n_items,), 1995.0, dtype=np.float32)
    for idx, (gs, yr) in movie_meta.items():
        for g in gs:
            item_genres[idx, g_map[g]] = 1.0
        item_years[idx] = yr
    item_year_norm = ((item_years - np.mean(item_years)) / (np.std(item_years) + 1e-6)).astype(np.float32)

    by_user: list[list[tuple[int, float, int]]] = [[] for _ in range(n_users)]
    for u, i, r, ts in raw_u:
        by_user[u_map[u]].append((i_map[i], r, ts))

    tr_u: list[int] = []
    tr_i: list[int] = []
    tr_r: list[float] = []
    tr_ts: list[int] = []
    val_targets: list[set[int]] = [set() for _ in range(n_users)]
    test_targets: list[set[int]] = [set() for _ in range(n_users)]
    train_seen: list[set[int]] = [set() for _ in range(n_users)]
    val_seen_all: list[set[int]] = [set() for _ in range(n_users)]

    for u in range(n_users):
        seq = sorted(by_user[u], key=lambda x: (x[2], x[0]))
        m = len(seq)
        n_test = max(1, int(round(0.20 * m)))
        n_val = max(1, int(round(0.10 * m)))
        n_tr = m - n_val - n_test
        assert n_tr >= 5

        tr_part = seq[:n_tr]
        va_part = seq[n_tr : n_tr + n_val]
        te_part = seq[n_tr + n_val :]
        assert tr_part[-1][2] <= va_part[0][2], f"Temporal leak train->val for user {u}"
        assert va_part[-1][2] <= te_part[0][2], f"Temporal leak val->test for user {u}"

        for i, r, ts in tr_part:
            tr_u.append(u); tr_i.append(i); tr_r.append(r); tr_ts.append(ts)
            train_seen[u].add(i)
            val_seen_all[u].add(i)
        for i, _, _ in va_part:
            val_targets[u].add(i)
            val_seen_all[u].add(i)
        for i, _, _ in te_part:
            test_targets[u].add(i)

    tr_u_arr = np.array(tr_u, dtype=np.int32)
    tr_i_arr = np.array(tr_i, dtype=np.int32)
    tr_r_arr = np.array(tr_r, dtype=np.float32)
    tr_ts_arr = np.array(tr_ts, dtype=np.int64)

    item_counts = np.bincount(tr_i_arr, minlength=n_items)
    pop_thresh = int(np.quantile(item_counts[item_counts > 0], 0.80))
    tail_items = set(int(i) for i in range(n_items) if item_counts[i] <= pop_thresh)

    return {
        "n_users": n_users,
        "n_items": n_items,
        "train_arrays": (tr_u_arr, tr_i_arr, tr_r_arr, tr_ts_arr),
        "train_seen": train_seen,
        "val_seen_all": val_seen_all,
        "val_targets": val_targets,
        "test_targets": test_targets,
        "item_genres": item_genres,
        "item_year_norm": item_year_norm,
        "tail_items": tail_items,
    }


def ast_audit(source: str) -> list[str]:
    issues: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    issues.append(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_IMPORTS:
                issues.append(f"Forbidden from-import: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("open", "__import__", "eval", "exec", "compile"):
                issues.append(f"Forbidden builtin call: {node.func.id}()")
    return issues


def rank_metrics_batched(
    score_fn,
    n_users: int,
    n_items: int,
    seen_mask_sets: list[set[int]],
    targets: list[set[int]],
    tail_items: set[int],
    k: int = 10,
    batch_size: int = 512,
) -> dict[str, Any]:
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ndcgs: list[float] = []
    recalls: list[float] = []
    hits: list[float] = []
    tail_recalls: list[float] = []
    recommended_items: set[int] = set()

    for start in range(0, n_users, batch_size):
        end = min(n_users, start + batch_size)
        sc = np.array(score_fn(start, end), dtype=np.float64, copy=True)
        if not np.all(np.isfinite(sc)):
            raise ValueError("Non-finite values in score batch")
        for local_u, u in enumerate(range(start, end)):
            if seen_mask_sets[u]:
                sc[local_u, list(seen_mask_sets[u])] = -1e30

        topk = np.argpartition(-sc, kth=k, axis=1)[:, :k]
        ridx = np.arange(end - start)[:, None]
        order = np.argsort(-sc[ridx, topk], axis=1)
        topk_sorted = topk[ridx, order]

        for local_u, u in enumerate(range(start, end)):
            gt = targets[u]
            if not gt:
                continue
            recs = topk_sorted[local_u].tolist()
            recommended_items.update(recs)
            rel = np.array([1.0 if item in gt else 0.0 for item in recs], dtype=np.float64)
            dcg = float(np.sum(rel * discounts))
            idcg = float(np.sum(discounts[: min(k, len(gt))]))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
            n_hit = float(np.sum(rel))
            recalls.append(n_hit / len(gt))
            hits.append(1.0 if n_hit > 0 else 0.0)
            gt_tail = gt & tail_items
            if gt_tail:
                tail_recalls.append(sum(1 for item in recs if item in gt_tail) / len(gt_tail))

    ndcg_arr = np.array(ndcgs, dtype=np.float64)
    mean_ndcg = float(np.mean(ndcg_arr))
    se_ndcg = float(np.std(ndcg_arr, ddof=1) / math.sqrt(len(ndcg_arr)))
    return {
        f"ndcg@{k}": round(mean_ndcg, 5),
        f"ndcg@{k}_ci95": [round(mean_ndcg - 1.96 * se_ndcg, 5), round(mean_ndcg + 1.96 * se_ndcg, 5)],
        f"recall@{k}": round(float(np.mean(recalls)), 5),
        f"hit_rate@{k}": round(float(np.mean(hits)), 5),
        f"tail_recall@{k}": round(float(np.mean(tail_recalls)) if tail_recalls else 0.0, 5),
        f"catalog_coverage@{k}": round(len(recommended_items) / n_items, 5),
        "unique_items_recommended": len(recommended_items),
    }


def evaluate_candidate(candidate_path: Path, *, min_ndcg10: float = 0.14, data_dir: Path | None = None) -> dict[str, Any]:
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Candidate file not found: {candidate_path}")
    src = candidate_path.read_text(encoding="utf-8")
    audit_issues = ast_audit(src)
    data = load_ml1m_chronological(data_dir=data_dir)
    spec = importlib.util.spec_from_file_location(candidate_path.stem, candidate_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    core_code = getattr(mod, "CORE_CODE", None)
    core_bytes = len(core_code.encode("utf-8")) if isinstance(core_code, str) else len(src.encode("utf-8"))

    t0 = time.perf_counter()
    score_fn = mod.fit_scorer(
        data["train_arrays"],
        data["n_users"],
        data["n_items"],
        data["item_genres"],
        data["item_year_norm"],
    )
    fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    val_m = rank_metrics_batched(score_fn, data["n_users"], data["n_items"], data["train_seen"], data["val_targets"], data["tail_items"], k=10)
    test_m = rank_metrics_batched(score_fn, data["n_users"], data["n_items"], data["val_seen_all"], data["test_targets"], data["tail_items"], k=10)
    eval_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    # Determinism check on first 64 users
    s1 = np.asarray(score_fn(0, 64), dtype=np.float64)
    score_fn_2 = mod.fit_scorer(data["train_arrays"], data["n_users"], data["n_items"], data["item_genres"], data["item_year_norm"])
    s2 = np.asarray(score_fn_2(0, 64), dtype=np.float64)
    deterministic = bool(np.allclose(s1, s2, atol=1e-6))

    passed = (
        len(audit_issues) == 0
        and deterministic
        and val_m["ndcg@10"] >= min_ndcg10
        and test_m["ndcg@10"] >= min_ndcg10
        and test_m["catalog_coverage@10"] >= 0.15
    )
    return {
        "gate": "recsys_ml1m_eval_gate",
        "dataset": "ml-1m (1,000,209 ratings, 6,040 users, 3,706 items)",
        "candidate": candidate_path.name,
        "strategy": getattr(mod, "STRATEGY_NAME", candidate_path.stem),
        "passed": passed,
        "audit_issues": audit_issues,
        "deterministic": deterministic,
        "metrics": {
            "val": val_m,
            "test": test_m,
            "core_bytes": core_bytes,
            "file_bytes": len(src.encode("utf-8")),
            "fit_ms": fit_ms,
            "eval_both_splits_ms": eval_ms,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic MovieLens-1M RecSys Eval Gate")
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None, help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or ./data)")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--min-ndcg10", type=float, default=0.14)
    args = ap.parse_args()

    try:
        rep = evaluate_candidate(args.candidate, min_ndcg10=args.min_ndcg10, data_dir=args.data_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    out = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out + "\n", encoding="utf-8")
    print(out)
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
