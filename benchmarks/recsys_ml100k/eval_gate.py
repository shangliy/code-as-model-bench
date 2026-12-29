#!/usr/bin/env python3
"""Immutable Deterministic Evaluation & Anti-Leakage Gate for RecSys Code-as-Model (MovieLens-100K).

Used directly as a `persona-org` native Gate(...) command:
  python3 eval_gate.py --candidate candidate_a_spectral_ease.py --output out/gate_a.json

Enforces:
  1. Strict chronological per-user split (first 70% train, next 10% val, last 20% held-out test)
     with hard assertion that max_train_ts <= min_val_ts <= min_test_ts for every user (zero future leakage!).
  2. Full-catalog Top-10 ranking over all 1,682 items (no sampled-negative shortcut), masking all seen train items.
  3. Anti-popularity-collapse metrics: CatalogCoverage@10 and TailRecall@10 (items outside Top-20% popularity).
  4. Static AST audit forbidding heavy ML/RecSys libraries (torch/implicit/lightfm/sklearn/surprise) and disk/net I/O.
  5. Exact core code byte count + end-to-end fit/serve latency (ms).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FORBIDDEN_IMPORTS = frozenset({
    "torch", "tensorflow", "keras", "sklearn", "implicit", "lightfm", "surprise",
    "recbole", "cornac", "urllib", "requests", "http", "socket", "subprocess", "os", "pathlib",
})


def resolve_data_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("CODEASMODEL_DATA_DIR")
    return Path(env_dir) if env_dir else REPO_ROOT / "data"


def load_ml100k_chronological(data_dir: Path | None = None) -> dict[str, Any]:
    """Load MovieLens-100K and build a zero-leakage per-user chronological 70/10/20 split."""
    ml_dir = resolve_data_dir(data_dir) / "ml-100k"
    if not (ml_dir / "u.data").is_file():
        raise FileNotFoundError(
            f"MovieLens-100K dataset not found under {ml_dir}. Pass --data-dir <dir> or set CODEASMODEL_DATA_DIR (see docs/DATASETS.md)."
        )
    raw_u: list[tuple[int, int, float, int]] = []
    with (ml_dir / "u.data").open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 4:
                raw_u.append((int(parts[0]) - 1, int(parts[1]) - 1, float(parts[2]), int(parts[3])))

    n_users = max(r[0] for r in raw_u) + 1
    n_items = max(r[1] for r in raw_u) + 1

    # Load item genre vectors (19 binary genres) + release year normalized
    item_genres = np.zeros((n_items, 19), dtype=np.float32)
    item_years = np.full((n_items,), 1995.0, dtype=np.float32)
    with (ml_dir / "u.item").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) >= 24:
                iid = int(parts[0]) - 1
                item_genres[iid] = [float(x) for x in parts[-19:]]
                date_str = parts[2]
                if len(date_str) >= 4 and date_str[-4:].isdigit():
                    item_years[iid] = float(date_str[-4:])
    item_year_norm = ((item_years - np.mean(item_years)) / (np.std(item_years) + 1e-6)).astype(np.float32)

    by_user: list[list[tuple[int, float, int]]] = [[] for _ in range(n_users)]
    for u, i, r, ts in raw_u:
        by_user[u].append((i, r, ts))

    train_rows: list[tuple[int, int, float, int]] = []
    val_targets: list[set[int]] = [set() for _ in range(n_users)]
    test_targets: list[set[int]] = [set() for _ in range(n_users)]
    train_seen: list[set[int]] = [set() for _ in range(n_users)]
    val_seen_all: list[set[int]] = [set() for _ in range(n_users)]

    for u in range(n_users):
        # Deterministic sort by (timestamp, item_id)
        seq = sorted(by_user[u], key=lambda x: (x[2], x[0]))
        m = len(seq)
        n_test = max(1, int(round(0.20 * m)))
        n_val = max(1, int(round(0.10 * m)))
        n_tr = m - n_val - n_test
        assert n_tr >= 5, f"User {u} has too few train interactions: {n_tr}"

        tr_part = seq[:n_tr]
        va_part = seq[n_tr : n_tr + n_val]
        te_part = seq[n_tr + n_val :]

        # Strict chronological zero-leakage invariant
        assert tr_part[-1][2] <= va_part[0][2], f"Temporal leak train->val for user {u}"
        assert va_part[-1][2] <= te_part[0][2], f"Temporal leak val->test for user {u}"

        for i, r, ts in tr_part:
            train_rows.append((u, i, r, ts))
            train_seen[u].add(i)
            val_seen_all[u].add(i)
        for i, r, ts in va_part:
            val_targets[u].add(i)
            val_seen_all[u].add(i)
        for i, r, ts in te_part:
            test_targets[u].add(i)

    # Identify tail items = bottom 80% by training interaction frequency
    item_counts = np.zeros(n_items, dtype=np.int64)
    for _, i, _, _ in train_rows:
        item_counts[i] += 1
    pop_thresh = int(np.quantile(item_counts[item_counts > 0], 0.80))
    tail_items = set(int(i) for i in range(n_items) if item_counts[i] <= pop_thresh)

    return {
        "n_users": n_users,
        "n_items": n_items,
        "train_rows": train_rows,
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
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    issues.append(f"Forbidden import in ranker artifact: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                issues.append(f"Forbidden from-import in ranker artifact: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("open", "__import__", "eval", "exec", "compile"):
                issues.append(f"Forbidden builtin call `{node.func.id}()` in ranker artifact")
    return issues


def rank_metrics_at_k(
    scores: np.ndarray,
    seen_mask_sets: list[set[int]],
    targets: list[set[int]],
    tail_items: set[int],
    k: int = 10,
) -> dict[str, Any]:
    n_users, n_items = scores.shape
    sc = np.array(scores, dtype=np.float64, copy=True)
    # Mask already-seen items strictly to -inf
    for u in range(n_users):
        if seen_mask_sets[u]:
            sc[u, list(seen_mask_sets[u])] = -1e30

    # Top-k indices per user
    topk = np.argpartition(-sc, kth=k, axis=1)[:, :k]
    # Sort within top-k
    row_idx = np.arange(n_users)[:, None]
    topk_scores = sc[row_idx, topk]
    order = np.argsort(-topk_scores, axis=1)
    topk_sorted = topk[row_idx, order]

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ndcgs: list[float] = []
    recalls: list[float] = []
    hits: list[float] = []
    tail_recalls: list[float] = []
    recommended_items: set[int] = set()

    for u in range(n_users):
        gt = targets[u]
        if not gt:
            continue
        recs = topk_sorted[u].tolist()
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
            tail_hit = sum(1 for item in recs if item in gt_tail)
            tail_recalls.append(tail_hit / len(gt_tail))

    ndcg_arr = np.array(ndcgs, dtype=np.float64)
    mean_ndcg = float(np.mean(ndcg_arr))
    se_ndcg = float(np.std(ndcg_arr, ddof=1) / math.sqrt(len(ndcg_arr)))
    ci95 = [round(mean_ndcg - 1.96 * se_ndcg, 5), round(mean_ndcg + 1.96 * se_ndcg, 5)]

    return {
        f"ndcg@{k}": round(mean_ndcg, 5),
        f"ndcg@{k}_ci95": ci95,
        f"recall@{k}": round(float(np.mean(recalls)), 5),
        f"hit_rate@{k}": round(float(np.mean(hits)), 5),
        f"tail_recall@{k}": round(float(np.mean(tail_recalls)) if tail_recalls else 0.0, 5),
        f"catalog_coverage@{k}": round(len(recommended_items) / n_items, 5),
        "unique_items_recommended": len(recommended_items),
    }


def load_candidate_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import candidate {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate_candidate(candidate_path: Path, *, min_ndcg10: float = 0.14, data_dir: Path | None = None) -> dict[str, Any]:
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Candidate file not found: {candidate_path}")
    src = candidate_path.read_text(encoding="utf-8")
    audit_issues = ast_audit(src)
    data = load_ml100k_chronological(data_dir=data_dir)
    mod = load_candidate_module(candidate_path)
    if not hasattr(mod, "fit_and_score"):
        raise AttributeError(f"{candidate_path} must define `fit_and_score(train_rows, n_users, n_items, item_genres, item_year_norm) -> np.ndarray`")

    core_code = getattr(mod, "CORE_CODE", None)
    core_bytes = len(core_code.encode("utf-8")) if isinstance(core_code, str) else len(src.encode("utf-8"))
    file_bytes = len(src.encode("utf-8"))

    t0 = time.perf_counter()
    scores = np.asarray(
        mod.fit_and_score(
            data["train_rows"],
            data["n_users"],
            data["n_items"],
            data["item_genres"],
            data["item_year_norm"],
        ),
        dtype=np.float64,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if scores.shape != (data["n_users"], data["n_items"]):
        raise ValueError(f"Score matrix shape mismatch: {scores.shape}")
    if not np.all(np.isfinite(scores)):
        audit_issues.append("Non-finite NaN/Inf values present in predicted score matrix")

    # Evaluate strictly on val (masking train_seen) and held-out test (masking train+val seen)
    val_m = rank_metrics_at_k(scores, data["train_seen"], data["val_targets"], data["tail_items"], k=10)
    test_m = rank_metrics_at_k(scores, data["val_seen_all"], data["test_targets"], data["tail_items"], k=10)

    # Determinism check
    scores_2 = np.asarray(
        mod.fit_and_score(
            data["train_rows"],
            data["n_users"],
            data["n_items"],
            data["item_genres"],
            data["item_year_norm"],
        ),
        dtype=np.float64,
    )
    deterministic = bool(np.allclose(scores, scores_2, atol=1e-7))

    passed = (
        len(audit_issues) == 0
        and deterministic
        and val_m["ndcg@10"] >= min_ndcg10
        and test_m["ndcg@10"] >= min_ndcg10
        and test_m["catalog_coverage@10"] >= 0.10
    )

    return {
        "gate": "recsys_ml100k_eval_gate",
        "candidate": candidate_path.name,
        "strategy": getattr(mod, "STRATEGY_NAME", candidate_path.stem),
        "passed": passed,
        "audit_issues": audit_issues,
        "deterministic": deterministic,
        "metrics": {
            "val": val_m,
            "test": test_m,
            "core_bytes": core_bytes,
            "file_bytes": file_bytes,
            "fit_and_score_ms": elapsed_ms,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic MovieLens-100K RecSys Code-as-Model Eval Gate")
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None, help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or ./data)")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--min-ndcg10", type=float, default=0.14)
    args = ap.parse_args()

    try:
        report = evaluate_candidate(args.candidate, min_ndcg10=args.min_ndcg10, data_dir=args.data_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    out_text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
