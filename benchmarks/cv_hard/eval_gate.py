#!/usr/bin/env python3
"""Immutable Deterministic Evaluation & Anti-Leakage Gate for Hard CV Benchmarks (Fashion-MNIST & CIFAR-10).

Usage:
  python3 eval_gate.py --dataset fmnist  --candidate fmnist_final_hybrid.py --output out/fmnist_final_gate.json --min-acc 0.85
  python3 eval_gate.py --dataset cifar10 --candidate cifar10_final_hybrid.py --output out/cifar10_final_gate.json --min-acc 0.60
"""

from __future__ import annotations

import argparse
import ast
import gzip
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FORBIDDEN_IMPORTS = frozenset({
    "torch", "tensorflow", "keras", "sklearn", "jax", "flax", "onnxruntime",
    "cv2", "PIL", "skimage", "urllib", "requests", "http", "socket", "subprocess", "os", "pathlib",
})


def resolve_data_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("CODEASMODEL_DATA_DIR")
    return Path(env_dir) if env_dir else REPO_ROOT / "data"


def load_fmnist_splits(data_dir: Path | None = None):
    fmnist_dir = resolve_data_dir(data_dir) / "fmnist"
    if not (fmnist_dir / "train-images-idx3-ubyte.gz").is_file():
        raise FileNotFoundError(
            f"Fashion-MNIST dataset not found under {fmnist_dir}. Pass --data-dir <dir> or set CODEASMODEL_DATA_DIR (see docs/DATASETS.md)."
        )

    def read_imgs(p: Path) -> np.ndarray:
        with gzip.open(p, "rb") as f:
            buf = f.read()[16:]
        return np.frombuffer(buf, dtype=np.uint8).reshape(-1, 28, 28).astype(np.float32) / 255.0

    def read_lbls(p: Path) -> np.ndarray:
        with gzip.open(p, "rb") as f:
            buf = f.read()[8:]
        return np.frombuffer(buf, dtype=np.uint8).astype(np.int64)

    x_tr_full = read_imgs(fmnist_dir / "train-images-idx3-ubyte.gz")
    y_tr_full = read_lbls(fmnist_dir / "train-labels-idx1-ubyte.gz")
    x_test = read_imgs(fmnist_dir / "t10k-images-idx3-ubyte.gz")
    y_test = read_lbls(fmnist_dir / "t10k-labels-idx1-ubyte.gz")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(x_tr_full))
    val_idx, tr_idx = idx[:10000], idx[10000:]
    return x_tr_full[tr_idx], y_tr_full[tr_idx], x_tr_full[val_idx], y_tr_full[val_idx], x_test, y_test


def load_cifar10_splits(data_dir: Path | None = None):
    cifar_dir = resolve_data_dir(data_dir) / "cifar10/cifar-10-batches-py"
    if not (cifar_dir / "test_batch").is_file():
        raise FileNotFoundError(
            f"CIFAR-10 dataset not found under {cifar_dir}. Pass --data-dir <dir> or set CODEASMODEL_DATA_DIR (see docs/DATASETS.md)."
        )
    xs, ys = [], []
    for k in range(1, 6):
        with (cifar_dir / f"data_batch_{k}").open("rb") as f:
            d = pickle.load(f, encoding="bytes")
        arr = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
        xs.append(arr)
        ys.append(np.array(d[b"labels"], dtype=np.int64))
    x_tr_full = np.concatenate(xs, axis=0)
    y_tr_full = np.concatenate(ys, axis=0)

    with (cifar_dir / "test_batch").open("rb") as f:
        dt = pickle.load(f, encoding="bytes")
    x_test = dt[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
    y_test = np.array(dt[b"labels"], dtype=np.int64)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(x_tr_full))
    val_idx, tr_idx = idx[:5000], idx[5000:]
    return x_tr_full[tr_idx], y_tr_full[tr_idx], x_tr_full[val_idx], y_tr_full[val_idx], x_test, y_test


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = k / max(n, 1)
    denom = 1.0 + z * z / max(n, 1)
    center = (p + z * z / (2.0 * max(n, 1))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * max(n, 1))) / max(n, 1))) / denom
    return (round(max(0.0, center - half), 5), round(min(1.0, center + half), 5))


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


def load_candidate_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate_candidate(dataset: str, candidate_path: Path, *, min_acc: float, data_dir: Path | None = None) -> dict[str, Any]:
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Candidate file not found: {candidate_path}")
    src = candidate_path.read_text(encoding="utf-8")
    audit_issues = ast_audit(src)
    if dataset == "fmnist":
        _, _, x_val, y_val, x_test, y_test = load_fmnist_splits(data_dir=data_dir)
    elif dataset == "cifar10":
        _, _, x_val, y_val, x_test, y_test = load_cifar10_splits(data_dir=data_dir)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    mod = load_candidate_module(candidate_path)
    core_code = getattr(mod, "CORE_CODE", None)
    core_bytes = len(core_code.encode("utf-8")) if isinstance(core_code, str) else len(src.encode("utf-8"))
    file_bytes = len(src.encode("utf-8"))

    _ = mod.predict_batch(x_val[:16])

    t0 = time.perf_counter()
    val_preds = np.asarray(mod.predict_batch(x_val), dtype=np.int64)
    val_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_preds = np.asarray(mod.predict_batch(x_test), dtype=np.int64)
    test_sec = time.perf_counter() - t1

    val_correct = int(np.sum(val_preds == y_val))
    test_correct = int(np.sum(test_preds == y_test))
    val_acc = val_correct / len(y_val)
    test_acc = test_correct / len(y_test)

    det_preds = np.asarray(mod.predict_batch(x_test[:128]), dtype=np.int64)
    deterministic = bool(np.array_equal(det_preds, test_preds[:128]))

    per_class_recall = {str(c): round(float(np.mean(test_preds[y_test == c] == c)), 4) for c in range(10)}
    ms_per_1k = round((test_sec / len(y_test)) * 1000.0 * 1000.0, 2)
    passed = (len(audit_issues) == 0) and deterministic and (val_acc >= min_acc) and (test_acc >= min_acc)

    return {
        "gate": f"cv_{dataset}_eval_gate",
        "dataset": dataset,
        "candidate": candidate_path.name,
        "strategy": getattr(mod, "STRATEGY_NAME", candidate_path.stem),
        "passed": passed,
        "audit_issues": audit_issues,
        "deterministic": deterministic,
        "metrics": {
            "val_accuracy": round(val_acc, 5),
            "val_ci95": list(wilson_ci_95(val_correct, len(y_val))),
            "test_accuracy": round(test_acc, 5),
            "test_ci95": list(wilson_ci_95(test_correct, len(y_test))),
            "val_test_gap": round(val_acc - test_acc, 5),
            "core_bytes": core_bytes,
            "file_bytes": file_bytes,
            "latency_ms_per_1k": ms_per_1k,
            "min_class_recall": min(per_class_recall.values()),
            "per_class_recall": per_class_recall,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Hard CV Deterministic Gate (Fashion-MNIST / CIFAR-10)")
    ap.add_argument("--dataset", choices=["fmnist", "cifar10"], required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None, help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or ./data)")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--min-acc", type=float, default=0.60)
    args = ap.parse_args()

    try:
        rep = evaluate_candidate(args.dataset, args.candidate, min_acc=args.min_acc, data_dir=args.data_dir)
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
