#!/usr/bin/env python3
"""Immutable Deterministic Evaluation & Anti-Leakage Gate for CV Code-as-Model (MNIST).

Used directly as a `persona-org` native Gate(...) command:
  python3 eval_gate.py --candidate candidate_a_spectral.py --output out/gate_a.json

Enforces:
  1. Static AST audit: forbids external ML frameworks (torch/sklearn/keras) and I/O/network
     inside inference code, ensuring genuine self-contained code-as-model execution.
  2. Exact byte-size measurement of the self-contained inference core (`CORE_CODE` or `predict`).
  3. Held-out validation (10k) and untouched official MNIST test (10k) accuracy with 95% Wilson CI.
  4. CPU latency benchmarking (ms per 1,000 images) and per-class recall diagnostics.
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
    "torch", "tensorflow", "keras", "sklearn", "jax", "flax", "onnxruntime",
    "urllib", "requests", "http", "socket", "subprocess", "os", "pathlib",
})


def resolve_data_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("CODEASMODEL_DATA_DIR")
    return Path(env_dir) if env_dir else REPO_ROOT / "data"


def load_mnist_splits(data_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data_path = resolve_data_dir(data_dir) / "mnist.npz"
    if not data_path.is_file():
        raise FileNotFoundError(
            f"MNIST dataset not found at {data_path}. Pass --data-dir <dir> or set CODEASMODEL_DATA_DIR (see docs/DATASETS.md)."
        )
    d = np.load(data_path)
    x_tr_full = d["x_train"].astype(np.float32) / 255.0
    y_tr_full = d["y_train"].astype(np.int64)
    x_test = d["x_test"].astype(np.float32) / 255.0
    y_test = d["y_test"].astype(np.int64)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(x_tr_full))
    val_idx, tr_idx = idx[:10000], idx[10000:]
    return (
        x_tr_full[tr_idx], y_tr_full[tr_idx],
        x_tr_full[val_idx], y_tr_full[val_idx],
        x_test, y_test,
    )


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def ast_audit(source: str) -> list[str]:
    issues: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    issues.append(f"Forbidden import in inference artifact: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                issues.append(f"Forbidden from-import in inference artifact: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("open", "__import__", "eval", "exec", "compile"):
                issues.append(f"Forbidden builtin call `{node.func.id}()` in inference artifact")
    return issues


def load_candidate_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import candidate {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate_candidate(candidate_path: Path, *, min_acc: float = 0.90, data_dir: Path | None = None) -> dict[str, Any]:
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Candidate file not found: {candidate_path}")
    src = candidate_path.read_text(encoding="utf-8")
    audit_issues = ast_audit(src)
    _, _, x_val, y_val, x_test, y_test = load_mnist_splits(data_dir=data_dir)

    mod = load_candidate_module(candidate_path)
    if not hasattr(mod, "predict_batch"):
        raise AttributeError(f"{candidate_path} must define `predict_batch(X: np.ndarray) -> np.ndarray`")

    core_code = getattr(mod, "CORE_CODE", None)
    core_bytes = len(core_code.encode("utf-8")) if isinstance(core_code, str) else len(src.encode("utf-8"))
    file_bytes = len(src.encode("utf-8"))

    # Warmup on 16 images
    _ = mod.predict_batch(x_val[:16])

    t0 = time.perf_counter()
    val_preds = np.asarray(mod.predict_batch(x_val), dtype=np.int64)
    val_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_preds = np.asarray(mod.predict_batch(x_test), dtype=np.int64)
    test_sec = time.perf_counter() - t1

    if val_preds.shape != y_val.shape or test_preds.shape != y_test.shape:
        raise ValueError(f"Prediction shape mismatch: val={val_preds.shape}, test={test_preds.shape}")

    val_correct = int(np.sum(val_preds == y_val))
    test_correct = int(np.sum(test_preds == y_test))
    val_acc = val_correct / len(y_val)
    test_acc = test_correct / len(y_test)

    # Determinism check on 256 samples
    det_preds = np.asarray(mod.predict_batch(x_test[:256]), dtype=np.int64)
    deterministic = bool(np.array_equal(det_preds, test_preds[:256]))

    per_class_recall = {}
    for c in range(10):
        mask = y_test == c
        per_class_recall[str(c)] = round(float(np.mean(test_preds[mask] == c)), 4)

    ms_per_1k = round((test_sec / len(y_test)) * 1000.0 * 1000.0, 2)
    passed = (len(audit_issues) == 0) and deterministic and (val_acc >= min_acc) and (test_acc >= min_acc)

    return {
        "gate": "cv_mnist_eval_gate",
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
    ap = argparse.ArgumentParser(description="Deterministic MNIST Code-as-Model Eval Gate")
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None, help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or ./data)")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--min-acc", type=float, default=0.90)
    args = ap.parse_args()

    try:
        report = evaluate_candidate(args.candidate, min_acc=args.min_acc, data_dir=args.data_dir)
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
