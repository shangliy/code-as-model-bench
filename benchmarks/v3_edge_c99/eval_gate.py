#!/usr/bin/env python3
"""Deterministic Compiler + UBSan/ASan + Subject-Disjoint Gate for Benchmark #15 (edge_imu_c99).

Supports both:
  - Standalone Pure-NumPy `.py` candidates (AST purity audited, zero sklearn/scipy/torch/IO)
  - Standalone Zero-Dependency ANSI C99 `.c` candidates (static header/symbol audit,
    `gcc -O3 -std=c99 -Wall -Wextra -Werror`, optional UBSan+ASan check on real windows,
    stripped `.o` footprint via `gcc -Os` + `size`, and exact CPU latency in us/win).

Usage:
  python3 eval_gate.py --candidate final_edge.c --data-dir /path/to/data --ubsan --output out/final_gate.json
  python3 eval_gate.py --candidate candidate_a_spectral.py --data-dir /path/to/data --output out/track_a_gate.json
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

IMU_CHANNELS = (
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
)

ACTIVITY_NAMES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
)

FORBIDDEN_PY_IMPORTS = frozenset({
    "torch", "tensorflow", "keras", "sklearn", "scipy", "jax", "flax",
    "lightgbm", "xgboost", "catboost", "onnxruntime", "cv2", "PIL", "skimage",
    "urllib", "requests", "http", "socket", "subprocess", "os", "pathlib", "ctypes",
})

ALLOWED_C_HEADERS = frozenset({
    "math.h",
    "stdint.h",
    "stddef.h",
    "string.h",
})

FORBIDDEN_C_TOKENS = frozenset({
    "malloc", "calloc", "realloc", "free", "aligned_alloc", "valloc", "alloca",
    "fopen", "freopen", "fdopen", "popen", "pclose", "fclose",
    "system", "socket", "connect", "bind", "listen", "accept",
    "fork", "execv", "execl", "execve", "execvp", "dlopen", "dlsym",
    "mmap", "sbrk", "brk",
    "printf", "fprintf", "vprintf", "vfprintf", "scanf", "fscanf",
    "fgets", "fread", "fwrite", "puts", "putchar",
})

FORBIDDEN_C_SYMBOLS = frozenset({
    "malloc", "calloc", "realloc", "free", "fopen", "popen", "system",
    "socket", "connect", "fork", "execv", "execl", "execve", "dlopen",
    "open", "read", "write", "printf", "fprintf", "puts",
})


def resolve_data_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("CODEASMODEL_DATA_DIR")
    return Path(env_dir) if env_dir else REPO_ROOT / "data"


def _load_har_split(har_root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig_dir = har_root / split / "Inertial Signals"
    if not sig_dir.is_dir():
        raise FileNotFoundError(
            f"UCI HAR Inertial Signals not found under {sig_dir}. "
            "Pass --data-dir <dir> or set CODEASMODEL_DATA_DIR."
        )
    ch_arrays: list[np.ndarray] = []
    for ch in IMU_CHANNELS:
        fpath = sig_dir / f"{ch}_{split}.txt"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing raw sensor signal file: {fpath}")
        raw_txt = fpath.read_text(encoding="ascii")
        arr = np.fromstring(raw_txt, sep=" ", dtype=np.float32)
        if arr.size % 128 != 0:
            raise ValueError(f"Unexpected element count {arr.size} in {fpath}")
        ch_arrays.append(arr.reshape(-1, 128))
    X = np.ascontiguousarray(np.stack(ch_arrays, axis=1), dtype=np.float32)  # (N, 9, 128)
    y_path = har_root / split / f"y_{split}.txt"
    s_path = har_root / split / f"subject_{split}.txt"
    if not y_path.is_file() or not s_path.is_file():
        raise FileNotFoundError(f"Missing labels or subject file in {har_root / split}")
    y = np.fromstring(y_path.read_text(encoding="ascii"), sep=" ", dtype=np.int64) - 1
    subj = np.fromstring(s_path.read_text(encoding="ascii"), sep=" ", dtype=np.int64)
    if len(y) != X.shape[0] or len(subj) != X.shape[0]:
        raise ValueError(f"Shape mismatch in {split}: X={X.shape}, y={y.shape}, subj={subj.shape}")
    return X, y, subj


def load_raw_uci_har_splits(
    data_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load raw 9-channel 128-sample 50Hz UCI HAR waveforms with strict subject-disjoint splits.

    Official train (7,352 windows, 21 subjects) -> 17 train subjects / 4 val subjects (seed=42
    on sorted unique subject_train IDs).
    Official test (2,947 windows, 9 unseen subjects) -> held-out test set.
    """
    har_root = resolve_data_dir(data_dir) / "UCI HAR Dataset"
    X_full, y_full, s_full = _load_har_split(har_root, "train")
    X_test, y_test, s_test = _load_har_split(har_root, "test")

    train_subjs_all = np.sort(np.unique(s_full))
    test_subjs = np.sort(np.unique(s_test))
    overlap = set(train_subjs_all.tolist()) & set(test_subjs.tolist())
    if overlap:
        raise RuntimeError(f"Subject leakage detected between train and test: {overlap}")

    rng = np.random.default_rng(42)
    perm = rng.permutation(train_subjs_all)
    val_subjs = sorted(int(x) for x in perm[:4])
    tr_subjs = sorted(int(x) for x in perm[4:])
    val_mask = np.isin(s_full, val_subjs)

    X_tr = np.ascontiguousarray(X_full[~val_mask], dtype=np.float32)
    y_tr = y_full[~val_mask].copy()
    X_val = np.ascontiguousarray(X_full[val_mask], dtype=np.float32)
    y_val = y_full[val_mask].copy()

    meta = {
        "train_subjects": tr_subjs,
        "val_subjects": val_subjs,
        "test_subjects": [int(x) for x in test_subjs],
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "shape_per_window": [9, 128],
    }
    return X_tr, y_tr, X_val, y_val, X_test, y_test, meta


def wilson_ci_95(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / max(n, 1)
    denom = 1.0 + z * z / max(n, 1)
    center = (p + z * z / (2.0 * max(n, 1))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * max(n, 1))) / max(n, 1))) / denom
    return [round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)]


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 6) -> float:
    f1s: list[float] = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def ast_audit_python(source: str) -> list[str]:
    issues: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_PY_IMPORTS:
                    issues.append(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_PY_IMPORTS:
                issues.append(f"Forbidden from-import: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("open", "__import__", "eval", "exec", "compile"):
                issues.append(f"Forbidden builtin call: {node.func.id}()")
    return issues


def _strip_c_comments(source: str) -> str:
    # Remove /* ... */ and // ... comments while keeping string literals intact
    pattern = re.compile(
        r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|(/\*.*?\*/|//[^\n]*)',
        re.DOTALL,
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else " ", source)


def _strip_c_strings(source: str) -> str:
    pattern = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.DOTALL)
    return pattern.sub('""', source)


def static_audit_c99(source: str) -> list[str]:
    issues: list[str] = []
    no_comments = _strip_c_comments(source)

    # Check every #include directive
    for m in re.finditer(r"^\s*#\s*include\s*([<\"])([^>\"]+)[>\"]", no_comments, re.MULTILINE):
        delim, header = m.group(1), m.group(2).strip()
        if delim != "<" or header not in ALLOWED_C_HEADERS:
            issues.append(f"Forbidden C header include: {delim}{header}{'>' if delim == '<' else '\"'}")

    # Check forbidden tokens outside comments and string literals
    code_only = _strip_c_strings(no_comments)
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", code_only):
        if tok in FORBIDDEN_C_TOKENS:
            issues.append(f"Forbidden C identifier/call: {tok}")

    # Deduplicate while preserving order
    return list(dict.fromkeys(issues))


def _audit_object_symbols(obj_path: Path) -> list[str]:
    proc = subprocess.run(
        ["nm", "-u", str(obj_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return [f"nm failed: {proc.stderr.strip()}"]
    issues: list[str] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        sym = parts[-1].split("@")[0].lstrip("_")
        if sym in FORBIDDEN_C_SYMBOLS:
            issues.append(f"Forbidden external symbol in .o: {parts[-1]}")
    return list(dict.fromkeys(issues))


def _parse_size_output(obj_path: Path) -> dict[str, int]:
    proc = subprocess.run(
        ["size", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"Unexpected `size` output: {proc.stdout!r}")
    parts = lines[1].split()
    return {
        "object_text_bytes": int(parts[0]),
        "object_data_bytes": int(parts[1]),
        "object_bss_bytes": int(parts[2]),
        "object_dec_bytes": int(parts[3]),
        "object_file_bytes": int(obj_path.stat().st_size),
    }


def _run_ubsan_asan_harness(
    candidate_path: Path,
    X_sample: np.ndarray,
    expected_preds: np.ndarray,
    tmpdir: Path,
) -> tuple[bool, str]:
    """Compile and execute a UBSan + ASan C harness on real IMU windows."""
    n_win = int(X_sample.shape[0])
    x_bin = tmpdir / "ubsan_x.bin"
    out_bin = tmpdir / "ubsan_out.bin"
    X_sample.astype(np.float32, copy=False).tofile(x_bin)

    harness_c = tmpdir / "ubsan_harness.c"
    harness_c.write_text(
        """#include <stdio.h>
#include <stdlib.h>

extern void predict_batch(const float *X, int n_samples, int *out);

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int n = atoi(argv[1]);
    size_t n_floats = (size_t)n * 9u * 128u;
    float *X = (float *)malloc(n_floats * sizeof(float));
    int *out = (int *)malloc((size_t)n * sizeof(int));
    if (!X || !out) return 3;

    FILE *fx = fopen(argv[2], "rb");
    if (!fx) return 4;
    if (fread(X, sizeof(float), n_floats, fx) != n_floats) return 5;
    fclose(fx);

    predict_batch(X, n, out);

    for (int i = 0; i < n; ++i) {
        if (out[i] < 0 || out[i] > 5) {
            fprintf(stderr, "Invalid class prediction out[%d]=%d\\n", i, out[i]);
            free(X);
            free(out);
            return 6;
        }
    }

    FILE *fo = fopen(argv[3], "wb");
    if (!fo) return 7;
    if (fwrite(out, sizeof(int), (size_t)n, fo) != (size_t)n) return 8;
    fclose(fo);

    free(X);
    free(out);
    return 0;
}
""",
        encoding="utf-8",
    )

    ubsan_bin = tmpdir / "ubsan_runner"
    comp = subprocess.run(
        [
            "gcc", "-O1", "-std=c99", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=undefined,address", "-fno-omit-frame-pointer",
            str(harness_c), str(candidate_path), "-lm", "-o", str(ubsan_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if comp.returncode != 0:
        return False, f"UBSan/ASan compile failed: {comp.stderr.strip()}"

    env = os.environ.copy()
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
    run = subprocess.run(
        [str(ubsan_bin), str(n_win), str(x_bin), str(out_bin)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if run.returncode != 0:
        return False, f"UBSan/ASan runtime error (rc={run.returncode}): {run.stderr.strip()}"

    ubsan_preds = np.fromfile(out_bin, dtype=np.int32).astype(np.int64)
    if not np.array_equal(ubsan_preds, expected_preds):
        diffs = int(np.sum(ubsan_preds != expected_preds))
        return False, f"UBSan/ASan predictions diverged from -O3 build on {diffs}/{n_win} windows"
    return True, f"UBSan+ASan passed on {n_win} real windows (0 warnings, 0 UB, 0 OOB, exact match)"


def evaluate_c99_candidate(
    candidate_path: Path,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    run_ubsan: bool,
    min_acc: float,
    split_meta: dict[str, Any],
) -> dict[str, Any]:
    src = candidate_path.read_text(encoding="utf-8")
    source_bytes = int(candidate_path.stat().st_size)
    sha256_short = hashlib.sha256(candidate_path.read_bytes()).hexdigest()[:16]
    audit_issues = static_audit_c99(src)

    with tempfile.TemporaryDirectory(prefix="edge_c99_gate_") as td:
        tmpdir = Path(td)
        so_path = tmpdir / "model.so"
        obj_path = tmpdir / "model.o"

        # 1. Strict -O3 -std=c99 -Wall -Wextra -Werror shared library build
        comp_so = subprocess.run(
            [
                "gcc", "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror",
                "-shared", "-fPIC", str(candidate_path), "-lm", "-o", str(so_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        compile_ok = comp_so.returncode == 0 and not comp_so.stderr.strip()
        if not compile_ok:
            audit_issues.append(f"gcc -O3 -Werror failed: {comp_so.stderr.strip()}")
            return {
                "gate": "edge_imu_c99_gate",
                "benchmark": "edge_imu_c99",
                "candidate": candidate_path.name,
                "candidate_type": "c99",
                "passed": False,
                "audit_issues": audit_issues,
                "compile_ok": False,
                "ubsan_pass": False,
                "metrics": {"file_bytes": source_bytes},
            }

        # 2. Stripped -Os object build + symbol audit + section size
        comp_o = subprocess.run(
            [
                "gcc", "-Os", "-std=c99", "-Wall", "-Wextra", "-Werror",
                "-c", str(candidate_path), "-o", str(obj_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp_o.returncode != 0:
            audit_issues.append(f"gcc -Os -c failed: {comp_o.stderr.strip()}")
            size_info = {
                "object_text_bytes": 0,
                "object_data_bytes": 0,
                "object_bss_bytes": 0,
                "object_dec_bytes": 0,
                "object_file_bytes": 0,
            }
        else:
            audit_issues.extend(_audit_object_symbols(obj_path))
            subprocess.run(["strip", "--strip-unneeded", str(obj_path)], check=False)
            size_info = _parse_size_output(obj_path)

        # 3. Load shared object and evaluate via ctypes
        lib = ctypes.CDLL(str(so_path))
        has_batch = hasattr(lib, "predict_batch")
        has_one = hasattr(lib, "predict_one")
        if not has_batch and not has_one:
            audit_issues.append("Neither predict_batch nor predict_one exported")
            return {
                "gate": "edge_imu_c99_gate",
                "benchmark": "edge_imu_c99",
                "candidate": candidate_path.name,
                "candidate_type": "c99",
                "passed": False,
                "audit_issues": audit_issues,
                "compile_ok": True,
                "ubsan_pass": False,
                "metrics": {"file_bytes": source_bytes, **size_info},
            }

        if has_batch:
            fn_batch = lib.predict_batch
            fn_batch.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            fn_batch.restype = None

            def run_predict(X: np.ndarray) -> np.ndarray:
                Xc = np.ascontiguousarray(X, dtype=np.float32)
                n = int(Xc.shape[0])
                out = np.empty(n, dtype=np.int32)
                fn_batch(
                    Xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                )
                return out.astype(np.int64)
        else:
            fn_one = lib.predict_one
            fn_one.argtypes = [ctypes.POINTER(ctypes.c_float)]
            fn_one.restype = ctypes.c_int

            def run_predict(X: np.ndarray) -> np.ndarray:
                Xc = np.ascontiguousarray(X, dtype=np.float32)
                n = int(Xc.shape[0])
                out = np.empty(n, dtype=np.int64)
                base_ptr = Xc.ctypes.data
                stride = 9 * 128 * 4
                for i in range(n):
                    ptr = ctypes.cast(base_ptr + i * stride, ctypes.POINTER(ctypes.c_float))
                    out[i] = fn_one(ptr)
                return out

        # Warmup
        _ = run_predict(X_val[:64])

        # Validation evaluation
        val_preds = run_predict(X_val)

        # Held-out test evaluation + fair repeated timing across all 2,947 windows
        X_test_c = np.ascontiguousarray(X_test, dtype=np.float32)
        t_first = time.perf_counter()
        test_preds = run_predict(X_test_c)
        first_elapsed = time.perf_counter() - t_first

        repeats = 15 if first_elapsed < 0.05 else (5 if first_elapsed < 0.25 else 3)
        times: list[float] = [first_elapsed]
        for _ in range(repeats - 1):
            t0 = time.perf_counter()
            _ = run_predict(X_test_c)
            times.append(time.perf_counter() - t0)
        med_sec = float(np.median(times))
        us_per_win = round((med_sec / len(y_test)) * 1e6, 3)

        # Determinism check
        det_preds = run_predict(X_test_c[:256])
        deterministic = bool(np.array_equal(det_preds, test_preds[:256]))

        # Optional UBSan + ASan verification on 64 real windows
        ubsan_pass: bool | None = None
        ubsan_note = "skipped (--ubsan not set)"
        if run_ubsan:
            if not has_batch:
                ubsan_pass = False
                ubsan_note = "UBSan harness requires predict_batch export"
            else:
                ubsan_pass, ubsan_note = _run_ubsan_asan_harness(
                    candidate_path, X_test_c[:64], test_preds[:64], tmpdir
                )

    val_correct = int(np.sum(val_preds == y_val))
    test_correct = int(np.sum(test_preds == y_test))
    val_acc = val_correct / len(y_val)
    test_acc = test_correct / len(y_test)
    macro_f1 = compute_macro_f1(y_test, test_preds, n_classes=6)
    per_class_recall = {
        str(c): round(float(np.mean(test_preds[y_test == c] == c)), 4)
        for c in range(6)
    }
    min_rec = min(per_class_recall.values())

    passed = (
        compile_ok
        and len(audit_issues) == 0
        and deterministic
        and (ubsan_pass is not False)
        and (val_acc >= min_acc)
        and (test_acc >= min_acc)
    )

    return {
        "gate": "edge_imu_c99_gate",
        "benchmark": "edge_imu_c99",
        "candidate": candidate_path.name,
        "candidate_type": "c99",
        "framework": "pure-c99",
        "verified_sha256": sha256_short,
        "passed": passed,
        "compile_ok": compile_ok,
        "audit_issues": audit_issues,
        "deterministic": deterministic,
        "ubsan_pass": ubsan_pass,
        "ubsan_note": ubsan_note,
        "split": split_meta,
        "metrics": {
            "val_accuracy": round(val_acc, 5),
            "val_ci95": wilson_ci_95(val_correct, len(y_val)),
            "test_accuracy": round(test_acc, 5),
            "test_ci95": wilson_ci_95(test_correct, len(y_test)),
            "val_test_gap": round(val_acc - test_acc, 5),
            "macro_f1": round(macro_f1, 5),
            "min_class_recall": min_rec,
            "per_class_recall": per_class_recall,
            "file_bytes": source_bytes,
            **size_info,
            "latency_us_per_win": us_per_win,
        },
    }


def evaluate_python_candidate(
    candidate_path: Path,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    min_acc: float,
    split_meta: dict[str, Any],
) -> dict[str, Any]:
    src = candidate_path.read_text(encoding="utf-8")
    source_bytes = int(candidate_path.stat().st_size)
    sha256_short = hashlib.sha256(candidate_path.read_bytes()).hexdigest()[:16]
    audit_issues = ast_audit_python(src)

    spec = importlib.util.spec_from_file_location(candidate_path.stem, candidate_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Warmup
    _ = mod.predict_batch(X_val[:64])

    val_preds = np.asarray(mod.predict_batch(X_val), dtype=np.int64)

    t0 = time.perf_counter()
    test_preds = np.asarray(mod.predict_batch(X_test), dtype=np.int64)
    first_elapsed = time.perf_counter() - t0

    repeats = 5 if first_elapsed < 0.2 else 3
    times = [first_elapsed]
    for _ in range(repeats - 1):
        ts = time.perf_counter()
        _ = mod.predict_batch(X_test)
        times.append(time.perf_counter() - ts)
    med_sec = float(np.median(times))
    us_per_win = round((med_sec / len(y_test)) * 1e6, 3)

    det_preds = np.asarray(mod.predict_batch(X_test[:256]), dtype=np.int64)
    deterministic = bool(np.array_equal(det_preds, test_preds[:256]))

    val_correct = int(np.sum(val_preds == y_val))
    test_correct = int(np.sum(test_preds == y_test))
    val_acc = val_correct / len(y_val)
    test_acc = test_correct / len(y_test)
    macro_f1 = compute_macro_f1(y_test, test_preds, n_classes=6)
    per_class_recall = {
        str(c): round(float(np.mean(test_preds[y_test == c] == c)), 4)
        for c in range(6)
    }
    min_rec = min(per_class_recall.values())

    passed = (
        len(audit_issues) == 0
        and deterministic
        and (val_acc >= min_acc)
        and (test_acc >= min_acc)
    )

    return {
        "gate": "edge_imu_c99_gate",
        "benchmark": "edge_imu_c99",
        "candidate": candidate_path.name,
        "candidate_type": "python",
        "framework": "pure-numpy",
        "strategy": getattr(mod, "STRATEGY_NAME", candidate_path.stem),
        "verified_sha256": sha256_short,
        "passed": passed,
        "audit_issues": audit_issues,
        "deterministic": deterministic,
        "ubsan_pass": None,
        "split": split_meta,
        "metrics": {
            "val_accuracy": round(val_acc, 5),
            "val_ci95": wilson_ci_95(val_correct, len(y_val)),
            "test_accuracy": round(test_acc, 5),
            "test_ci95": wilson_ci_95(test_correct, len(y_test)),
            "val_test_gap": round(val_acc - test_acc, 5),
            "macro_f1": round(macro_f1, 5),
            "min_class_recall": min_rec,
            "per_class_recall": per_class_recall,
            "file_bytes": source_bytes,
            "latency_us_per_win": us_per_win,
        },
    }


def evaluate_candidate(
    candidate_path: Path,
    *,
    data_dir: Path | None = None,
    run_ubsan: bool = False,
    min_acc: float = 0.70,
) -> dict[str, Any]:
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Candidate file not found: {candidate_path}")
    _, _, X_val, y_val, X_test, y_test, split_meta = load_raw_uci_har_splits(data_dir=data_dir)
    suffix = candidate_path.suffix.lower()
    if suffix == ".c":
        return evaluate_c99_candidate(
            candidate_path, X_val, y_val, X_test, y_test,
            run_ubsan=run_ubsan, min_acc=min_acc, split_meta=split_meta,
        )
    if suffix == ".py":
        return evaluate_python_candidate(
            candidate_path, X_val, y_val, X_test, y_test,
            min_acc=min_acc, split_meta=split_meta,
        )
    raise ValueError(f"Unsupported candidate extension: {suffix} (expected .c or .py)")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Deterministic Compiler + UBSan + Subject-Disjoint Gate (edge_imu_c99)"
    )
    ap.add_argument("--candidate", type=Path, required=True, help="Path to .c or .py candidate")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root dataset directory (default: $CODEASMODEL_DATA_DIR or REPO_ROOT/data)",
    )
    ap.add_argument(
        "--ubsan",
        action="store_true",
        help="Compile and run UBSan+ASan harness on 64 real windows (for .c candidates)",
    )
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")
    ap.add_argument("--min-acc", type=float, default=0.70, help="Minimum val & test accuracy to pass")
    args = ap.parse_args()

    try:
        report = evaluate_candidate(
            args.candidate,
            data_dir=args.data_dir,
            run_ubsan=args.ubsan,
            min_acc=args.min_acc,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    out_str = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_str + "\n", encoding="utf-8")
    print(out_str)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
