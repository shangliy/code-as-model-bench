#!/usr/bin/env python3
"""Deterministic OOD Regime-Boundary Gate for Benchmark #17: ood_physics.

4 nonlinear classical physics laws with 1% relative Gaussian measurement noise,
zero train/val vs OOD test domain overlap, AST purity audit, and randomized
column-permutation + column-scaling + unseen-coefficient anti-hardcoding audit.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

NOISE_REL = 0.01
CANONICAL_SEED = 2026
AUDIT_SEED = 7777

ALLOWED_IMPORTS = {"numpy", "math", "itertools", "typing", "__future__"}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "breakpoint"}
FORBIDDEN_PATH_TOKENS = ("/" + "home/", "/" + "Users/", "ml-code-" + "studio")


def audit_ast_purity(py_path: Path) -> list[str]:
    """Verify standalone regressor uses only pure NumPy + safe math stdlib, zero I/O."""
    errors: list[str] = []
    source = py_path.read_text(encoding="utf-8")
    for lineno, line in enumerate(source.splitlines(), start=1):
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok in line:
                errors.append(f"{py_path.name}:{lineno}: forbidden path token '{tok}'")

    tree = ast.parse(source, filename=py_path.name)
    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "fit_and_predict":
            has_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    errors.append(f"{py_path.name}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                errors.append(f"{py_path.name}: relative import not allowed")
            else:
                top = node.module.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    errors.append(f"{py_path.name}: forbidden import from '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                errors.append(f"{py_path.name}: forbidden builtin call '{node.func.id}'")
    if not has_fn:
        errors.append(f"{py_path.name}: missing required function 'fit_and_predict'")
    return errors


def _sample_box(rng: np.random.Generator, bounds: list[tuple[float, float]], n: int) -> np.ndarray:
    cols = [rng.uniform(lo, hi, size=n) for lo, hi in bounds]
    return np.column_stack(cols).astype(np.float64)


def _add_rel_noise(rng: np.random.Generator, y: np.ndarray, rel_sigma: float = NOISE_REL) -> np.ndarray:
    return y * (1.0 + rng.normal(0.0, rel_sigma, size=y.shape))


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if not np.all(np.isfinite(y_pred)):
        return -1e6
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if not np.all(np.isfinite(y_pred)):
        return 1e6
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    std = float(np.std(y_true))
    return rmse / max(std, 1e-12)


def generate_physics_suite(
    seed: int = CANONICAL_SEED,
    randomize_audit: bool = False,
) -> list[dict[str, Any]]:
    """Generate the 4 nonlinear physics systems with strict OOD regime boundaries.

    If randomize_audit=True, draws unseen random physical constants, randomly
    rescales input columns, and randomly permutes column order on every law.
    """
    rng = np.random.default_rng(seed)

    # Physical constants (canonical vs randomized unseen audit)
    if not randomize_audit:
        g_grav = 6.6743
        c_sq = 9.0
        k_kin = 0.5
        g_pend = 9.81
        k_drag = 0.5
    else:
        g_grav = float(rng.uniform(1.8, 11.5))
        c_sq = float(rng.uniform(2.5, 18.0))
        k_kin = float(rng.uniform(0.35, 1.45))
        g_pend = float(rng.uniform(4.5, 16.5))
        k_drag = float(rng.uniform(0.25, 2.25))

    specs = [
        {
            "name": "kepler_gravity",
            "n_train": 400,
            "n_val": 120,
            "n_test": 300,
            "train_bounds": [(1.0, 3.0), (1.0, 3.0), (1.5, 3.0)],
            "test_bounds": [(4.0, 7.0), (4.0, 7.0), (0.7, 1.2)],
            "fn": lambda X: g_grav * X[:, 0] * X[:, 1] / (X[:, 2] ** 2),
            "scale_bounds": [(0.5, 2.5), (0.5, 2.5), (0.5, 2.5)],
        },
        {
            "name": "relativistic_energy",
            "n_train": 450,
            "n_val": 120,
            "n_test": 300,
            "train_bounds": [(1.0, 3.0), (0.10, 0.50)],
            "test_bounds": [(3.5, 6.0), (0.65, 0.90)],
            "fn": lambda X: X[:, 0] * c_sq * (1.0 / np.sqrt(1.0 - X[:, 1] ** 2) - 1.0),
            "scale_bounds": [(0.5, 2.5), (0.75, 1.35)],
        },
        {
            "name": "pendulum_energy",
            "n_train": 500,
            "n_val": 120,
            "n_test": 300,
            "train_bounds": [(0.5, 2.0), (0.5, 1.5), (0.2, 1.5), (0.1, 1.0)],
            "test_bounds": [(2.5, 4.0), (2.0, 3.5), (2.5, 4.5), (1.4, 2.8)],
            "fn": lambda X: k_kin * X[:, 0] * (X[:, 1] ** 2) * (X[:, 2] ** 2)
            + X[:, 0] * g_pend * X[:, 1] * (1.0 - np.cos(X[:, 3])),
            "scale_bounds": [(0.5, 2.5), (0.5, 2.5), (0.5, 2.5), (0.75, 1.35)],
        },
        {
            "name": "aerodynamic_drag",
            "n_train": 400,
            "n_val": 120,
            "n_test": 300,
            "train_bounds": [(0.8, 1.3), (2.0, 10.0), (0.3, 0.7), (0.5, 2.0)],
            "test_bounds": [(1.4, 2.0), (18.0, 35.0), (0.8, 1.3), (3.0, 6.0)],
            "fn": lambda X: k_drag * X[:, 0] * (X[:, 1] ** 2) * X[:, 2] * X[:, 3],
            "scale_bounds": [(0.5, 2.5), (0.5, 2.5), (0.5, 2.5), (0.5, 2.5)],
        },
    ]

    datasets: list[dict[str, Any]] = []
    for sp in specs:
        x_tr = _sample_box(rng, sp["train_bounds"], sp["n_train"])
        x_va = _sample_box(rng, sp["train_bounds"], sp["n_val"])
        x_te = _sample_box(rng, sp["test_bounds"], sp["n_test"])

        y_tr_clean = sp["fn"](x_tr)
        y_va_clean = sp["fn"](x_va)
        y_te_clean = sp["fn"](x_te)

        y_tr = _add_rel_noise(rng, y_tr_clean, NOISE_REL)
        y_va = _add_rel_noise(rng, y_va_clean, NOISE_REL)
        y_te = _add_rel_noise(rng, y_te_clean, NOISE_REL)

        perm = np.arange(x_tr.shape[1])
        scales = np.ones(x_tr.shape[1], dtype=np.float64)
        if randomize_audit:
            scales = np.array([rng.uniform(lo, hi) for lo, hi in sp["scale_bounds"]], dtype=np.float64)
            perm = rng.permutation(x_tr.shape[1])
            x_tr = (x_tr * scales[None, :])[:, perm]
            x_va = (x_va * scales[None, :])[:, perm]
            x_te = (x_te * scales[None, :])[:, perm]

        datasets.append(
            {
                "name": sp["name"],
                "X_train": x_tr,
                "y_train": y_tr,
                "X_val": x_va,
                "y_val": y_va,
                "X_test": x_te,
                "y_test": y_te,
                "perm": perm.tolist(),
                "scales": [round(float(s), 4) for s in scales],
            }
        )
    return datasets


def evaluate_predictor(
    fit_and_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    source_bytes: int = 0,
    run_audit: bool = True,
) -> dict[str, Any]:
    """Evaluate a generic fit_and_predict(X_tr, y_tr, X_te) on all 4 OOD physics laws."""
    suite = generate_physics_suite(seed=CANONICAL_SEED, randomize_audit=False)

    per_law_ood_r2: dict[str, float] = {}
    per_law_ood_clipped: dict[str, float] = {}
    per_law_ood_nrmse: dict[str, float] = {}
    per_law_in_r2: dict[str, float] = {}

    total_ms = 0.0
    for ds in suite:
        # In-distribution validation score
        y_val_pred = np.asarray(
            fit_and_predict_fn(ds["X_train"].copy(), ds["y_train"].copy(), ds["X_val"].copy()),
            dtype=np.float64,
        ).ravel()
        in_r2 = _r2_score(ds["y_val"], y_val_pred)

        # Held-out OOD test score + timing
        t0 = time.perf_counter()
        y_te_pred = np.asarray(
            fit_and_predict_fn(ds["X_train"].copy(), ds["y_train"].copy(), ds["X_test"].copy()),
            dtype=np.float64,
        ).ravel()
        total_ms += (time.perf_counter() - t0) * 1000.0

        raw_r2 = _r2_score(ds["y_test"], y_te_pred)
        clip_r2 = max(0.0, min(1.0, raw_r2))
        nrmse = _nrmse(ds["y_test"], y_te_pred)

        name = ds["name"]
        per_law_ood_r2[name] = round(raw_r2, 6)
        per_law_ood_clipped[name] = round(clip_r2, 6)
        per_law_ood_nrmse[name] = round(nrmse, 6)
        per_law_in_r2[name] = round(in_r2, 6)

    mean_ood_clipped = float(np.mean(list(per_law_ood_clipped.values())))
    mean_ood_raw = float(np.mean(list(per_law_ood_r2.values())))
    mean_ood_nrmse = float(np.mean(list(per_law_ood_nrmse.values())))
    mean_in_r2 = float(np.mean(list(per_law_in_r2.values())))

    result: dict[str, Any] = {
        "mean_ood_r2_clipped": round(mean_ood_clipped, 6),
        "mean_ood_r2_raw": round(mean_ood_raw, 6),
        "mean_ood_nrmse": round(mean_ood_nrmse, 6),
        "mean_in_dist_r2": round(mean_in_r2, 6),
        "per_law_ood_r2": per_law_ood_r2,
        "per_law_in_dist_r2": per_law_in_r2,
        "per_law_ood_nrmse": per_law_ood_nrmse,
        "fit_pred_ms": round(total_ms, 2),
        "source_bytes": int(source_bytes),
    }

    if run_audit:
        audit_suite = generate_physics_suite(seed=AUDIT_SEED, randomize_audit=True)
        audit_r2: dict[str, float] = {}
        audit_clipped: dict[str, float] = {}
        for ds in audit_suite:
            y_pred = np.asarray(
                fit_and_predict_fn(ds["X_train"].copy(), ds["y_train"].copy(), ds["X_test"].copy()),
                dtype=np.float64,
            ).ravel()
            r2 = _r2_score(ds["y_test"], y_pred)
            audit_r2[ds["name"]] = round(r2, 6)
            audit_clipped[ds["name"]] = round(max(0.0, min(1.0, r2)), 6)
        audit_mean_clipped = float(np.mean(list(audit_clipped.values())))
        result["anti_hardcode_per_law_r2"] = audit_r2
        result["anti_hardcode_mean_r2_clipped"] = round(audit_mean_clipped, 6)
        result["anti_hardcode_mean_r2_raw"] = round(float(np.mean(list(audit_r2.values()))), 6)
        # Anti-hardcoding check passes if performance doesn't collapse under random perm/scale/coeffs
        result["anti_hardcode_pass"] = bool(
            audit_mean_clipped >= max(0.0, mean_ood_clipped - 0.12)
        )

    return result


def load_fit_and_predict(py_path: Path):
    spec = importlib.util.spec_from_file_location(py_path.stem, str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "fit_and_predict"):
        raise AttributeError(f"{py_path.name} does not define fit_and_predict")
    return mod.fit_and_predict


def evaluate_candidate_file(
    py_path: Path,
    check_purity: bool = True,
    run_audit: bool = True,
) -> dict[str, Any]:
    if check_purity:
        errs = audit_ast_purity(py_path)
        if errs:
            raise ValueError("AST purity audit FAILED:\n" + "\n".join(errs))

    fn = load_fit_and_predict(py_path)
    res = evaluate_predictor(fn, source_bytes=py_path.stat().st_size, run_audit=run_audit)
    res["candidate"] = py_path.name
    res["ast_clean"] = True
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="OOD evaluation gate for ood_physics (#17).")
    parser.add_argument("candidate", type=Path, help="Path to standalone fit_and_predict .py file")
    parser.add_argument("--no-purity", action="store_true", help="Skip AST purity check")
    parser.add_argument("--no-audit", action="store_true", help="Skip randomized anti-hardcoding audit")
    args = parser.parse_args()

    res = evaluate_candidate_file(
        args.candidate,
        check_purity=not args.no_purity,
        run_audit=not args.no_audit,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
