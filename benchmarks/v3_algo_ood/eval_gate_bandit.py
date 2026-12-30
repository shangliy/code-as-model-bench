#!/usr/bin/env python3
"""Deterministic Causal Evaluation Gate for Benchmark #16: bandit_drift.

Non-Stationary Contextual Bandit with 3 abrupt regime shifts (t=2500, 5000, 7500)
plus continuous geodesic drift within each regime.

Strict separation:
- Dev stream:  seed=101 (algorithm design & hyperparameter tuning)
- Test stream: seed=2026 (held-out final evaluation)
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

T_STEPS = 10_000
N_ARMS = 8
DIM = 12
NOISE_SIGMA = 0.15
SHIFT_STEPS = (2500, 5000, 7500)
DEV_SEED = 101
TEST_SEED = 2026

ALLOWED_IMPORTS = {"numpy", "math", "collections", "typing", "__future__"}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "breakpoint"}
FORBIDDEN_PATH_TOKENS = ("/" + "home/", "/" + "Users/", "ml-code-" + "studio")


def audit_ast_purity(py_path: Path) -> list[str]:
    """Verify standalone policy uses only pure NumPy + safe math stdlib, zero I/O."""
    errors: list[str] = []
    source = py_path.read_text(encoding="utf-8")
    for lineno, line in enumerate(source.splitlines(), start=1):
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok in line:
                errors.append(f"{py_path.name}:{lineno}: forbidden path token '{tok}'")

    tree = ast.parse(source, filename=py_path.name)
    has_policy_class = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "BanditPolicy":
            has_policy_class = True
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
    if not has_policy_class:
        errors.append(f"{py_path.name}: missing required class 'BanditPolicy'")
    return errors


def _random_orthogonal(rng: np.random.Generator, d: int) -> np.ndarray:
    mat = rng.standard_normal((d, d))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def _random_derangement(rng: np.random.Generator, k: int) -> np.ndarray:
    perm = np.arange(k)
    while True:
        cand = rng.permutation(k)
        if np.all(cand != perm):
            return cand


def generate_stream(
    seed: int,
    t_steps: int = T_STEPS,
    n_arms: int = N_ARMS,
    dim: int = DIM,
    noise_sigma: float = NOISE_SIGMA,
    shift_steps: tuple[int, ...] = SHIFT_STEPS,
) -> dict[str, np.ndarray]:
    """Generate deterministic non-stationary contextual bandit stream.

    Returns:
        contexts: (T, d) unit-norm context vectors
        expected_rewards: (T, K) noiseless expected rewards mu_{t, a}
        noise: (T,) Gaussian observation noise (sigma=0.15)
    """
    rng = np.random.default_rng(seed)

    # Normalized context stream on unit sphere S^{d-1}
    raw_x = rng.standard_normal((t_steps, dim))
    contexts = raw_x / np.linalg.norm(raw_x, axis=1, keepdims=True)
    noise = rng.normal(0.0, noise_sigma, size=t_steps)

    # Boundaries for piecewise regimes: [0, 2500), [2500, 5000), [5000, 7500), [7500, 10000)
    bounds = [0] + list(shift_steps) + [t_steps]
    n_regimes = len(bounds) - 1

    # Initial unit-norm arm parameter vectors
    theta_curr = rng.standard_normal((n_arms, dim))
    theta_curr /= np.linalg.norm(theta_curr, axis=1, keepdims=True)

    expected_rewards = np.empty((t_steps, n_arms), dtype=np.float64)
    n_planes = dim // 2

    for r_idx in range(n_regimes):
        t0, t1 = bounds[r_idx], bounds[r_idx + 1]
        seg_len = t1 - t0

        if r_idx > 0:
            # Abrupt regime shift: derangement permutation + orthogonal rotation + innovation
            perm = _random_derangement(rng, n_arms)
            q_rot = _random_orthogonal(rng, dim)
            fresh = rng.standard_normal((n_arms, dim))
            fresh /= np.linalg.norm(fresh, axis=1, keepdims=True)
            theta_curr = 0.65 * (theta_curr[perm] @ q_rot.T) + 0.35 * fresh
            theta_curr /= np.linalg.norm(theta_curr, axis=1, keepdims=True)

        # Continuous geodesic drift within regime via per-arm 2D plane rotations
        steps = np.arange(seg_len, dtype=np.float64)  # (seg_len,)
        x_seg = contexts[t0:t1]  # (seg_len, dim)

        next_theta = np.empty_like(theta_curr)
        for a in range(n_arms):
            u_basis = _random_orthogonal(rng, dim)
            # Project starting arm vector into orthogonal rotation basis
            coords0 = u_basis.T @ theta_curr[a]  # (dim,)
            # Angular velocities per 2D plane (~0.0005-0.0009 rad/step -> ~1.5 rad/regime)
            omegas = rng.uniform(0.0005, 0.0009, size=n_planes)
            signs = rng.choice([-1.0, 1.0], size=n_planes)
            omegas = omegas * signs

            angles = steps[:, None] * omegas[None, :]  # (seg_len, n_planes)
            cos_a = np.cos(angles)
            sin_a = np.sin(angles)

            rot_coords = np.empty((seg_len, dim), dtype=np.float64)
            c0 = coords0[0 : 2 * n_planes : 2]
            c1 = coords0[1 : 2 * n_planes : 2]
            rot_coords[:, 0 : 2 * n_planes : 2] = c0[None, :] * cos_a - c1[None, :] * sin_a
            rot_coords[:, 1 : 2 * n_planes : 2] = c0[None, :] * sin_a + c1[None, :] * cos_a
            if dim % 2 == 1:
                rot_coords[:, -1] = coords0[-1]

            theta_traj = rot_coords @ u_basis.T  # (seg_len, dim)
            expected_rewards[t0:t1, a] = np.einsum("td,td->t", x_seg, theta_traj)
            next_theta[a] = theta_traj[-1]

        theta_curr = next_theta

    return {
        "contexts": contexts,
        "expected_rewards": expected_rewards,
        "noise": noise,
    }


def estimate_state_ram_bytes(obj: Any) -> int:
    """Recursively measure in-memory state footprint of a policy instance."""
    seen: set[int] = set()

    def _walk(item: Any) -> int:
        oid = id(item)
        if oid in seen:
            return 0
        seen.add(oid)
        if isinstance(item, np.ndarray):
            return int(item.nbytes)
        if isinstance(item, (int, float, bool, np.number)):
            return sys.getsizeof(item)
        if isinstance(item, dict):
            total = sys.getsizeof(item)
            for k, v in item.items():
                total += _walk(k) + _walk(v)
            return total
        if isinstance(item, (list, tuple, set)):
            total = sys.getsizeof(item)
            for v in item:
                total += _walk(v)
            return total
        if hasattr(item, "__dict__"):
            return _walk(item.__dict__)
        if hasattr(item, "__slots__"):
            total = 0
            for slot in item.__slots__:
                if hasattr(item, slot):
                    total += _walk(getattr(item, slot))
            return total
        return sys.getsizeof(item)

    return _walk(obj)


def evaluate_policy_instance(
    policy: Any,
    stream: dict[str, np.ndarray],
    source_bytes: int = 0,
) -> dict[str, Any]:
    """Run strict causal step-by-step evaluation of a BanditPolicy instance."""
    contexts = stream["contexts"]
    exp_rewards = stream["expected_rewards"]
    noise = stream["noise"]
    t_steps, n_arms = exp_rewards.shape

    oracle_rewards = np.max(exp_rewards, axis=1)
    mean_rewards = np.mean(exp_rewards, axis=1)
    random_policy_regret = float(np.sum(oracle_rewards - mean_rewards))

    instant_regret = np.empty(t_steps, dtype=np.float64)
    t_start = time.perf_counter()
    for t in range(t_steps):
        x_t = contexts[t]
        arm = int(policy.select_arm(x_t))
        if arm < 0 or arm >= n_arms:
            raise ValueError(f"Invalid arm index {arm} at step {t}")
        mu_chosen = float(exp_rewards[t, arm])
        instant_regret[t] = float(oracle_rewards[t]) - mu_chosen
        obs_reward = mu_chosen + float(noise[t])
        policy.update(arm, x_t, obs_reward)
    elapsed_sec = time.perf_counter() - t_start

    cum_regret = float(np.sum(instant_regret))
    reward_efficiency = 1.0 - (cum_regret / random_policy_regret)
    bounds = [0] + list(SHIFT_STEPS) + [t_steps]
    regime_regrets = [
        round(float(np.sum(instant_regret[bounds[i] : bounds[i + 1]])), 2)
        for i in range(len(bounds) - 1)
    ]
    final_regime_regret = float(np.sum(instant_regret[SHIFT_STEPS[-1] :]))
    us_per_step = (elapsed_sec / t_steps) * 1e6
    state_ram_bytes = estimate_state_ram_bytes(policy)

    return {
        "reward_efficiency": round(float(reward_efficiency), 6),
        "cum_regret": round(cum_regret, 2),
        "final_regime_regret": round(final_regime_regret, 2),
        "regime_regrets": regime_regrets,
        "random_policy_regret": round(random_policy_regret, 2),
        "us_per_step": round(us_per_step, 2),
        "ms_per_1k_steps": round(us_per_step, 2),  # numerically identical: us/step == ms/1k steps
        "elapsed_sec": round(elapsed_sec, 4),
        "state_ram_bytes": int(state_ram_bytes),
        "source_bytes": int(source_bytes),
    }


def load_policy_class(py_path: Path):
    spec = importlib.util.spec_from_file_location(py_path.stem, str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "BanditPolicy"):
        raise AttributeError(f"{py_path.name} does not define BanditPolicy")
    return mod.BanditPolicy


def evaluate_candidate_file(
    py_path: Path,
    split: str = "test",
    check_purity: bool = True,
) -> dict[str, Any]:
    """Audit AST purity and evaluate a standalone BanditPolicy .py file."""
    if check_purity:
        errs = audit_ast_purity(py_path)
        if errs:
            raise ValueError("AST purity audit FAILED:\n" + "\n".join(errs))

    seed = DEV_SEED if split == "dev" else TEST_SEED
    stream = generate_stream(seed=seed)
    cls = load_policy_class(py_path)
    policy = cls(n_arms=N_ARMS, dim=DIM)
    result = evaluate_policy_instance(policy, stream, source_bytes=py_path.stat().st_size)
    result["candidate"] = py_path.name
    result["split"] = split
    result["seed"] = seed
    result["ast_clean"] = True
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal evaluation gate for bandit_drift (#16).")
    parser.add_argument("candidate", type=Path, help="Path to standalone BanditPolicy .py file")
    parser.add_argument("--split", choices=("dev", "test", "both"), default="both")
    parser.add_argument("--no-purity", action="store_true", help="Skip AST purity check")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.split in ("dev", "both"):
        out["dev"] = evaluate_candidate_file(args.candidate, split="dev", check_purity=not args.no_purity)
    if args.split in ("test", "both"):
        out["test"] = evaluate_candidate_file(args.candidate, split="test", check_purity=not args.no_purity)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
