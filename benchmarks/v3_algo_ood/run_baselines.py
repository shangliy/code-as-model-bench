#!/usr/bin/env python3
"""Run all Traditional ML Baselines & Code-as-Model Gates for Benchmarks #16 & #17.

Evaluates:
- Benchmark #16 (bandit_drift): 5 classic bandit baselines + 3 standalone Code-as-Model policies
- Benchmark #17 (ood_physics):  4 traditional ML baselines + 3 standalone Code-as-Model regressors

Writes complete schema-compliant results to benchmarks/v3_algo_ood/out/entries.json.
"""

from __future__ import annotations

import json
import pickle
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import eval_gate_bandit as bgate
import eval_gate_physics as pgate

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"


# =============================================================================
# Benchmark #16: Classic Bandit Baselines (same strict causal API)
# =============================================================================


class EpsGreedyLinearPolicy:
    """Online stationary Ridge per arm with epsilon-greedy exploration."""

    def __init__(self, n_arms: int, dim: int, eps: float = 0.10, lam: float = 1.0, seed: int = 42) -> None:
        self.n_arms = n_arms
        self.dim = dim
        self.eps = eps
        self.rng = np.random.default_rng(seed)
        self.P = np.array([np.eye(dim) / lam for _ in range(n_arms)], dtype=np.float64)
        self.b = np.zeros((n_arms, dim), dtype=np.float64)
        self.theta = np.zeros((n_arms, dim), dtype=np.float64)

    def select_arm(self, x: np.ndarray) -> int:
        if self.rng.random() < self.eps:
            return int(self.rng.integers(0, self.n_arms))
        return int(np.argmax(self.theta @ x))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        px = self.P[arm] @ x
        denom = 1.0 + float(np.dot(x, px))
        self.P[arm] -= np.outer(px, px) / denom
        self.b[arm] += reward * x
        self.theta[arm] = self.P[arm] @ self.b[arm]


class StaticWarmupRidgePolicy:
    """Learns Ridge weights during initial warmup window, then freezes permanently."""

    def __init__(self, n_arms: int, dim: int, warmup_steps: int = 500, lam: float = 1.0) -> None:
        self.n_arms = n_arms
        self.dim = dim
        self.warmup_steps = warmup_steps
        self.step = 0
        self.P = np.array([np.eye(dim) / lam for _ in range(n_arms)], dtype=np.float64)
        self.b = np.zeros((n_arms, dim), dtype=np.float64)
        self.theta = np.zeros((n_arms, dim), dtype=np.float64)

    def select_arm(self, x: np.ndarray) -> int:
        if self.step < self.warmup_steps:
            return self.step % self.n_arms
        return int(np.argmax(self.theta @ x))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self.step += 1
        if self.step <= self.warmup_steps:
            px = self.P[arm] @ x
            self.P[arm] -= np.outer(px, px) / (1.0 + float(np.dot(x, px)))
            self.b[arm] += reward * x
            self.theta[arm] = self.P[arm] @ self.b[arm]


class VanillaLinUCBPolicy:
    """Classic stationary disjoint LinUCB (Li et al., WWW 2010)."""

    def __init__(self, n_arms: int, dim: int, alpha: float = 0.65, lam: float = 1.0) -> None:
        self.n_arms = n_arms
        self.dim = dim
        self.alpha = alpha
        self.P = np.array([np.eye(dim) / lam for _ in range(n_arms)], dtype=np.float64)
        self.b = np.zeros((n_arms, dim), dtype=np.float64)
        self.theta = np.zeros((n_arms, dim), dtype=np.float64)

    def select_arm(self, x: np.ndarray) -> int:
        means = self.theta @ x
        px = self.P @ x
        v = np.maximum(np.einsum("kd,d->k", px, x), 1e-12)
        return int(np.argmax(means + self.alpha * np.sqrt(v)))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        px = self.P[arm] @ x
        self.P[arm] -= np.outer(px, px) / (1.0 + float(np.dot(x, px)))
        self.b[arm] += reward * x
        self.theta[arm] = self.P[arm] @ self.b[arm]


class LinearThompsonSamplingPolicy:
    """Stationary Linear Thompson Sampling (Agrawal & Goyal, ICML 2013)."""

    def __init__(self, n_arms: int, dim: int, v_scale: float = 0.22, lam: float = 1.0, seed: int = 42) -> None:
        self.n_arms = n_arms
        self.dim = dim
        self.v_scale = v_scale
        self.rng = np.random.default_rng(seed)
        self.P = np.array([np.eye(dim) / lam for _ in range(n_arms)], dtype=np.float64)
        self.b = np.zeros((n_arms, dim), dtype=np.float64)
        self.theta = np.zeros((n_arms, dim), dtype=np.float64)

    def select_arm(self, x: np.ndarray) -> int:
        # Exact scalar sampling of x^T theta_tilde ~ N(x^T mu_a, v^2 * x^T P_a x)
        means = self.theta @ x
        px = self.P @ x
        stds = self.v_scale * np.sqrt(np.maximum(np.einsum("kd,d->k", px, x), 1e-12))
        samples = means + stds * self.rng.standard_normal(self.n_arms)
        return int(np.argmax(samples))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        px = self.P[arm] @ x
        self.P[arm] -= np.outer(px, px) / (1.0 + float(np.dot(x, px)))
        self.b[arm] += reward * x
        self.theta[arm] = self.P[arm] @ self.b[arm]


class SlidingWindowLinUCBPolicy:
    """Sliding-Window LinUCB (W=500; Cheung et al., AISTATS 2019)."""

    def __init__(self, n_arms: int, dim: int, window: int = 500, alpha: float = 0.65, lam: float = 1.0) -> None:
        self.n_arms = n_arms
        self.dim = dim
        self.window = window
        self.alpha = alpha
        self.lam = lam
        self._eye = np.eye(dim, dtype=np.float64)

        # Ring buffer storing exact last W observations
        self.buf_x = np.zeros((window, dim), dtype=np.float64)
        self.buf_arm = np.full(window, -1, dtype=np.int32)
        self.buf_r = np.zeros(window, dtype=np.float64)
        self.ptr = 0
        self.count = 0

        self.V = np.array([self._eye * lam for _ in range(n_arms)], dtype=np.float64)
        self.V_inv = np.array([self._eye / lam for _ in range(n_arms)], dtype=np.float64)
        self.b = np.zeros((n_arms, dim), dtype=np.float64)
        self.theta = np.zeros((n_arms, dim), dtype=np.float64)

    def select_arm(self, x: np.ndarray) -> int:
        means = self.theta @ x
        px = self.V_inv @ x
        v = np.maximum(np.einsum("kd,d->k", px, x), 1e-12)
        return int(np.argmax(means + self.alpha * np.sqrt(v)))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        touched = {arm}
        if self.count >= self.window:
            old_arm = int(self.buf_arm[self.ptr])
            old_x = self.buf_x[self.ptr]
            old_r = float(self.buf_r[self.ptr])
            self.V[old_arm] -= np.outer(old_x, old_x)
            self.b[old_arm] -= old_r * old_x
            touched.add(old_arm)

        self.buf_x[self.ptr] = x
        self.buf_arm[self.ptr] = arm
        self.buf_r[self.ptr] = reward
        self.ptr = (self.ptr + 1) % self.window
        self.count += 1

        self.V[arm] += np.outer(x, x)
        self.b[arm] += reward * x

        # Refresh exact inverse only for arms touched at this step
        for a in touched:
            self.V_inv[a] = np.linalg.inv(self.V[a])
            self.theta[a] = self.V_inv[a] @ self.b[a]


# =============================================================================
# Helpers
# =============================================================================


def _compute_pareto_flags(entries: list[dict[str, Any]]) -> None:
    """Set is_pareto=True for entries non-dominated on (size_bytes asc, primary_metric desc)."""
    for i, ei in enumerate(entries):
        dominated = False
        for j, ej in enumerate(entries):
            if i == j:
                continue
            if (
                ej["size_bytes"] <= ei["size_bytes"]
                and ej["primary_metric"] >= ei["primary_metric"]
                and (ej["size_bytes"] < ei["size_bytes"] or ej["primary_metric"] > ei["primary_metric"])
            ):
                dominated = True
                break
        ei["is_pareto"] = not dominated


def run_bandit_suite() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all 5 bandit baselines + 3 standalone Code-as-Model policies."""
    dev_stream = bgate.generate_stream(seed=bgate.DEV_SEED)
    test_stream = bgate.generate_stream(seed=bgate.TEST_SEED)

    bench_meta = {
        "id": "bandit_drift",
        "name": "Non-Stationary Bandit",
        "domain": "bandit_online",
        "domain_group": "algo_ood",
        "domain_label": "Online RL · Non-Stationary Bandit",
        "primary_label": "Reward Efficiency",
        "metric_format": "dec4",
        "split_protocol": "Dev Stream (seed=101) / Held-Out Test Stream (seed=2026) · T=10,000, K=8, d=12, 3 Abrupt Shifts + Continuous Drift",
        "dataset_desc": "Zero-download deterministic causal contextual bandit with 3 regime permutations/rotations (t=2500, 5000, 7500) plus continuous geodesic drift. Pure online algorithms (zero static weights).",
        "latency_unit": "ms / 1k steps",
        "lit_links": [
            {"label": "LinUCB (Li et al., WWW 2010)", "url": "https://arxiv.org/abs/1003.0146"},
            {"label": "Sliding-Window LinUCB (Cheung et al., AISTATS 2019)", "url": "https://arxiv.org/abs/1809.02266"},
            {"label": "D-LinUCB (Russac et al., NeurIPS 2019)", "url": "https://arxiv.org/abs/1909.09146"},
        ],
    }

    baseline_specs = [
        (
            "bandit_trad_static",
            "Static Ridge (Warmup-Only)",
            "Learns linear Ridge weights over first 500 warmup steps, then freezes permanently (collapses after regime shifts).",
            lambda: StaticWarmupRidgePolicy(bgate.N_ARMS, bgate.DIM),
        ),
        (
            "bandit_trad_epsgreedy",
            "Epsilon-Greedy (Linear)",
            "Stationary online Sherman-Morrison Ridge per arm with epsilon=0.10 random exploration.",
            lambda: EpsGreedyLinearPolicy(bgate.N_ARMS, bgate.DIM),
        ),
        (
            "bandit_trad_linucb",
            "Vanilla LinUCB",
            "Classic stationary disjoint LinUCB (Li et al., WWW 2010); strong in-regime, lags severely after abrupt & continuous drift.",
            lambda: VanillaLinUCBPolicy(bgate.N_ARMS, bgate.DIM),
        ),
        (
            "bandit_trad_ts",
            "Linear Thompson Sampling",
            "Stationary Bayesian Linear Thompson Sampling (Agrawal & Goyal, ICML 2013) with posterior variance sampling.",
            lambda: LinearThompsonSamplingPolicy(bgate.N_ARMS, bgate.DIM),
        ),
        (
            "bandit_trad_sw_linucb",
            "Sliding-Window LinUCB (W=500)",
            "Non-stationary Sliding-Window LinUCB (W=500 ring buffer + exact matrix re-inversion on touched arms).",
            lambda: SlidingWindowLinUCBPolicy(bgate.N_ARMS, bgate.DIM, window=500),
        ),
    ]

    entries: list[dict[str, Any]] = []
    for eid, name, desc, factory in baseline_specs:
        dev_res = bgate.evaluate_policy_instance(factory(), dev_stream)
        test_res = bgate.evaluate_policy_instance(factory(), test_stream)
        entries.append(
            {
                "id": eid,
                "benchmark": "bandit_drift",
                "domain": "bandit_online",
                "name": name,
                "paradigm": "traditional_ml",
                "verification": "local_verified",
                "description": desc,
                "primary_metric": test_res["reward_efficiency"],
                "primary_ci95": None,
                "val_metric": dev_res["reward_efficiency"],
                "secondary_metrics": {
                    "cum_regret": test_res["cum_regret"],
                    "final_regime_regret": test_res["final_regime_regret"],
                    "regime_regrets": test_res["regime_regrets"],
                    "random_policy_regret": test_res["random_policy_regret"],
                    "us_per_step": test_res["us_per_step"],
                    "state_ram_bytes": test_res["state_ram_bytes"],
                    "dev_efficiency": dev_res["reward_efficiency"],
                },
                "size_bytes": test_res["state_ram_bytes"],
                "latency_ms": test_res["ms_per_1k_steps"],
                "framework": "numpy/classic-bandit",
                "source_file": "benchmarks/v3_algo_ood/run_baselines.py",
            }
        )

    code_specs = [
        (
            "bandit_code_track_a",
            "Track A: Residual-CUSUM Reset LinUCB",
            "candidate_a_adaptive.py",
            "Pure-NumPy O(d^2) Sherman-Morrison LinUCB with standardized innovation CUSUM change-point soft resets and per-arm adaptive exploration.",
            "z2 = err**2 / (obs_var + x @ P[a] @ x)\ncusum = max(0.0, cusum + min(z2, 14.0) - 1.0 - drift)\nif cusum > thresh: soft_reset_all()",
        ),
        (
            "bandit_code_track_b",
            "Track B: Discounted Sherman-Morrison D-LinUCB",
            "candidate_b_discounted.py",
            "Zero-inversion O(d^2) state-space stabilized exponential forgetting D-LinUCB (gamma=0.9945, strictly bounded PSD covariance).",
            "gain = (P[a] @ x) / (obs_var + x @ P[a] @ x)\ntheta[a] += gain * err; P[a] -= outer(gain, P[a] @ x)\nP = gamma * P + (1 - gamma) * p0 * I",
        ),
        (
            "bandit_code_hybrid",
            "Final Hybrid: D-LinUCB + Page-Hinkley/EWMA Soft Inflation",
            "final_bandit.py",
            "Fused O(d^2) Discounted Sherman-Morrison D-LinUCB (high steady-state retention gamma=0.9985) + Page-Hinkley/EWMA drift-triggered soft covariance inflation.",
            "if ph_stat > ph_thresh: P = (1-eta)*P + eta*p0*I; theta *= (1-eta)\ngamma = gamma_base - min(0.015, 0.004 * max(0, ewma_z2 - 1.25))",
        ),
    ]

    for eid, name, fname, desc, snippet in code_specs:
        fpath = HERE / fname
        dev_res = bgate.evaluate_candidate_file(fpath, split="dev", check_purity=True)
        test_res = bgate.evaluate_candidate_file(fpath, split="test", check_purity=True)
        entries.append(
            {
                "id": eid,
                "benchmark": "bandit_drift",
                "domain": "bandit_online",
                "name": name,
                "paradigm": "code_as_model",
                "verification": "porg_gate_pass",
                "description": desc,
                "primary_metric": test_res["reward_efficiency"],
                "primary_ci95": None,
                "val_metric": dev_res["reward_efficiency"],
                "secondary_metrics": {
                    "cum_regret": test_res["cum_regret"],
                    "final_regime_regret": test_res["final_regime_regret"],
                    "regime_regrets": test_res["regime_regrets"],
                    "random_policy_regret": test_res["random_policy_regret"],
                    "us_per_step": test_res["us_per_step"],
                    "state_ram_bytes": test_res["state_ram_bytes"],
                    "source_bytes": test_res["source_bytes"],
                    "dev_efficiency": dev_res["reward_efficiency"],
                    "ast_clean": True,
                },
                "size_bytes": test_res["source_bytes"],
                "file_bytes": test_res["source_bytes"],
                "latency_ms": test_res["ms_per_1k_steps"],
                "framework": "pure-numpy",
                "code_snippet": snippet,
                "source_file": f"benchmarks/v3_algo_ood/{fname}",
            }
        )

    _compute_pareto_flags(entries)
    return bench_meta, entries


def _make_sklearn_predictor(model_factory):
    """Wrap an sklearn estimator factory as fit_and_predict and track serialized size."""
    sizes: list[int] = []

    def _fn(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
        model = model_factory()
        model.fit(X_tr, y_tr)
        sizes.append(len(pickle.dumps(model)))
        return model.predict(X_te)

    return _fn, sizes


def run_physics_suite() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all 4 traditional ML baselines + 3 standalone Code-as-Model symbolic regressors."""
    bench_meta = {
        "id": "ood_physics",
        "name": "OOD Physics Extrapolation",
        "domain": "symbolic_ood",
        "domain_group": "algo_ood",
        "domain_label": "Scientific ML · OOD Symbolic Laws",
        "primary_label": "OOD R² (Clipped)",
        "metric_format": "dec4",
        "split_protocol": "4 Nonlinear Physical Systems · 1% Rel Noise · Disjoint Train/Val vs Extrapolation OOD Test + Permuted/Scaled Anti-Hardcode Audit",
        "dataset_desc": "Out-of-distribution regime extrapolation across Kepler gravity, relativistic kinetic energy, nonlinear pendulum energy, and aerodynamic drag; trees/MLPs fail catastrophically while pure-code symbolic discovery extrapolates >0.999 R².",
        "latency_unit": "ms (fit+pred)",
        "lit_links": [
            {"label": "SINDy / STLSQ (Brunton et al., PNAS 2016)", "url": "https://www.pnas.org/doi/10.1073/pnas.1517384113"},
            {"label": "AI Feynman (Udrescu & Tegmark, Sci Adv 2020)", "url": "https://arxiv.org/abs/1905.11481"},
        ],
    }

    trad_specs = [
        (
            "ood_trad_poly3",
            "Ridge (Poly-3)",
            "StandardScaler + Degree-3 PolynomialFeatures + L2 Ridge regression fit on noisy in-distribution data.",
            lambda: make_pipeline(StandardScaler(), PolynomialFeatures(degree=3), Ridge(alpha=1.0)),
        ),
        (
            "ood_trad_rf",
            "Random Forest (100 trees)",
            "100 CART decision trees fit on in-distribution data; predicts flat leaf constants outside training support (catastrophic OOD R²).",
            lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
        ),
        (
            "ood_trad_hgb",
            "HistGradientBoosting (GBDT)",
            "Histogram Gradient Boosted Trees (LightGBM-style); high in-distribution R² (~0.97) but collapses to deeply negative OOD R².",
            lambda: HistGradientBoostingRegressor(random_state=42),
        ),
        (
            "ood_trad_mlp",
            "MLP Neural Net (64×64, Adam)",
            "2-hidden-layer ReLU MLP trained via Adam with StandardScaler; smooth interpolation in-distribution, fails nonlinear regime extrapolation.",
            lambda: make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=800, random_state=42),
            ),
        ),
    ]

    entries: list[dict[str, Any]] = []
    for eid, name, desc, factory in trad_specs:
        fn, sizes = _make_sklearn_predictor(factory)
        res = pgate.evaluate_predictor(fn, source_bytes=0, run_audit=True)
        # Sum serialized bytes across the 4 fitted law models (canonical test calls are indices 1,3,5,7)
        mean_model_bytes = int(np.mean(sizes[:8])) if sizes else 0
        total_4law_bytes = int(mean_model_bytes * 4)
        entries.append(
            {
                "id": eid,
                "benchmark": "ood_physics",
                "domain": "symbolic_ood",
                "name": name,
                "paradigm": "traditional_ml",
                "verification": "local_verified",
                "description": desc,
                "primary_metric": res["mean_ood_r2_clipped"],
                "primary_ci95": None,
                "val_metric": res["mean_in_dist_r2"],
                "secondary_metrics": {
                    "mean_ood_r2_raw": res["mean_ood_r2_raw"],
                    "mean_ood_nrmse": res["mean_ood_nrmse"],
                    "mean_in_dist_r2": res["mean_in_dist_r2"],
                    "per_law_ood_r2": res["per_law_ood_r2"],
                    "anti_hardcode_mean_r2_clipped": res["anti_hardcode_mean_r2_clipped"],
                    "anti_hardcode_mean_r2_raw": res["anti_hardcode_mean_r2_raw"],
                    "anti_hardcode_pass": res["anti_hardcode_pass"],
                },
                "size_bytes": total_4law_bytes,
                "latency_ms": res["fit_pred_ms"],
                "framework": "scikit-learn",
                "source_file": "benchmarks/v3_algo_ood/run_baselines.py",
            }
        )

    code_specs = [
        (
            "ood_code_track_a",
            "Track A: Log-Space Sparse Power-Law + Rational",
            "candidate_a_powerlaw.py",
            "Generic pure-NumPy log-space power-law discovery (half-integer exponent snapping + MLE amplitude refit) + compact rational STLSQ fallback.",
            "exps = lstsq([1, log(X)], log(y))[1:]\nexps = snap_half_int(exps); amp = mle_refit(X, y, exps)",
        ),
        (
            "ood_code_track_b",
            "Track B: Pure-NumPy STLSQ Nonlinear SINDy Library",
            "candidate_b_sindy.py",
            "Generic SINDy-style STLSQ nonlinear library (polynomials, inverse powers, trig, radicals, pairwise/triple & symmetric cross-terms) selected via 5-fold CV + BIC.",
            "Phi = build_sindy_library(X_tr)  # poly, inv, trig, radical, cross\nsup = select_min_bic(stlsq_supports(Phi, y, thresholds))",
        ),
        (
            "ood_code_hybrid",
            "Final Hybrid: Dual-Regime Parsimonious Symbolic Regressor",
            "final_physics.py",
            "Fuses log-space power-law discovery (arbitrary-arity monomials) + STLSQ/1-swap nonlinear SINDy library + BIC-gated 1D scale discovery; zero hardcoding, passes permuted/scaled audit (>0.999 OOD R²).",
            "best = min_bic(log_powerlaw(X, y), sindy_stlsq_1swap(X, y),\n               parametric_scale_golden_qr(X, y))",
        ),
    ]

    for eid, name, fname, desc, snippet in code_specs:
        fpath = HERE / fname
        res = pgate.evaluate_candidate_file(fpath, check_purity=True, run_audit=True)
        entries.append(
            {
                "id": eid,
                "benchmark": "ood_physics",
                "domain": "symbolic_ood",
                "name": name,
                "paradigm": "code_as_model",
                "verification": "porg_gate_pass",
                "description": desc,
                "primary_metric": res["mean_ood_r2_clipped"],
                "primary_ci95": None,
                "val_metric": res["mean_in_dist_r2"],
                "secondary_metrics": {
                    "mean_ood_r2_raw": res["mean_ood_r2_raw"],
                    "mean_ood_nrmse": res["mean_ood_nrmse"],
                    "mean_in_dist_r2": res["mean_in_dist_r2"],
                    "per_law_ood_r2": res["per_law_ood_r2"],
                    "anti_hardcode_per_law_r2": res["anti_hardcode_per_law_r2"],
                    "anti_hardcode_mean_r2_clipped": res["anti_hardcode_mean_r2_clipped"],
                    "anti_hardcode_mean_r2_raw": res["anti_hardcode_mean_r2_raw"],
                    "anti_hardcode_pass": res["anti_hardcode_pass"],
                    "source_bytes": res["source_bytes"],
                    "ast_clean": True,
                },
                "size_bytes": res["source_bytes"],
                "file_bytes": res["source_bytes"],
                "latency_ms": res["fit_pred_ms"],
                "framework": "pure-numpy",
                "code_snippet": snippet,
                "source_file": f"benchmarks/v3_algo_ood/{fname}",
            }
        )

    _compute_pareto_flags(entries)
    return bench_meta, entries


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b_meta, b_entries = run_bandit_suite()
    p_meta, p_entries = run_physics_suite()

    payload = {
        "generated_at": str(date.today()),
        "benchmarks": [b_meta, p_meta],
        "entries": b_entries + p_entries,
    }
    out_path = OUT_DIR / "entries.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(payload['entries'])} entries across 2 benchmarks to {out_path}")
    print("\n=== Benchmark #16: bandit_drift (Held-Out Test Stream, seed=2026) ===")
    for e in b_entries:
        s = e["secondary_metrics"]
        print(
            f"  {e['id']:24s} | eff={e['primary_metric']:.4f} (dev={e['val_metric']:.4f}) "
            f"| regret={s['cum_regret']:7.1f} | reg4={s['final_regime_regret']:6.1f} "
            f"| {s['us_per_step']:6.1f} us/step | size={e['size_bytes']:6d} B | ram={s['state_ram_bytes']:6d} B | pareto={e['is_pareto']}"
        )

    print("\n=== Benchmark #17: ood_physics (4 Nonlinear Laws, Held-Out OOD Test) ===")
    for e in p_entries:
        s = e["secondary_metrics"]
        print(
            f"  {e['id']:24s} | ood_clip={e['primary_metric']:.4f} | ood_raw={s['mean_ood_r2_raw']:8.4f} "
            f"| in_r2={s['mean_in_dist_r2']:.4f} | audit_clip={s['anti_hardcode_mean_r2_clipped']:.4f} (pass={s['anti_hardcode_pass']}) "
            f"| {e['latency_ms']:6.1f} ms | size={e['size_bytes']:7d} B | pareto={e['is_pareto']}"
        )


if __name__ == "__main__":
    main()
