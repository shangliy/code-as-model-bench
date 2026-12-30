"""Track A (ml_synth_analytic): Change-Point Residual-CUSUM Reset LinUCB.

Pure-NumPy O(d^2) Sherman-Morrison LinUCB with standardized innovation CUSUM
change-point resets and per-arm adaptive exploration scaling.
"""

from __future__ import annotations

import numpy as np


class BanditPolicy:
    """Residual-CUSUM reset LinUCB with per-arm adaptive exploration."""

    def __init__(self, n_arms: int, dim: int) -> None:
        self.n_arms = int(n_arms)
        self.dim = int(dim)
        self.lam = 0.25
        self.obs_var = 0.0225  # nominal noise variance (sigma^2 = 0.15^2)
        self.alpha = 0.55

        # CUSUM change-point parameters on standardized squared innovation z^2
        self.cusum_drift = 0.55
        self.cusum_thresh = 16.0
        self.cooldown_steps = 45
        self.arm_ewma_beta = 0.08

        self._eye = np.eye(self.dim, dtype=np.float64)
        self._diag = np.arange(self.dim)
        self.step = 0
        self.last_reset_step = -1000
        self.cusum_stat = 0.0
        self.reset_count = 0

        self.P = np.empty((self.n_arms, self.dim, self.dim), dtype=np.float64)
        self.theta = np.zeros((self.n_arms, self.dim), dtype=np.float64)
        self.arm_var_ewma = np.ones(self.n_arms, dtype=np.float64)
        self._reset_all(soft=False)

    def _reset_all(self, soft: bool = True) -> None:
        p0 = 1.0 / self.lam
        if not soft:
            self.P[:] = self._eye[None, :, :] * p0
            self.theta.fill(0.0)
            self.arm_var_ewma.fill(1.0)
        else:
            # Soft reset keeps tiny trace of continuity while strongly restoring prior covariance
            self.P[:] = 0.08 * self.P + 0.92 * (self._eye[None, :, :] * p0)
            self.theta *= 0.08
            self.arm_var_ewma[:] = 1.0
        self.cusum_stat = 0.0

    def select_arm(self, x: np.ndarray) -> int:
        xv = np.asarray(x, dtype=np.float64)
        means = self.theta @ xv
        px = self.P @ xv
        variances = np.einsum("kd,d->k", px, xv)
        np.maximum(variances, 1e-12, out=variances)
        # Per-arm adaptive exploration bonus scaled by residual surprise
        arm_scale = np.sqrt(np.clip(self.arm_var_ewma, 0.85, 2.5))
        ucb = means + (self.alpha * arm_scale) * np.sqrt(variances)
        return int(np.argmax(ucb))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self.step += 1
        xv = np.asarray(x, dtype=np.float64)
        a = int(arm)

        # Predict residual and innovation variance before update
        pred = float(np.dot(self.theta[a], xv))
        err = float(reward) - pred
        u = self.P[a] @ xv
        xpx = float(np.dot(xv, u))
        innov_var = self.obs_var + max(xpx, 0.0)
        z2 = (err * err) / max(innov_var, 1e-9)

        # Update per-arm residual variance EWMA
        self.arm_var_ewma[a] = (
            (1.0 - self.arm_ewma_beta) * self.arm_var_ewma[a]
            + self.arm_ewma_beta * min(z2, 12.0)
        )

        # Global CUSUM on excess standardized squared residual (E[z^2] ~= 1 under stationarity)
        if self.step - self.last_reset_step > self.cooldown_steps:
            self.cusum_stat = max(0.0, self.cusum_stat + (min(z2, 14.0) - 1.0 - self.cusum_drift))
            if self.cusum_stat > self.cusum_thresh:
                self._reset_all(soft=True)
                self.last_reset_step = self.step
                self.reset_count += 1
                # Recompute post-reset quantities for the current observation
                pred = float(np.dot(self.theta[a], xv))
                err = float(reward) - pred
                u = self.P[a] @ xv
                innov_var = self.obs_var + max(float(np.dot(xv, u)), 0.0)

        # Exact O(d^2) Sherman-Morrison update (zero matrix inversions)
        gain = u / innov_var
        self.theta[a] += gain * err
        self.P[a] -= np.outer(gain, u)
        # Symmetrize for long-horizon numerical stability
        self.P[a] = 0.5 * (self.P[a] + self.P[a].T)
