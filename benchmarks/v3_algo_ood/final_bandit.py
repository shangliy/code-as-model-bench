"""Final Hybrid (auto_researcher): Discounted Sherman-Morrison D-LinUCB +
Page-Hinkley / EWMA Drift-Triggered Soft Covariance Inflation.

Fuses O(d^2) state-space stabilized exponential forgetting (zero matrix
inversions) with dual-timescale innovation-surprise monitoring:
1. High-retention exponential forgetting tracks smooth continuous geodesic drift.
2. Fast EWMA excess-surprise modulates forgetting & exploration continuously.
3. Page-Hinkley test on standardized Kalman innovations triggers immediate
   global soft covariance inflation upon abrupt regime shifts.
"""

from __future__ import annotations

import numpy as np


class BanditPolicy:
    """Discounted Sherman-Morrison D-LinUCB + Page-Hinkley/EWMA Soft Inflation."""

    def __init__(self, n_arms: int, dim: int) -> None:
        self.n_arms = int(n_arms)
        self.dim = int(dim)

        # Steady-state stabilized exponential forgetting (tuned strictly on dev stream)
        self.gamma_base = 0.9985
        self.rho_base = 0.99925
        self.p0 = 1.0 / self.dim
        self.obs_var = 0.0225
        self.alpha_base = 0.55

        # Dual-timescale surprise detector (EWMA + Page-Hinkley on z^2 = e^2 / s)
        self.ewma_beta = 0.07
        self.ph_delta = 0.50
        self.ph_thresh = 15.0
        self.cooldown_steps = 35
        self.soft_cov_eta = 0.96
        self.soft_theta_keep = 0.04

        self._diag = np.arange(self.dim)
        self.step = 0
        self.last_shift_step = -1000
        self.ph_stat = 0.0
        self.ewma_z2 = 1.0
        self.shift_count = 0

        self.theta = np.zeros((self.n_arms, self.dim), dtype=np.float64)
        self.P = np.zeros((self.n_arms, self.dim, self.dim), dtype=np.float64)
        self.P[:, self._diag, self._diag] = self.p0

    def _soft_inflate_all(self, eta: float, theta_keep: float) -> None:
        """Blend all arms' covariances toward prior p0*I and damp stale weights."""
        keep = 1.0 - eta
        self.P *= keep
        self.P[:, self._diag, self._diag] += eta * self.p0
        self.theta *= theta_keep

    def select_arm(self, x: np.ndarray) -> int:
        xv = np.asarray(x, dtype=np.float64)
        means = self.theta @ xv
        px = self.P @ xv
        variances = np.einsum("kd,d->k", px, xv)
        np.maximum(variances, 1e-12, out=variances)
        alpha = self.alpha_base * (1.0 + 0.15 * max(0.0, self.ewma_z2 - 1.15))
        ucb = means + alpha * np.sqrt(variances)
        return int(np.argmax(ucb))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self.step += 1
        xv = np.asarray(x, dtype=np.float64)
        a = int(arm)

        # Pre-update innovation statistics
        u = self.P[a] @ xv
        xpx = max(float(np.dot(xv, u)), 0.0)
        innov_var = self.obs_var + xpx
        err = float(reward) - float(np.dot(self.theta[a], xv))
        z2 = (err * err) / max(innov_var, 1e-9)
        z2_clip = min(z2, 16.0)

        # Fast EWMA of standardized innovation surprise
        self.ewma_z2 = (1.0 - self.ewma_beta) * self.ewma_z2 + self.ewma_beta * z2_clip

        # Page-Hinkley abrupt regime-shift trigger
        triggered = False
        if self.step - self.last_shift_step > self.cooldown_steps:
            self.ph_stat = max(0.0, self.ph_stat + (z2_clip - 1.0 - self.ph_delta))
            if self.ph_stat > self.ph_thresh:
                self._soft_inflate_all(self.soft_cov_eta, self.soft_theta_keep)
                self.ph_stat = 0.0
                self.ewma_z2 = 1.0
                self.last_shift_step = self.step
                self.shift_count += 1
                triggered = True
                u = self.P[a] @ xv
                innov_var = self.obs_var + max(float(np.dot(xv, u)), 0.0)
                err = float(reward) - float(np.dot(self.theta[a], xv))

        # Exact O(d^2) Sherman-Morrison measurement update (zero inversions)
        gain = u / innov_var
        self.theta[a] += gain * err
        self.P[a] -= np.outer(gain, u)
        self.P[a] = 0.5 * (self.P[a] + self.P[a].T)

        # Smooth continuous forgetting + surprise-modulated soft inflation
        if not triggered:
            excess = max(0.0, self.ewma_z2 - 1.25)
            extra_forget = min(0.015, 0.004 * excess)
            gamma = self.gamma_base - extra_forget
            rho = self.rho_base - 0.5 * extra_forget
            self.theta *= rho
            self.P *= gamma
            self.P[:, self._diag, self._diag] += (1.0 - gamma) * self.p0
            if z2 > 6.5 and (self.step - self.last_shift_step > 15):
                self.P[a, self._diag, self._diag] += 0.06 * self.p0
