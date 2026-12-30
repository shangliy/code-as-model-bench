"""Track B (ml_synth_compact): Discounted Sherman-Morrison O(d^2) D-LinUCB.

Pure-NumPy state-space stabilized exponential forgetting RLS / D-LinUCB with
zero matrix inversions per step and strictly bounded PSD covariance.
"""

from __future__ import annotations

import numpy as np


class BanditPolicy:
    """Discounted Sherman-Morrison O(d^2) RLS / D-LinUCB."""

    def __init__(self, n_arms: int, dim: int) -> None:
        self.n_arms = int(n_arms)
        self.dim = int(dim)

        # Stabilized exponential forgetting hyperparameters (tuned on dev stream)
        self.gamma = 0.9945
        self.rho = 0.9972
        self.p0 = 1.0 / self.dim  # prior per-coordinate variance for unit-norm theta
        self.obs_var = 0.0225     # nominal noise variance sigma^2 = 0.15^2
        self.alpha = 0.65

        self._diag = np.arange(self.dim)
        self._q_step = (1.0 - self.gamma) * self.p0
        self.theta = np.zeros((self.n_arms, self.dim), dtype=np.float64)
        self.P = np.zeros((self.n_arms, self.dim, self.dim), dtype=np.float64)
        self.P[:, self._diag, self._diag] = self.p0

    def select_arm(self, x: np.ndarray) -> int:
        xv = np.asarray(x, dtype=np.float64)
        means = self.theta @ xv
        px = self.P @ xv
        variances = np.einsum("kd,d->k", px, xv)
        np.maximum(variances, 1e-12, out=variances)
        ucb = means + self.alpha * np.sqrt(variances)
        return int(np.argmax(ucb))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        xv = np.asarray(x, dtype=np.float64)
        a = int(arm)

        # Exact O(d^2) Sherman-Morrison Kalman update on pulled arm (zero inversions)
        u = self.P[a] @ xv
        innov_var = self.obs_var + max(float(np.dot(xv, u)), 0.0)
        err = float(reward) - float(np.dot(self.theta[a], xv))
        gain = u / innov_var
        self.theta[a] += gain * err
        self.P[a] -= np.outer(gain, u)
        self.P[a] = 0.5 * (self.P[a] + self.P[a].T)

        # Stabilized exponential forgetting across all arms (strictly bounded PSD)
        self.theta *= self.rho
        self.P *= self.gamma
        self.P[:, self._diag, self._diag] += self._q_step
