"""Track B (Round 2): Symbolic Asymmetric Temporal Co-Occurrence + IUF + Genre/Era Prior.

Fixes Round-1 double-degree penalty. Zero matrix inversion, zero SGD — fully transparent
analytic scoring program combining Inverse User Frequency (IUF), asymmetric popularity exponents,
exponential user recency decay, rating confidence, and genre/era content prior.
"""

import numpy as np

STRATEGY_NAME = "Track-B (R2): Symbolic Asymmetric Temporal Co-Occurrence + IUF + Content Prior"

_IUF_P = 0.25
_P_LEFT = 0.65
_Q_RIGHT = 0.65
_Q_REC = 4.0
_CONTENT_W = 0.08


def fit_and_score(train_rows, n_users: int, n_items: int, item_genres: np.ndarray, item_year_norm: np.ndarray) -> np.ndarray:
    X_bin = np.zeros((n_users, n_items), dtype=np.float64)
    X_rat = np.zeros((n_users, n_items), dtype=np.float64)
    X_ts = np.zeros((n_users, n_items), dtype=np.float64)
    u_max = np.zeros(n_users, dtype=np.float64)
    u_min = np.full(n_users, 1e18, dtype=np.float64)
    for u, i, r, ts in train_rows:
        X_bin[u, i] = 1.0
        X_rat[u, i] = r
        X_ts[u, i] = ts
        if ts > u_max[u]:
            u_max[u] = ts
        if ts < u_min[u]:
            u_min[u] = ts

    span = np.maximum(u_max - u_min, 1.0)[:, None]
    rec_pos = np.where(X_bin > 0, (X_ts - u_min[:, None]) / span, 0.0)
    du = X_bin.sum(axis=1, keepdims=True) + 1e-8
    di = X_bin.sum(axis=0, keepdims=True) + 1e-8

    W_co = X_bin / np.power(du, _IUF_P)
    Sim = (W_co.T @ W_co) / (np.power(di.T, _P_LEFT) * np.power(di, _Q_RIGHT) + 1e-8)
    np.fill_diagonal(Sim, 0.0)
    Q = X_bin * np.exp(_Q_REC * (rec_pos - 1.0)) * (0.8 + 0.1 * np.maximum(X_rat - 2.0, 0.0))
    S = Q @ Sim

    if _CONTENT_W > 0.0:
        g = item_genres.astype(np.float64)
        gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
        y = item_year_norm.astype(np.float64)
        C_sim = 0.7 * (gn @ gn.T) + 0.3 * np.exp(-0.5 * ((y[:, None] - y[None, :]) / 1.2) ** 2)
        np.fill_diagonal(C_sim, 0.0)
        Sc = (Q / (Q.sum(axis=1, keepdims=True) + 1e-8)) @ C_sim
        S = S / (np.max(S, axis=1, keepdims=True) + 1e-8) + _CONTENT_W * (Sc / (np.max(Sc, axis=1, keepdims=True) + 1e-8))
    return S
