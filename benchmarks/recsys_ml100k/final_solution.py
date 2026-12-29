"""Final Hybrid RecSys Winner (Round 2): Temporal Normalized EASE^R + Asymmetric IUF Co-Occurrence + Content Prior.

Synthesized via persona-org TOURNAMENT_JUDGE (SYNTHESIZE_HYBRID):
  - Track A: User-normalized temporal closed-form EASE^R (global negative-correlation suppression)
  - Track B: Exponential-recency + IUF asymmetric co-occurrence (sharp local session transitions)
  - Content: Genre + release-era affinity prior (long-tail & cold-item lift)
  - Zero SGD, zero neural network libraries, <2.3KB self-contained pure NumPy!
"""

import numpy as np

STRATEGY_NAME = "Final-Hybrid (R2): Temporal-EASE^R + Asymmetric IUF Co-Occurrence + Content Prior"

_U_POW = 0.35
_REC_A = 1.5
_LAMBDA = 25.0
_IUF_P = 0.25
_P_LEFT = 0.65
_Q_RIGHT = 0.65
_Q_REC = 4.0
_WA = 0.2
_WB = 0.72
_WC = 0.08


def _rz(M: np.ndarray) -> np.ndarray:
    return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-8)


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
    Q = X_bin * np.exp(_Q_REC * (rec_pos - 1.0)) * (0.8 + 0.1 * np.maximum(X_rat - 2.0, 0.0))

    # Track A: User-normalized temporal closed-form EASE^R
    Wa = X_bin / np.power(du, _U_POW) * (1.0 + _REC_A * rec_pos)
    P = np.linalg.inv(Wa.T @ Wa + _LAMBDA * np.eye(n_items))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    Sa = _rz(Q @ B)

    # Track B: Asymmetric IUF co-occurrence
    W_co = X_bin / np.power(du, _IUF_P)
    Sim = (W_co.T @ W_co) / (np.power(di.T, _P_LEFT) * np.power(di, _Q_RIGHT) + 1e-8)
    np.fill_diagonal(Sim, 0.0)
    Sb = _rz(Q @ Sim)

    # Content prior: Genre + release-era affinity
    g = item_genres.astype(np.float64)
    gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
    y = item_year_norm.astype(np.float64)
    C_sim = 0.7 * (gn @ gn.T) + 0.3 * np.exp(-0.5 * ((y[:, None] - y[None, :]) / 1.2) ** 2)
    np.fill_diagonal(C_sim, 0.0)
    Sc = _rz((Q / (Q.sum(axis=1, keepdims=True) + 1e-8)) @ C_sim)

    return _WA * Sa + _WB * Sb + _WC * Sc
