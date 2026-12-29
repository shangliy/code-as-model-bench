"""Track A (Round 2): Ultra-Compact User-Normalized Temporal EASE^R (160B core).

Fixes Round-1 heavy-user Gram dominance & stale-interaction dilution with a 2-line pure-NumPy
user-degree-normalized, recency-weighted closed-form Gram inverse (zero SGD!).
"""

import numpy as np

STRATEGY_NAME = "Track-A (R2): User-Normalized Temporal EASE^R (160B core)"

CORE_CODE = 'from numpy import*\ndef r(X,t):W=X/(X.sum(1,keepdims=1)+1e-8)**0.35*(1+1.5*t);P=linalg.inv(W.T@W+25.0*eye(W.shape[1]));B=-P/diag(P);fill_diagonal(B,0);return W@B'

_U_POW = 0.35
_REC_A = 1.5
_LAMBDA = 25.0


def fit_and_score(train_rows, n_users: int, n_items: int, item_genres: np.ndarray, item_year_norm: np.ndarray) -> np.ndarray:
    X = np.zeros((n_users, n_items), dtype=np.float64)
    X_ts = np.zeros((n_users, n_items), dtype=np.float64)
    u_max = np.zeros(n_users, dtype=np.float64)
    u_min = np.full(n_users, 1e18, dtype=np.float64)
    for u, i, r, ts in train_rows:
        X[u, i] = 1.0
        X_ts[u, i] = ts
        if ts > u_max[u]:
            u_max[u] = ts
        if ts < u_min[u]:
            u_min[u] = ts
    span = np.maximum(u_max - u_min, 1.0)[:, None]
    t = np.where(X > 0, (X_ts - u_min[:, None]) / span, 0.0)
    W = X / np.power(X.sum(axis=1, keepdims=True) + 1e-8, _U_POW) * (1.0 + _REC_A * t)
    P = np.linalg.inv(W.T @ W + _LAMBDA * np.eye(n_items))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return W @ B
