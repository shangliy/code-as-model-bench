"""ML-1M Track A (Round 2): Non-Starving Mild-Recency Sparse EASE^R (142B core).

Fixes Round-1 aggressive recency forgetting by bounding temporal weight ratio to [1.0, 1.4],
preserving full long-term user profiles for multi-horizon chronological generalization.
"""
import numpy as np
from scipy import sparse

STRATEGY_NAME = "ML-1M Track-A (R2): Non-Starving Sparse EASE^R (142B core)"
CORE_CODE = 'from numpy import*\ndef ease(W):P=linalg.inv((W.T@W).toarray()+1100*eye(W.shape[1]));B=(-P/diag(P)).astype(float32);fill_diagonal(B,0);return B'
_REC_A = 0.4
_LAMBDA = 1100.0

def fit_scorer(train_arrays, n_users: int, n_items: int, item_genres: np.ndarray, item_year_norm: np.ndarray):
    u, i, r, ts = train_arrays
    u_min = np.full(n_users, np.iinfo(np.int64).max, dtype=np.int64)
    u_max = np.zeros(n_users, dtype=np.int64)
    np.minimum.at(u_min, u, ts); np.maximum.at(u_max, u, ts)
    rec = (ts - u_min[u]).astype(np.float64) / np.maximum(u_max[u] - u_min[u], 1)
    w = (1.0 + _REC_A * rec).astype(np.float32)
    W = sparse.csr_matrix((w, (u, i)), shape=(n_users, n_items))
    P = np.linalg.inv((W.T @ W).toarray().astype(np.float64) + _LAMBDA * np.eye(n_items))
    B = (-P / np.diag(P)[None, :]).astype(np.float32)
    np.fill_diagonal(B, 0.0)
    return lambda s, e: W[s:e] @ B
