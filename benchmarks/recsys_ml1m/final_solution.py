"""ML-1M Final Hybrid Pareto Winner (Round 2): Non-Starving Sparse EASE^R + Mild-IUF Co-Occurrence + Content Prior.

Enforces bounded non-starving recency [1.0, 1.5] so both near-horizon (val) and far-horizon (test)
chronological splits benefit from full long-term user profiles + global EASE^R negative-correlation suppression.
"""
import numpy as np
from scipy import sparse

STRATEGY_NAME = "ML-1M Final-Hybrid (R2): Non-Starving Sparse EASE^R + Mild-IUF + Content Prior"
_LAMBDA = 1100.0
_WA = 0.55
_WB = 0.42
_WC = 0.03

def _rz(M: np.ndarray) -> np.ndarray:
    return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-8)

def fit_scorer(train_arrays, n_users: int, n_items: int, item_genres: np.ndarray, item_year_norm: np.ndarray):
    u, i, r, ts = train_arrays
    u_min = np.full(n_users, np.iinfo(np.int64).max, dtype=np.int64)
    u_max = np.zeros(n_users, dtype=np.int64)
    np.minimum.at(u_min, u, ts); np.maximum.at(u_max, u, ts)
    rec = (ts - u_min[u]).astype(np.float64) / np.maximum(u_max[u] - u_min[u], 1)
    du = np.bincount(u, minlength=n_users).astype(np.float64) + 1e-8
    di = np.bincount(i, minlength=n_items).astype(np.float64) + 1e-8

    Wa = sparse.csr_matrix(((1.0 + 0.4 * rec).astype(np.float32), (u, i)), shape=(n_users, n_items))
    P = np.linalg.inv((Wa.T @ Wa).toarray().astype(np.float64) + _LAMBDA * np.eye(n_items))
    B = (-P / np.diag(P)[None, :]).astype(np.float32)
    np.fill_diagonal(B, 0.0)

    W_co = sparse.csr_matrix(((1.0 / np.power(du[u], 0.20)).astype(np.float32), (u, i)), shape=(n_users, n_items))
    Sim = (W_co.T @ W_co).toarray().astype(np.float32)
    Sim /= (np.power(di[:, None], 0.50) * np.power(di[None, :], 0.50) + 1e-8).astype(np.float32)
    np.fill_diagonal(Sim, 0.0)

    q_vals = ((1.0 + 0.5 * rec) * (0.8 + 0.1 * np.maximum(r - 2.0, 0.0))).astype(np.float32)
    Q = sparse.csr_matrix((q_vals, (u, i)), shape=(n_users, n_items))
    Qn = Q.multiply((1.0 / (np.asarray(Q.sum(axis=1)).ravel() + 1e-8))[:, None]).tocsr()

    g = item_genres.astype(np.float32)
    gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
    y = item_year_norm.astype(np.float32)
    C_sim = (0.7 * (gn @ gn.T) + 0.3 * np.exp(-0.5 * ((y[:, None] - y[None, :]) / 1.2) ** 2)).astype(np.float32)
    np.fill_diagonal(C_sim, 0.0)

    return lambda s, e: _WA * _rz(Q[s:e] @ B) + _WB * _rz(Q[s:e] @ Sim) + _WC * _rz(Qn[s:e] @ C_sim)
