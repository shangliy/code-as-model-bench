"""Standalone Pure-NumPy/SciPy-Sparse Code-as-Model Track A for Amazon Sequential Next-Item RecSys."""
import numpy as np
from scipy import sparse

# Core closed-form recency-weighted EASE^R (210B core formula)
def fit_scorer(seqs, n_users, n_items, lam=80.0, decay=0.65):
    rows, cols, wg, wq = [], [], [], []
    for u, ev in enumerate(seqs):
        L = len(ev)
        du = float(L) ** -0.25
        for pos, (it, rt) in enumerate(ev):
            rec = decay ** (L - 1 - pos)
            rows.append(u); cols.append(it)
            wg.append(du * (0.6 + 0.4 * rec))
            wq.append((0.25 + 0.75 * rec) * (0.85 + 0.05 * max(rt - 2.0, 0.0)))
    W = sparse.csr_matrix((wg, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)
    Q = sparse.csr_matrix((wq, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)
    P = np.linalg.inv((W.T @ W).toarray().astype(np.float64) + lam * np.eye(n_items))
    B = (-P / np.diag(P)).astype(np.float32)
    np.fill_diagonal(B, 0.0)
    return lambda s, e: Q[s:e] @ B
