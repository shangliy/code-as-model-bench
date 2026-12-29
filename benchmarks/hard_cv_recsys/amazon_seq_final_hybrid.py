"""Standalone Pure-NumPy/SciPy-Sparse Code-as-Model Final Hybrid for Amazon Sequential Next-Item RecSys.
Fuses: (1) Multi-Order Directed Sequential Transition Graph (lags 1..3),
       (2) Recency-Weighted Closed-Form Sparse EASE^R, and
       (3) Asymmetric IUF Co-Occurrence via Row-ZScore Calibration.
"""
import numpy as np
from scipy import sparse

def _rz(A):
    return (A - A.mean(axis=1, keepdims=True)) / (A.std(axis=1, keepdims=True) + 1e-6)

def fit_scorer(seqs, n_users, n_items):
    tr_r, tr_c, tr_v = [], [], []
    for ev in seqs:
        L = len(ev)
        for t in range(L):
            src = ev[t][0]
            for lag, wl in ((1, 1.0), (2, 0.50), (3, 0.25)):
                if t + lag < L:
                    tr_r.append(src); tr_c.append(ev[t + lag][0]); tr_v.append(wl)
    T = sparse.csr_matrix((tr_v, (tr_r, tr_c)), shape=(n_items, n_items), dtype=np.float32)
    d_out = np.asarray(T.sum(axis=1)).ravel() + 2.0
    d_in = np.asarray(T.sum(axis=0)).ravel() + 2.0
    T_norm = (sparse.diags(d_out ** -0.55) @ T @ sparse.diags(d_in ** -0.45)).tocsr()

    qr, qc, qv = [], [], []
    for u, ev in enumerate(seqs):
        L = len(ev)
        for step, ws in ((1, 1.0), (2, 0.55), (3, 0.30), (4, 0.15)):
            if L >= step:
                qr.append(u); qc.append(ev[-step][0]); qv.append(ws)
    Q_seq = sparse.csr_matrix((qv, (qr, qc)), shape=(n_users, n_items), dtype=np.float32)

    rows, cols, wg, wq, wi = [], [], [], [], []
    for u, ev in enumerate(seqs):
        L = len(ev)
        du = float(L) ** -0.25
        for pos, (it, rt) in enumerate(ev):
            rec = 0.65 ** (L - 1 - pos)
            rows.append(u); cols.append(it)
            wg.append(du * (0.65 + 0.35 * rec))
            wq.append((0.20 + 0.80 * rec) * (0.85 + 0.05 * max(rt - 2.0, 0.0)))
            wi.append(du)
    W = sparse.csr_matrix((wg, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)
    Q = sparse.csr_matrix((wq, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)
    Wi = sparse.csr_matrix((wi, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)

    P = np.linalg.inv((W.T @ W).toarray().astype(np.float64) + 60.0 * np.eye(n_items))
    B_ease = (-P / np.diag(P)).astype(np.float32)
    np.fill_diagonal(B_ease, 0.0)

    di = np.asarray(Wi.power(2).sum(axis=0)).ravel() + 1.0
    Sim_iuf = ((Wi.T @ Wi).toarray() / np.outer(di ** 0.55, di ** 0.55)).astype(np.float32)
    np.fill_diagonal(Sim_iuf, 0.0)

    return lambda s, e: (
        0.50 * _rz((Q_seq[s:e] @ T_norm).toarray())
        + 0.35 * _rz(Q[s:e] @ B_ease)
        + 0.15 * _rz(Q[s:e] @ Sim_iuf)
    )
