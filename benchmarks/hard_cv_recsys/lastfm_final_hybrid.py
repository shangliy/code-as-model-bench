"""Standalone Pure-NumPy/SciPy-Sparse Code-as-Model Final Hybrid for Last.fm-2K Tri-Modal RecSys.
Fuses: (1) Unit-Normalized Log-Playcount Closed-Form EASE^R,
       (2) RP3beta 3-Step Bipartite Random Walk,
       (3) 1-Hop + 2-Hop Social Friend-Graph Propagation (user_friends.dat), and
       (4) Zero-Leakage Folksonomy Artist-Tag TF-IDF Cosine Prior.
"""
import numpy as np
from scipy import sparse

def _rz(A):
    return (A - A.mean(axis=1, keepdims=True)) / (A.std(axis=1, keepdims=True) + 1e-6)

def fit_scorer(X_log, A_friend, Tag_mat):
    X = X_log.tocsr().astype(np.float32)
    I = X.shape[1]
    un = np.sqrt(np.asarray(X.power(2).sum(axis=1)).ravel()) + 1e-8
    Xu = sparse.diags(1.0 / un) @ X

    # 1. Playcount-weighted Sparse EASE^R
    P = np.linalg.inv((Xu.T @ Xu).toarray().astype(np.float64) + 12.0 * np.eye(I))
    B_ease = (-P / np.diag(P)).astype(np.float32)
    np.fill_diagonal(B_ease, 0.0)

    # 2. RP3beta 3-step random walk
    du = np.asarray(X.sum(axis=1)).ravel() + 1e-8
    di = np.asarray(X.sum(axis=0)).ravel() + 1e-8
    W_rp3 = ((X @ sparse.diags(di ** -0.35)).T @ (sparse.diags(du ** -0.65) @ X)).tocsr()
    W_rp3.setdiag(0.0)
    W_rp3 = (W_rp3 @ sparse.diags(di ** -0.45)).tocsr()

    # 3. Social Friend Graph 1-hop + 2-hop personalized propagation
    fd = np.asarray(A_friend.sum(axis=1)).ravel() + 1.0
    F1 = sparse.diags(1.0 / fd) @ A_friend
    F_prop = (F1 @ Xu + 0.35 * (F1 @ (F1 @ Xu))).tocsr()

    # 4. Folksonomy Artist-Tag TF-IDF Cosine prior
    U_tag = Xu @ Tag_mat
    Tag_T = Tag_mat.T.tocsr()

    return lambda s, e: (
        0.45 * _rz(Xu[s:e] @ B_ease)
        + 0.35 * _rz((X[s:e] @ W_rp3).toarray())
        + 0.12 * _rz(F_prop[s:e].toarray())
        + 0.08 * _rz((U_tag[s:e] @ Tag_T).toarray())
    )
