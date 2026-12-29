"""Standalone Pure-NumPy/SciPy-Sparse Code-as-Model Track A for Last.fm-2K (BM25-RP3beta Random Walk)."""
import numpy as np
from scipy import sparse

def fit_scorer(X_log, A_friend, Tag_mat, alpha=0.65, beta=0.45):
    # Row/col transition probabilities on log-playcount bipartite graph (zero matrix inversion!)
    X = X_log.tocsr().astype(np.float32)
    du = np.asarray(X.sum(axis=1)).ravel() + 1e-8
    di = np.asarray(X.sum(axis=0)).ravel() + 1e-8
    P_ui = sparse.diags(du ** -alpha) @ X
    P_iu = (X @ sparse.diags(di ** -(1.0 - alpha))).T.tocsr()
    W_rp3 = (P_iu @ P_ui).tocsr()
    W_rp3.setdiag(0.0)
    W_rp3 = (W_rp3 @ sparse.diags(di ** -beta)).tocsr()
    return lambda s, e: (X[s:e] @ W_rp3).toarray()
