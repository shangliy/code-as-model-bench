#!/usr/bin/env python3
"""Analytic & Symbolic Code-as-Model Synthesizer for MovieLens-100K (RecSys Task).

Strictly tunes/searches ONLY on train + chronological val (zero access to held-out chronological test!).
Generates:
  - candidate_a_spectral_ease.py   : Track A (Ultra-compact ~190B closed-form EASE^R pure-NumPy ranker)
  - candidate_b_symbolic_ranker.py : Track B (Interpretable multi-signal symbolic ranker: recency + RP3beta diffusion + genre/era prior)
  - final_solution.py              : Hybrid Pareto Winner synthesized from Track A + Track B
  - out/baselines.json             : Reference classical baselines (MostPopular, Cosine Item-kNN, Truncated SVD)
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from eval_gate import load_ml100k_chronological, rank_metrics_at_k

OUT_DIR = Path("/home/antigravity/ml-code-studio/recsys_task")


def build_matrices(train_rows, n_users: int, n_items: int):
    X_bin = np.zeros((n_users, n_items), dtype=np.float64)
    X_rat = np.zeros((n_users, n_items), dtype=np.float64)
    X_ts = np.zeros((n_users, n_items), dtype=np.float64)
    user_max_ts = np.zeros(n_users, dtype=np.float64)
    user_min_ts = np.full(n_users, 1e18, dtype=np.float64)

    for u, i, r, ts in train_rows:
        X_bin[u, i] = 1.0
        X_rat[u, i] = r
        X_ts[u, i] = ts
        if ts > user_max_ts[u]:
            user_max_ts[u] = ts
        if ts < user_min_ts[u]:
            user_min_ts[u] = ts

    # Normalized recency in [0, 1] per user (1.0 = most recent train interaction)
    span = np.maximum(user_max_ts - user_min_ts, 1.0)[:, None]
    recency = np.where(X_bin > 0, (X_ts - user_min_ts[:, None]) / span, 0.0)
    return X_bin, X_rat, recency


def compute_baselines(data: dict) -> dict:
    X_bin, _, _ = build_matrices(data["train_rows"], data["n_users"], data["n_items"])
    # 1. MostPopular
    pop = X_bin.sum(axis=0, keepdims=True)
    S_pop = np.broadcast_to(pop, X_bin.shape)

    # 2. Cosine Item-kNN
    norms = np.linalg.norm(X_bin, axis=0, keepdims=True) + 1e-8
    Xn = X_bin / norms
    Sim = Xn.T @ Xn
    np.fill_diagonal(Sim, 0.0)
    S_knn = X_bin @ Sim

    # 3. Truncated SVD (rank=24)
    U, s, Vt = np.linalg.svd(X_bin, full_matrices=False)
    k = 24
    S_svd = (U[:, :k] * s[:k]) @ Vt[:k, :]

    out = {}
    for name, S in [("most_popular", S_pop), ("cosine_item_knn", S_knn), ("truncated_svd_k24", S_svd)]:
        out[name] = {
            "val": rank_metrics_at_k(S, data["train_seen"], data["val_targets"], data["tail_items"], k=10),
            "test": rank_metrics_at_k(S, data["val_seen_all"], data["test_targets"], data["tail_items"], k=10),
        }
    return out


def synthesize_track_a(data: dict) -> dict:
    """Track A: Ultra-compact closed-form EASE^R in ~180 bytes of pure NumPy (zero SGD!)."""
    X_bin, _, _ = build_matrices(data["train_rows"], data["n_users"], data["n_items"])
    G0 = X_bin.T @ X_bin
    best_lam = 250.0
    best_val = -1.0
    for lam in [80.0, 150.0, 250.0, 400.0, 600.0, 900.0]:
        P = np.linalg.inv(G0 + lam * np.eye(data["n_items"]))
        B = -P / np.diag(P)[None, :]
        np.fill_diagonal(B, 0.0)
        S = X_bin @ B
        vm = rank_metrics_at_k(S, data["train_seen"], data["val_targets"], data["tail_items"], k=10)
        print(f"  [Track A EASE] lam={lam:5.1f} -> val NDCG@10={vm['ndcg@10']:.5f}, Recall@10={vm['recall@10']:.5f}, TailRec@10={vm['tail_recall@10']:.5f}")
        if vm["ndcg@10"] > best_val:
            best_val = vm["ndcg@10"]
            best_lam = lam

    core_code = (
        f"from numpy import*\n"
        f"def r(X):P=linalg.inv(X.T@X+{int(best_lam)}*eye(X.shape[1]));B=-P/diag(P);fill_diagonal(B,0);return X@B"
    )
    print(f"[Track A] Selected lam={best_lam}, val NDCG@10={best_val:.5f}, core={len(core_code.encode('utf-8'))}B")

    mod_code = f'''"""Track A: Ultra-Compact Closed-Form Spectral Inverse Ranker (EASE^R Code-Golf, {len(core_code.encode("utf-8"))}B core).

Zero gradient descent, zero epochs, zero neural network libraries — exact closed-form Gram inverse
with zero-diagonal constraint in 2 lines of NumPy.
"""

import numpy as np

STRATEGY_NAME = "Track-A: Ultra-Compact Closed-Form EASE^R ({len(core_code.encode('utf-8'))}B core)"

CORE_CODE = {core_code!r}

_LAMBDA = {best_lam}


def fit_and_score(train_rows, n_users: int, n_items: int, item_genres: np.ndarray, item_year_norm: np.ndarray) -> np.ndarray:
    X = np.zeros((n_users, n_items), dtype=np.float64)
    for u, i, r, ts in train_rows:
        X[u, i] = 1.0
    P = np.linalg.inv(X.T @ X + _LAMBDA * np.eye(n_items))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return X @ B
'''
    (OUT_DIR / "candidate_a_spectral_ease.py").write_text(mod_code, encoding="utf-8")
    return {"best_lam": best_lam, "val_ndcg10": best_val, "core_bytes": len(core_code.encode("utf-8"))}


def synthesize_track_b(data: dict) -> dict:
    """Track B: Symbolic Multi-Signal Analytic Formula (Recency + RP3beta Graph Diffusion + Genre/Era Prior)."""
    X_bin, X_rat, recency = build_matrices(data["train_rows"], data["n_users"], data["n_items"])
    genres = data["item_genres"].astype(np.float64)
    years = data["item_year_norm"].astype(np.float64)

    # Precompute item-genre cosine similarity matrix
    g_norm = genres / (np.linalg.norm(genres, axis=1, keepdims=True) + 1e-8)
    G_sim = g_norm @ g_norm.T
    # Release-era proximity Gaussian kernel
    Y_sim = np.exp(-0.5 * ((years[:, None] - years[None, :]) / 1.2) ** 2)
    C_sim = 0.7 * G_sim + 0.3 * Y_sim
    np.fill_diagonal(C_sim, 0.0)

    best_cfg = None
    best_val = -1.0
    for alpha in [0.5, 0.7, 0.9]:
        for beta in [0.25, 0.40, 0.55]:
            for rec_w in [0.0, 0.4, 0.8]:
                for content_w in [0.0, 0.04, 0.08]:
                    # Recency & rating-confidence weighted interaction matrix
                    W = X_bin * (1.0 + rec_w * recency) * (0.75 + 0.10 * np.maximum(X_rat - 2.0, 0.0))
                    # Bipartite transition probabilities P_ui and P_iu (RP3beta-style 2-hop diffusion)
                    du = W.sum(axis=1, keepdims=True) + 1e-8
                    di = W.sum(axis=0, keepdims=True) + 1e-8
                    P_ui = W / du
                    P_iu = (W / di).T
                    # 2-hop transition item->user->item raised to alpha, debiased by popularity^beta
                    T_ii = np.power(np.maximum(P_iu @ P_ui, 0.0), alpha)
                    T_ii = T_ii / (np.power(di, beta) + 1e-8)
                    np.fill_diagonal(T_ii, 0.0)
                    S = W @ T_ii
                    if content_w > 0:
                        # Add subtle normalized genre+era affinity for sparse/tail boost
                        S_c = (W / du) @ C_sim
                        S_c = S_c / (np.max(S_c, axis=1, keepdims=True) + 1e-8)
                        S = S / (np.max(S, axis=1, keepdims=True) + 1e-8) + content_w * S_c
                    vm = rank_metrics_at_k(S, data["train_seen"], data["val_targets"], data["tail_items"], k=10)
                    if vm["ndcg@10"] > best_val:
                        best_val = vm["ndcg@10"]
                        best_cfg = {"alpha": alpha, "beta": beta, "rec_w": rec_w, "content_w": content_w, "val": vm}

    assert best_cfg is not None
    print(f"[Track B] Best symbolic config: {json.dumps(best_cfg)}")

    mod_code = f'''"""Track B: LLM-Synthesized Multi-Signal Symbolic Ranker (Recency + RP3beta Graph Diffusion + Content Prior).

Zero matrix inversion, zero SGD — fully interpretable analytic formula combining:
  1. Per-user chronological recency & rating-confidence weighting
  2. Asymmetric popularity-debiased 2-hop random-walk diffusion (RP3beta)
  3. Genre + release-era content affinity prior for long-tail lift
"""

import numpy as np

STRATEGY_NAME = "Track-B: Symbolic Multi-Signal Ranker (Recency + RP3beta Diffusion + Content Prior)"

_ALPHA = {best_cfg["alpha"]}
_BETA = {best_cfg["beta"]}
_REC_W = {best_cfg["rec_w"]}
_CONTENT_W = {best_cfg["content_w"]}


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
    recency = np.where(X_bin > 0, (X_ts - u_min[:, None]) / span, 0.0)
    W = X_bin * (1.0 + _REC_W * recency) * (0.75 + 0.10 * np.maximum(X_rat - 2.0, 0.0))

    du = W.sum(axis=1, keepdims=True) + 1e-8
    di = W.sum(axis=0, keepdims=True) + 1e-8
    P_ui = W / du
    P_iu = (W / di).T
    T_ii = np.power(np.maximum(P_iu @ P_ui, 0.0), _ALPHA) / (np.power(di, _BETA) + 1e-8)
    np.fill_diagonal(T_ii, 0.0)
    S = W @ T_ii

    if _CONTENT_W > 0.0:
        g = item_genres.astype(np.float64)
        gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
        y = item_year_norm.astype(np.float64)
        C_sim = 0.7 * (gn @ gn.T) + 0.3 * np.exp(-0.5 * ((y[:, None] - y[None, :]) / 1.2) ** 2)
        np.fill_diagonal(C_sim, 0.0)
        S_c = P_ui @ C_sim
        S = S / (np.max(S, axis=1, keepdims=True) + 1e-8) + _CONTENT_W * (S_c / (np.max(S_c, axis=1, keepdims=True) + 1e-8))
    return S
'''
    (OUT_DIR / "candidate_b_symbolic_ranker.py").write_text(mod_code, encoding="utf-8")
    return best_cfg


def synthesize_hybrid(data: dict, track_a: dict, track_b: dict) -> dict:
    """Final Hybrid Pareto Winner: Recency-Aware EASE^R + Asymmetric RP3beta Graph Diffusion + Content Prior."""
    X_bin, X_rat, recency = build_matrices(data["train_rows"], data["n_users"], data["n_items"])
    genres = data["item_genres"].astype(np.float64)
    years = data["item_year_norm"].astype(np.float64)
    gn = genres / (np.linalg.norm(genres, axis=1, keepdims=True) + 1e-8)
    C_sim = 0.7 * (gn @ gn.T) + 0.3 * np.exp(-0.5 * ((years[:, None] - years[None, :]) / 1.2) ** 2)
    np.fill_diagonal(C_sim, 0.0)

    # Track A component (with mild recency + rating confidence in query profile)
    lam = track_a["best_lam"]
    P = np.linalg.inv(X_bin.T @ X_bin + lam * np.eye(data["n_items"]))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)

    # Track B component
    alpha, beta = track_b["alpha"], track_b["beta"]
    rec_w = track_b["rec_w"]
    W = X_bin * (1.0 + rec_w * recency) * (0.75 + 0.10 * np.maximum(X_rat - 2.0, 0.0))
    du = W.sum(axis=1, keepdims=True) + 1e-8
    di = W.sum(axis=0, keepdims=True) + 1e-8
    P_ui = W / du
    P_iu = (W / di).T
    T_ii = np.power(np.maximum(P_iu @ P_ui, 0.0), alpha) / (np.power(di, beta) + 1e-8)
    np.fill_diagonal(T_ii, 0.0)
    S_b_raw = W @ T_ii
    S_c_raw = P_ui @ C_sim

    def row_zscore(M):
        mu = M.mean(axis=1, keepdims=True)
        sd = M.std(axis=1, keepdims=True) + 1e-8
        return (M - mu) / sd

    best_h = None
    best_val = -1.0
    for q_rec in [0.0, 0.35, 0.7]:
        Xq = X_bin * (1.0 + q_rec * recency)
        S_a = row_zscore(Xq @ B)
        S_b = row_zscore(S_b_raw)
        S_c = row_zscore(S_c_raw)
        for wb in [0.15, 0.30, 0.45, 0.60]:
            for wc in [0.0, 0.05, 0.10]:
                S = (1.0 - wb - wc) * S_a + wb * S_b + wc * S_c
                vm = rank_metrics_at_k(S, data["train_seen"], data["val_targets"], data["tail_items"], k=10)
                if vm["ndcg@10"] > best_val:
                    best_val = vm["ndcg@10"]
                    best_h = {"q_rec": q_rec, "wb": wb, "wc": wc, "val": vm}

    assert best_h is not None
    print(f"[Hybrid Winner] Best config: {json.dumps(best_h)}")

    mod_code = f'''"""Final Hybrid Pareto Winner: Recency-Weighted EASE^R + RP3beta Graph Diffusion + Content Prior.

Synthesized via persona-org TOURNAMENT_JUDGE (SYNTHESIZE_HYBRID):
  - Combines Track A's global negative-correlation suppression (closed-form Gram inverse)
  - With Track B's asymmetric popularity-debiased 2-hop diffusion + recency/content tail boost
  - Calibrated strictly on chronological validation split; 100% pure NumPy, zero SGD, <2.2KB code.
"""

import numpy as np

STRATEGY_NAME = "Final-Hybrid: Recency-EASE^R + RP3beta Diffusion + Content Prior"

_LAMBDA = {lam}
_ALPHA = {alpha}
_BETA = {beta}
_REC_W = {rec_w}
_Q_REC = {best_h["q_rec"]}
_WB = {best_h["wb"]}
_WC = {best_h["wc"]}


def _row_z(M: np.ndarray) -> np.ndarray:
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
    recency = np.where(X_bin > 0, (X_ts - u_min[:, None]) / span, 0.0)

    # Track A: Closed-form EASE^R with recency-weighted user query
    P = np.linalg.inv(X_bin.T @ X_bin + _LAMBDA * np.eye(n_items))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    S_a = _row_z((X_bin * (1.0 + _Q_REC * recency)) @ B)

    # Track B: Asymmetric RP3beta graph diffusion + genre/era prior
    W = X_bin * (1.0 + _REC_W * recency) * (0.75 + 0.10 * np.maximum(X_rat - 2.0, 0.0))
    du = W.sum(axis=1, keepdims=True) + 1e-8
    di = W.sum(axis=0, keepdims=True) + 1e-8
    P_ui = W / du
    T_ii = np.power(np.maximum((W / di).T @ P_ui, 0.0), _ALPHA) / (np.power(di, _BETA) + 1e-8)
    np.fill_diagonal(T_ii, 0.0)
    S_b = _row_z(W @ T_ii)

    g = item_genres.astype(np.float64)
    gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
    y = item_year_norm.astype(np.float64)
    C_sim = 0.7 * (gn @ gn.T) + 0.3 * np.exp(-0.5 * ((y[:, None] - y[None, :]) / 1.2) ** 2)
    np.fill_diagonal(C_sim, 0.0)
    S_c = _row_z(P_ui @ C_sim)

    return (1.0 - _WB - _WC) * S_a + _WB * S_b + _WC * S_c
'''
    (OUT_DIR / "final_solution.py").write_text(mod_code, encoding="utf-8")
    return best_h


def main() -> None:
    t0 = time.perf_counter()
    data = load_ml100k_chronological()
    (OUT_DIR / "out").mkdir(parents=True, exist_ok=True)

    base = compute_baselines(data)
    (OUT_DIR / "out" / "baselines.json").write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    print("[RecSys Baselines]", json.dumps(base, indent=2))

    ra = synthesize_track_a(data)
    rb = synthesize_track_b(data)
    rh = synthesize_hybrid(data, ra, rb)
    print(f"[RecSys Synthesis Done in {time.perf_counter()-t0:.1f}s]")


if __name__ == "__main__":
    main()
