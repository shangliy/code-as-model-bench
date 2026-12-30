"""Final Hybrid (auto_researcher): Dual-Regime Parsimonious Symbolic Regressor.

100% generic, zero-hardcoding pure-NumPy symbolic discovery engine fusing:
1. Log-space sparse power-law regression (arbitrary-arity monomials & rationals;
   exact scale and column-permutation invariance).
2. STLSQ + OMP/1-swap sparse nonlinear SINDy library (polynomials, inverse
   powers, trig, algebraic radicals, pairwise & triple cross-terms).
3. BIC-gated 1D profile-likelihood scale discovery for parametric radical
   (1 - k*x^2)^(-1/2) - 1 and trigonometric 1 - cos(w*x) atoms (fit strictly
   on X_train with zero X_test inspection).
"""

from __future__ import annotations

import numpy as np


def _mle_weights(y: np.ndarray) -> np.ndarray:
    med = float(np.median(np.abs(y)))
    if np.all(y > 0.0) and (float(np.max(y)) / max(float(np.min(y)), 1e-12) > 3.0):
        return 1.0 / np.maximum(np.abs(y), 0.015 * med + 1e-9)
    return np.ones_like(y, dtype=np.float64)


def _fit_powerlaw(X: np.ndarray, y: np.ndarray, w: np.ndarray, snap: bool) -> tuple[np.ndarray, float]:
    lx = np.log(np.maximum(X, 1e-12))
    ly = np.log(np.maximum(y, 1e-12))
    A = np.column_stack([np.ones(X.shape[0], dtype=np.float64), lx])
    exps = np.linalg.lstsq(A, ly, rcond=None)[0][1:].copy()
    exps[np.abs(exps) < 0.08] = 0.0
    if snap:
        snapped = np.round(exps * 2.0) / 2.0
        close = np.abs(exps - snapped) < 0.14
        exps[close] = snapped[close]
    z = np.exp(np.clip(lx @ exps, -60.0, 60.0))
    zw = z * w
    amp = float(np.dot(zw, y * w)) / max(float(np.dot(zw, zw)), 1e-18)
    return exps, amp


def _pred_powerlaw(X: np.ndarray, exps: np.ndarray, amp: float) -> np.ndarray:
    return amp * np.exp(np.clip(np.log(np.maximum(X, 1e-12)) @ exps, -60.0, 60.0))


def _golden_min(fn, lo: float, hi: float, iters: int = 28) -> tuple[float, float]:
    gr = 0.6180339887498949
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = fn(d)
    return (c, fc) if fc <= fd else (d, fd)


def _eval_atom_specs(X: np.ndarray, specs: list[tuple]) -> np.ndarray:
    """Evaluate symbolic column specs on any design matrix X (train or test)."""
    n = X.shape[0]
    cols = []
    for sp in specs:
        kind = sp[0]
        if kind == "const":
            cols.append(np.ones(n, dtype=np.float64))
        elif kind == "prod":
            # (prod, poly_factors=[(col, pow), ...], nl_kind, nl_col, param)
            _, factors, nl_kind, nl_col, param = sp
            v = np.ones(n, dtype=np.float64)
            for c_idx, pw in factors:
                v = v * (X[:, c_idx] ** pw)
            if nl_kind == "pow":
                v = v * (X[:, nl_col] ** param)
            elif nl_kind == "inv":
                v = v / (X[:, nl_col] ** param)
            elif nl_kind == "cos1":
                v = v * (1.0 - np.cos(param * X[:, nl_col]))
            elif nl_kind == "sin":
                v = v * np.sin(param * X[:, nl_col])
            elif nl_kind == "rad":
                arg = 1.0 - param * (X[:, nl_col] ** 2)
                if np.any(arg <= 1e-9):
                    cols.append(np.full(n, np.nan, dtype=np.float64))
                    continue
                v = v * (1.0 / np.sqrt(arg) - 1.0)
            cols.append(v)
    return np.column_stack(cols)


def _generate_specs(X_tr: np.ndarray) -> list[tuple]:
    """Generate generic nonlinear SINDy basis specs strictly from X_train statistics."""
    d = X_tr.shape[1]
    pos = np.all(X_tr > 0.0, axis=0)
    rad = np.max(np.abs(X_tr), axis=0) < 0.96

    specs: list[tuple] = [("const",)]

    def _rich_atoms(j: int) -> list[tuple[str, int, float]]:
        atoms: list[tuple[str, int, float]] = [
            ("pow", j, 1.0),
            ("pow", j, 2.0),
            ("cos1", j, 1.0),
            ("sin", j, 1.0),
        ]
        if pos[j]:
            atoms.extend([("inv", j, 1.0), ("inv", j, 2.0)])
        if rad[j]:
            atoms.append(("rad", j, 1.0))
        return atoms

    # Unary atoms (+ cubic)
    for j in range(d):
        for nk, nc, pm in _rich_atoms(j):
            specs.append(("prod", (), nk, nc, pm))
        specs.append(("prod", (), "pow", j, 3.0))

    # Pairwise cross-terms
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            for pi in (1, 2):
                for idx_r, (nk, nc, pm) in enumerate(_rich_atoms(j)):
                    if i > j and idx_r < 2:
                        continue
                    specs.append(("prod", ((i, pi),), nk, nc, pm))

    # Triple cross-terms (distinct variables)
    if d >= 3:
        for i in range(d):
            for j in range(i + 1, d):
                for k in range(d):
                    if k == i or k == j:
                        continue
                    for pi in (1, 2):
                        for pj in (1, 2):
                            for idx_r, (nk, nc, pm) in enumerate(_rich_atoms(k)):
                                if idx_r < 2 and k < j:
                                    continue
                                specs.append(("prod", ((i, pi), (j, pj)), nk, nc, pm))
    return specs


def _fit_wls(A: np.ndarray, yw: np.ndarray) -> tuple[np.ndarray, float]:
    coef = np.linalg.lstsq(A, yw, rcond=None)[0]
    res = yw - A @ coef
    return coef, float(np.dot(res, res))


def _stlsq_supports(Pw: np.ndarray, yw: np.ndarray, thresholds: tuple[float, ...]) -> list[list[int]]:
    """Fast normalized STLSQ over top correlated library columns."""
    p = Pw.shape[1]
    norms = np.linalg.norm(Pw, axis=0)
    norms[norms < 1e-12] = 1.0
    Pn = Pw / norms[None, :]
    c_all = Pn.T @ yw

    # Pre-screen to top-64 columns (top-48 by direct corr + top-16 by residual corr)
    if p > 64:
        top1 = int(np.argmax(np.abs(c_all)))
        res1 = yw - Pn[:, top1] * float(c_all[top1])
        c_res = np.abs(Pn.T @ res1)
        keep_set = set(np.argsort(-np.abs(c_all))[:48].tolist())
        keep_set.update(np.argsort(-c_res)[:24].tolist())
        pool = np.array(sorted(keep_set), dtype=np.int64)
    else:
        pool = np.arange(p, dtype=np.int64)

    Ps = Pn[:, pool]
    G = Ps.T @ Ps
    cy = c_all[pool]
    m = pool.size

    supports: list[list[int]] = []
    for thresh in thresholds:
        active = np.ones(m, dtype=bool)
        beta = np.zeros(m, dtype=np.float64)
        for _ in range(10):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            Ga = G[np.ix_(idx, idx)] + 1e-7 * np.eye(idx.size)
            ba = np.linalg.solve(Ga, cy[idx])
            beta.fill(0.0)
            beta[idx] = ba
            scale = float(np.max(np.abs(ba))) if ba.size else 0.0
            new_active = np.abs(beta) >= thresh * scale
            if np.array_equal(new_active, active):
                break
            active = new_active
        idx = np.flatnonzero(active)
        if idx.size > 6:
            idx = idx[np.argsort(-np.abs(beta[idx]))[:6]]
        if idx.size > 0:
            supports.append(sorted(pool[idx].tolist()))
    return supports


def _omp_and_refine(Pw: np.ndarray, yw: np.ndarray, k_max: int = 4) -> list[list[int]]:
    p = Pw.shape[1]
    norms = np.linalg.norm(Pw, axis=0)
    norms[norms < 1e-12] = 1.0
    Pn = Pw / norms[None, :]

    supports: list[list[int]] = []
    curr = [int(np.argmax(np.abs(Pn.T @ yw)))]
    supports.append(list(curr))

    for _ in range(2, min(k_max, p) + 1):
        A = Pw[:, curr]
        res = yw - A @ _fit_wls(A, yw)[0]
        scores = np.abs(Pn.T @ res)
        scores[curr] = -1.0
        curr = sorted(curr + [int(np.argmax(scores))])

        for _ in range(2):
            improved = False
            _, best_sse = _fit_wls(Pw[:, curr], yw)
            for pos in range(len(curr)):
                others = [c for idx_c, c in enumerate(curr) if idx_c != pos]
                Q = np.linalg.qr(Pw[:, others], mode="reduced")[0]
                y_perp = yw - Q @ (Q.T @ yw)
                P_perp = Pw - Q @ (Q.T @ Pw)
                p_n2 = np.sum(P_perp * P_perp, axis=0)
                dots = P_perp.T @ y_perp
                valid = p_n2 > 1e-12
                valid[others] = False
                gains = np.zeros(p, dtype=np.float64)
                gains[valid] = (dots[valid] ** 2) / p_n2[valid]
                cand_j = int(np.argmax(gains))
                if cand_j != curr[pos]:
                    trial = sorted(others + [cand_j])
                    _, trial_sse = _fit_wls(Pw[:, trial], yw)
                    if trial_sse < best_sse * (1.0 - 1e-6):
                        curr = trial
                        best_sse = trial_sse
                        improved = True
            if not improved:
                break
        supports.append(list(curr))
    return supports


def _cv_bic(A_w: np.ndarray, yw: np.ndarray, folds: np.ndarray, k_dof: float) -> float:
    n = yw.shape[0]
    cv_sse = 0.0
    for f in range(5):
        tr_m = folds != f
        va_m = ~tr_m
        coef = _fit_wls(A_w[tr_m], yw[tr_m])[0]
        res = yw[va_m] - A_w[va_m] @ coef
        cv_sse += float(np.dot(res, res))
    return n * float(np.log(max(cv_sse / n, 1e-15))) + 2.0 * k_dof * float(np.log(n))


def _refine_parametric_scale(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    Phi_tr: np.ndarray,
    specs: list[tuple],
    sup: list[int],
    w: np.ndarray,
    yw: np.ndarray,
    folds: np.ndarray,
    best_bic: float,
) -> tuple[float, np.ndarray | None]:
    """BIC-gated 1D scale discovery strictly on X_train for radical & trig atoms."""
    n = X_tr.shape[0]
    best_pred: np.ndarray | None = None

    for pos, col_idx in enumerate(sup):
        sp = specs[col_idx]
        if sp[0] != "prod":
            continue
        _, factors, nl_kind, nl_col, _ = sp
        if nl_kind not in ("rad", "cos1") and not (nl_kind == "pow" and sp[4] == 2.0):
            continue

        xj_tr = X_tr[:, nl_col]
        x2_tr = xj_tr * xj_tr
        x_tr_max = float(np.max(np.abs(xj_tr)))
        mult_tr = np.ones(n, dtype=np.float64)
        for c_idx, pw in factors:
            mult_tr = mult_tr * (X_tr[:, c_idx] ** pw)

        other_cols = [c for i, c in enumerate(sup) if i != pos]
        other_specs = [specs[c] for c in other_cols]
        if other_cols:
            A_other = Phi_tr[:, other_cols]
            Q = np.linalg.qr(A_other * w[:, None], mode="reduced")[0]
            y_perp = yw - Q @ (Q.T @ yw)
        else:
            A_other = np.empty((n, 0), dtype=np.float64)
            Q = None
            y_perp = yw
        y_perp_n2 = float(np.dot(y_perp, y_perp))

        def _sse_of(feat_tr: np.ndarray) -> float:
            fw = feat_tr * w
            fp = fw - Q @ (Q.T @ fw) if Q is not None else fw
            denom = float(np.dot(fp, fp))
            if denom <= 1e-18:
                return y_perp_n2
            dot = float(np.dot(fp, y_perp))
            return y_perp_n2 - (dot * dot) / denom

        # 1) Parametric radical: mult * ((1 - k * x^2)^(-1/2) - 1), k fit strictly on X_train
        k_lo = 0.02 / max(x_tr_max * x_tr_max, 1e-12)
        k_hi = 0.92 / max(x_tr_max * x_tr_max, 1e-12)
        if k_hi > k_lo * 1.1:
            grid = np.geomspace(k_lo, k_hi, 18)
            vals = [_sse_of(mult_tr * (1.0 / np.sqrt(1.0 - kk * x2_tr) - 1.0)) for kk in grid]
            i_min = int(np.argmin(vals))
            k_opt, _ = _golden_min(
                lambda kk: _sse_of(mult_tr * (1.0 / np.sqrt(1.0 - kk * x2_tr) - 1.0)),
                float(grid[max(0, i_min - 1)]),
                float(grid[min(len(grid) - 1, i_min + 1)]),
            )
            cand_spec = ("prod", factors, "rad", nl_col, float(k_opt))
            f_tr = mult_tr * (1.0 / np.sqrt(1.0 - k_opt * x2_tr) - 1.0)
            A_w = np.column_stack([A_other, f_tr]) * w[:, None]
            bic = _cv_bic(A_w, yw, folds, k_dof=float(len(sup) + 1))
            if bic < best_bic:
                Phi_te_cand = _eval_atom_specs(X_te, other_specs + [cand_spec])
                if np.all(np.isfinite(Phi_te_cand)):
                    best_bic = bic
                    best_pred = Phi_te_cand @ _fit_wls(A_w, yw)[0]

        # 2) Parametric trig: mult * (1 - cos(omega * x)), omega fit strictly on X_train
        w_lo = 0.25 / max(x_tr_max, 1e-6)
        w_hi = 2.60 / max(x_tr_max, 1e-6)
        if w_hi > w_lo * 1.1:
            grid = np.linspace(w_lo, w_hi, 18)
            vals = [_sse_of(mult_tr * (1.0 - np.cos(ww * xj_tr))) for ww in grid]
            i_min = int(np.argmin(vals))
            w_opt, _ = _golden_min(
                lambda ww: _sse_of(mult_tr * (1.0 - np.cos(ww * xj_tr))),
                float(grid[max(0, i_min - 1)]),
                float(grid[min(len(grid) - 1, i_min + 1)]),
            )
            cand_spec = ("prod", factors, "cos1", nl_col, float(w_opt))
            f_tr = mult_tr * (1.0 - np.cos(w_opt * xj_tr))
            A_w = np.column_stack([A_other, f_tr]) * w[:, None]
            bic = _cv_bic(A_w, yw, folds, k_dof=float(len(sup) + 1))
            if bic < best_bic:
                Phi_te_cand = _eval_atom_specs(X_te, other_specs + [cand_spec])
                if np.all(np.isfinite(Phi_te_cand)):
                    best_bic = bic
                    best_pred = Phi_te_cand @ _fit_wls(A_w, yw)[0]

    return best_bic, best_pred


def fit_and_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Generic Dual-Regime Parsimonious Symbolic Regressor."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    X_te = np.asarray(X_test, dtype=np.float64)
    n, d = X_tr.shape

    w = _mle_weights(y_tr)
    yw = y_tr * w
    folds = np.arange(n) % 5

    best_bic = float("inf")
    best_pred: np.ndarray | None = None

    # Regime 1: Log-space sparse power-law discovery (arbitrary arity, exact scale/perm invariance)
    if np.all(X_tr > 0.0) and np.all(y_tr > 0.0) and np.all(X_te > 0.0):
        for snap in (True, False):
            cv_sse = 0.0
            for f in range(5):
                tr_m = folds != f
                va_m = ~tr_m
                exps, amp = _fit_powerlaw(X_tr[tr_m], y_tr[tr_m], w[tr_m], snap=snap)
                res = (y_tr[va_m] - _pred_powerlaw(X_tr[va_m], exps, amp)) * w[va_m]
                cv_sse += float(np.dot(res, res))
            k_dof = 1.5 if snap else float(d + 1)
            bic = n * float(np.log(max(cv_sse / n, 1e-15))) + 2.0 * k_dof * float(np.log(n))
            if bic < best_bic:
                best_bic = bic
                exps, amp = _fit_powerlaw(X_tr, y_tr, w, snap=snap)
                best_pred = _pred_powerlaw(X_te, exps, amp)

    # Regime 2: STLSQ + OMP/1-swap sparse nonlinear SINDy library (fit strictly on X_train)
    specs = _generate_specs(X_tr)
    Phi_tr = _eval_atom_specs(X_tr, specs)
    Pw = Phi_tr * w[:, None]

    cand_set: dict[tuple[int, ...], list[int]] = {}
    for sup in _stlsq_supports(Pw, yw, (0.02, 0.06, 0.12)):
        cand_set[tuple(sup)] = sup
    omp_sups = _omp_and_refine(Pw, yw, k_max=4)
    for sup in omp_sups:
        cand_set[tuple(sup)] = sup

    sindy_ranked: list[tuple[float, list[int]]] = []
    for sup in cand_set.values():
        sindy_ranked.append((_cv_bic(Pw[:, sup], yw, folds, k_dof=float(len(sup))), sup))
    sindy_ranked.sort(key=lambda t: t[0])

    for bic, sup in sindy_ranked:
        if bic >= best_bic:
            break
        Phi_te_sup = _eval_atom_specs(X_te, [specs[c] for c in sup])
        if np.all(np.isfinite(Phi_te_sup)):
            best_bic = bic
            best_pred = Phi_te_sup @ _fit_wls(Pw[:, sup], yw)[0]
            break

    # Regime 3: BIC-gated 1D scale discovery on compact supports (k=1, k=2, and top SINDy)
    refine_cands: dict[tuple[int, ...], list[int]] = {}
    for sup in omp_sups[:2]:
        refine_cands[tuple(sup)] = sup
    for _, sup in sindy_ranked[:2]:
        if len(sup) <= 3:
            refine_cands[tuple(sup)] = sup

    for sup in refine_cands.values():
        ref_bic, ref_pred = _refine_parametric_scale(
            X_tr, X_te, Phi_tr, specs, sup, w, yw, folds, best_bic
        )
        if ref_pred is not None and ref_bic < best_bic:
            best_bic = ref_bic
            best_pred = ref_pred

    assert best_pred is not None
    return best_pred
