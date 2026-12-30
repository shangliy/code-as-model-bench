"""Track B (ml_synth_compact): Generic Pure-NumPy STLSQ Nonlinear SINDy Library.

Sequentially Thresholded Least Squares (STLSQ) over a generic nonlinear physics
basis (polynomials, inverse powers, trig, algebraic radicals, pairwise/triple
and symmetric monomial cross-terms) with 5-fold CV + BIC parsimony selection
strictly on (X_train, y_train) and zero X_test inspection.
"""

from __future__ import annotations

import numpy as np


def _eval_specs(X: np.ndarray, specs: list[tuple]) -> np.ndarray:
    n = X.shape[0]
    cols = []
    for sp in specs:
        if sp[0] == "const":
            cols.append(np.ones(n, dtype=np.float64))
            continue
        _, factors, nk, nc = sp
        v = np.ones(n, dtype=np.float64)
        for c_idx, pw in factors:
            v = v * (X[:, c_idx] ** pw)
        if nk == "pow1":
            v = v * X[:, nc]
        elif nk == "pow2":
            v = v * (X[:, nc] ** 2)
        elif nk == "pow3":
            v = v * (X[:, nc] ** 3)
        elif nk == "inv1":
            v = v / X[:, nc]
        elif nk == "inv2":
            v = v / (X[:, nc] ** 2)
        elif nk == "cos1":
            v = v * (1.0 - np.cos(X[:, nc]))
        elif nk == "sin":
            v = v * np.sin(X[:, nc])
        elif nk == "rad":
            arg = 1.0 - X[:, nc] ** 2
            if np.any(arg <= 1e-9):
                cols.append(np.full(n, np.nan, dtype=np.float64))
                continue
            v = v * (1.0 / np.sqrt(arg) - 1.0)
        cols.append(v)
    return np.column_stack(cols)


def _generate_specs(X_tr: np.ndarray) -> list[tuple]:
    """Build generic nonlinear SINDy library strictly from X_train statistics."""
    d = X_tr.shape[1]
    pos = np.all(X_tr > 0.0, axis=0)
    rad = np.max(np.abs(X_tr), axis=0) < 0.96
    specs: list[tuple] = [("const",)]

    def _rich(j: int) -> list[tuple[str, int]]:
        atoms = [("pow1", j), ("pow2", j), ("cos1", j), ("sin", j)]
        if pos[j]:
            atoms.extend([("inv1", j), ("inv2", j)])
        if rad[j]:
            atoms.append(("rad", j))
        return atoms

    for j in range(d):
        for nk, nc in _rich(j):
            specs.append(("prod", (), nk, nc))
        specs.append(("prod", (), "pow3", j))

    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            for pi in (1, 2):
                for idx_r, (nk, nc) in enumerate(_rich(j)):
                    if i > j and idx_r < 2:
                        continue
                    specs.append(("prod", ((i, pi),), nk, nc))

    if d >= 3:
        for i in range(d):
            for j in range(i + 1, d):
                for k in range(d):
                    if k == i or k == j:
                        continue
                    for pi in (1, 2):
                        for pj in (1, 2):
                            for idx_r, (nk, nc) in enumerate(_rich(k)):
                                if idx_r < 2 and k < j:
                                    continue
                                specs.append(("prod", ((i, pi), (j, pj)), nk, nc))

    # Symmetric all-variable monomial products when d >= 4 (permutation-invariant)
    if d >= 4:
        all_lin = tuple((c, 1) for c in range(d))
        specs.append(("prod", all_lin[:-1], "pow1", d - 1))
        for q in range(d):
            others = tuple((c, 1) for c in range(d) if c != q)
            specs.append(("prod", others, "pow2", q))

    return specs


def _fit_wls(A: np.ndarray, yw: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(A, yw, rcond=None)[0]


def _stlsq_supports(Pw: np.ndarray, yw: np.ndarray, thresholds: tuple[float, ...]) -> list[list[int]]:
    p = Pw.shape[1]
    norms = np.linalg.norm(Pw, axis=0)
    norms[norms < 1e-12] = 1.0
    Pn = Pw / norms[None, :]
    c_all = Pn.T @ yw

    if p > 64:
        top1 = int(np.argmax(np.abs(c_all)))
        res1 = yw - Pn[:, top1] * float(c_all[top1])
        keep = set(np.argsort(-np.abs(c_all))[:48].tolist())
        keep.update(np.argsort(-np.abs(Pn.T @ res1))[:24].tolist())
        pool = np.array(sorted(keep), dtype=np.int64)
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
            ba = np.linalg.solve(G[np.ix_(idx, idx)] + 1e-7 * np.eye(idx.size), cy[idx])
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


def fit_and_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Generic pure-NumPy STLSQ + BIC symbolic regressor."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    X_te = np.asarray(X_test, dtype=np.float64)
    n = X_tr.shape[0]

    specs = _generate_specs(X_tr)
    Phi_tr = _eval_specs(X_tr, specs)

    med_y = float(np.median(np.abs(y_tr)))
    if np.all(y_tr > 0.0) and (float(np.max(y_tr)) / max(float(np.min(y_tr)), 1e-12) > 3.0):
        w = 1.0 / np.maximum(np.abs(y_tr), 0.02 * med_y + 1e-9)
    else:
        w = np.ones(n, dtype=np.float64)

    Pw = Phi_tr * w[:, None]
    yw = y_tr * w

    cand_set = {
        tuple(sup): sup
        for sup in _stlsq_supports(Pw, yw, (0.01, 0.03, 0.06, 0.10, 0.18, 0.30))
    }

    folds = np.arange(n) % 5
    ranked: list[tuple[float, list[int]]] = []
    for sup in cand_set.values():
        cv_sse = 0.0
        for f in range(5):
            tr_m = folds != f
            va_m = ~tr_m
            coef = _fit_wls(Pw[tr_m][:, sup], yw[tr_m])
            res = yw[va_m] - Pw[va_m][:, sup] @ coef
            cv_sse += float(np.dot(res, res))
        bic = n * float(np.log(max(cv_sse / n, 1e-15))) + 2.0 * len(sup) * float(np.log(n))
        ranked.append((bic, sup))
    ranked.sort(key=lambda t: t[0])

    for _, sup in ranked:
        Phi_te_sup = _eval_specs(X_te, [specs[c] for c in sup])
        if np.all(np.isfinite(Phi_te_sup)):
            return Phi_te_sup @ _fit_wls(Pw[:, sup], yw)
    return np.full(X_te.shape[0], float(np.mean(y_tr)), dtype=np.float64)
