"""Track A (ml_synth_analytic): Generic Log-Space Sparse Power-Law & Rational Regressor.

Pure-NumPy data-driven symbolic regressor with zero hardcoded equations:
- Branch 1: Log-space OLS power-law discovery with half-integer exponent snapping
  and original-space weighted amplitude refit.
- Branch 2: Compact rational + quadratic basis with STLSQ sparsity.
- Strict 5-fold CV + BIC model selection on (X_train, y_train) only.
"""

from __future__ import annotations

import numpy as np


def _fit_powerlaw(X: np.ndarray, y: np.ndarray, snap: bool = False) -> tuple[np.ndarray, float]:
    """Fit y ~= C * prod_j x_j^{p_j} in log space, then refit C in original space."""
    n, d = X.shape
    lx = np.log(np.maximum(X, 1e-12))
    ly = np.log(np.maximum(y, 1e-12))
    A = np.column_stack([np.ones(n, dtype=np.float64), lx])
    coef, _, _, _ = np.linalg.lstsq(A, ly, rcond=None)
    exps = coef[1:].copy()
    exps[np.abs(exps) < 0.08] = 0.0
    if snap:
        snapped = np.round(exps * 2.0) / 2.0
        close = np.abs(exps - snapped) < 0.14
        exps[close] = snapped[close]

    # Refit scalar amplitude C via relative-error MLE in original y-space
    z = np.exp(np.clip(lx @ exps, -60.0, 60.0))
    ratio = z / np.maximum(np.abs(y), 1e-12)
    denom = float(np.dot(ratio, ratio))
    amp = float(np.sum(ratio * np.sign(y))) / max(denom, 1e-18)
    return exps, amp


def _pred_powerlaw(X: np.ndarray, exps: np.ndarray, amp: float) -> np.ndarray:
    lx = np.log(np.maximum(X, 1e-12))
    return amp * np.exp(np.clip(lx @ exps, -60.0, 60.0))


def _build_rational_basis(X: np.ndarray) -> np.ndarray:
    n, d = X.shape
    cols = [np.ones(n, dtype=np.float64)]
    pos = np.all(X > 0.0, axis=0)
    for j in range(d):
        xj = X[:, j]
        cols.append(xj)
        cols.append(xj * xj)
        if pos[j]:
            cols.append(1.0 / np.maximum(xj, 1e-9))
            cols.append(1.0 / np.maximum(xj * xj, 1e-12))
    for i in range(d):
        for j in range(i + 1, d):
            cols.append(X[:, i] * X[:, j])
            if pos[j]:
                cols.append(X[:, i] / np.maximum(X[:, j], 1e-9))
            if pos[i]:
                cols.append(X[:, j] / np.maximum(X[:, i], 1e-9))
    return np.column_stack(cols)


def _fit_sparse_rational(X: np.ndarray, y: np.ndarray, thresh: float = 0.04) -> np.ndarray:
    Phi = _build_rational_basis(X)
    scales = np.linalg.norm(Phi, axis=0)
    scales[scales < 1e-12] = 1.0
    Pn = Phi / scales[None, :]
    w_reg = 1.0 / np.maximum(np.abs(y), 0.05 * float(np.median(np.abs(y))) + 1e-9)
    Pw = Pn * w_reg[:, None]
    yw = y * w_reg

    active = np.ones(Phi.shape[1], dtype=bool)
    beta = np.zeros(Phi.shape[1], dtype=np.float64)
    for _ in range(8):
        if not np.any(active):
            break
        Pa = Pw[:, active]
        gram = Pa.T @ Pa + 1e-8 * np.eye(Pa.shape[1])
        ba = np.linalg.solve(gram, Pa.T @ yw)
        beta.fill(0.0)
        beta[active] = ba
        max_b = float(np.max(np.abs(ba))) if ba.size else 0.0
        new_active = np.abs(beta) >= thresh * max_b
        if np.array_equal(new_active, active) or not np.any(new_active):
            break
        active = new_active
    return beta / scales


def _rel_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scale = np.maximum(np.abs(y_true), 0.05 * float(np.median(np.abs(y_true))) + 1e-9)
    err = (y_true - y_pred) / scale
    if not np.all(np.isfinite(err)):
        return 1e12
    return float(np.mean(err * err))


def fit_and_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Generic data-driven power-law / rational symbolic regressor."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    X_te = np.asarray(X_test, dtype=np.float64)
    n = X_tr.shape[0]

    # Deterministic 5-fold CV indices
    folds = np.arange(n) % 5
    all_pos = bool(np.all(X_tr > 0.0) and np.all(y_tr > 0.0) and np.all(X_te > 0.0))

    candidates: list[tuple[float, str, float]] = []

    if all_pos:
        for mode, snap in (("pl_snap", True), ("pl_raw", False)):
            cv_errs = []
            for f in range(5):
                tr_m = folds != f
                va_m = ~tr_m
                exps, amp = _fit_powerlaw(X_tr[tr_m], y_tr[tr_m], snap=snap)
                pred = _pred_powerlaw(X_tr[va_m], exps, amp)
                cv_errs.append(_rel_mse(y_tr[va_m], pred))
            k_dof = 2 if snap else (X_tr.shape[1] + 1)
            bic = n * float(np.log(max(float(np.mean(cv_errs)), 1e-15))) + k_dof * float(np.log(n))
            candidates.append((bic, mode, 0.0))

    for thr in (0.02, 0.06, 0.12):
        cv_errs = []
        k_sum = 0
        for f in range(5):
            tr_m = folds != f
            va_m = ~tr_m
            coef = _fit_sparse_rational(X_tr[tr_m], y_tr[tr_m], thresh=thr)
            pred = _build_rational_basis(X_tr[va_m]) @ coef
            cv_errs.append(_rel_mse(y_tr[va_m], pred))
            k_sum += int(np.sum(np.abs(coef) > 1e-12))
        k_dof = max(1.0, k_sum / 5.0)
        bic = n * float(np.log(max(float(np.mean(cv_errs)), 1e-15))) + k_dof * float(np.log(n))
        candidates.append((bic, "rational", thr))

    candidates.sort(key=lambda t: t[0])
    _, best_mode, best_thr = candidates[0]

    if best_mode == "pl_snap":
        exps, amp = _fit_powerlaw(X_tr, y_tr, snap=True)
        return _pred_powerlaw(X_te, exps, amp)
    if best_mode == "pl_raw":
        exps, amp = _fit_powerlaw(X_tr, y_tr, snap=False)
        return _pred_powerlaw(X_te, exps, amp)

    coef = _fit_sparse_rational(X_tr, y_tr, thresh=best_thr)
    return _build_rational_basis(X_te) @ coef
