"""Shared low-level helpers for the cox_models package.

Split out of the original monolithic cox_models.py (Phase 4 of the refactor) so the
grid-search (grid_search.py) and held-out-risk-score (heldout.py) modules — which both
need fast per-fold numpy imputation/scaling/PCA plus the sksurv structured-array and
evaluation helpers — share one implementation instead of two copies.
"""

import logging
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning

from sksurv.metrics import cumulative_dynamic_auc, integrated_brier_score
from sksurv.nonparametric import SurvivalFunctionEstimator

logger = logging.getLogger(__name__)

_SUPPRESSED_WARNINGS = [
    (ConvergenceWarning, ""),
    (RuntimeWarning, ""),
    (DeprecationWarning, ".*`trapz` is deprecated.*"),
    # joblib/loky emits this when a parallel worker is respawned; noisy and benign,
    # and it floods the Jupyter IOPub channel during long runs (IOStream.flush timeouts).
    (UserWarning, "A worker stopped while some jobs were given to the executor"),
]


def _is_coxnet_overflow(exc: BaseException) -> bool:
    """True for sksurv's "weights are too large" abort in Coxnet's coordinate descent.

    The linear predictor overflowed, typically at a very small alpha where a (near-)separating
    feature's coefficient diverges. A pair that fit on every CV fold can still hit this on the
    larger final training set, so final fits fall back to the next-ranked CV candidate.
    """
    return isinstance(exc, ArithmeticError) or "weights are too large" in str(exc)


def _make_surv_array(event: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Build a sksurv-compatible structured survival array without list(zip(...)) overhead."""
    event = np.asarray(event)
    time = np.asarray(time, dtype=np.float64)
    n_nan_event = np.isnan(event.astype(float)).sum()
    n_nan_time = np.isnan(time).sum()
    n_neg_time = (time < 0).sum()
    if n_nan_event > 0 or n_nan_time > 0 or n_neg_time > 0:
        logger.warning(
            "_make_surv_array: %d NaN events, %d NaN times, %d negative times (out of %d rows)",
            n_nan_event, n_nan_time, n_neg_time, len(event),
        )
    y = np.empty(len(event), dtype=[("Status", "?"), ("Survival_in_days", "<f8")])
    y["Status"] = event.astype(bool)
    y["Survival_in_days"] = time
    return y


def _mean_auc_ignoring_nan(auc_curve, y_eval, eval_times):
    """sksurv's survival-weighted mean AUC, renormalized over computable time points.

    ``cumulative_dynamic_auc`` returns its scalar as an integral of AUC(t) weighted by the
    drop in the survival function, ``(scores * d).sum() / (1 - s_times[-1])``. That is a
    plain sum, so a single non-finite AUC(t) makes the whole fold NaN -- and AUC(t) is
    routinely non-finite at times outside the evaluation fold's support (e.g. before its
    first event), which discards folds that scored fine at the other 40-plus time points.

    Here the same weights are used but restricted to the finite points and renormalized by
    the weight actually covered, so a partially-computable curve yields a score instead of
    NaN. When every point is finite this reproduces the library's value exactly (the weights
    then sum to ``1 - s_times[-1]``); only otherwise-NaN folds change. Returns NaN when no
    point is computable or the weights carry no mass, which still marks the fold as failed.
    """
    scores = np.asarray(auc_curve, dtype=float)
    finite = np.isfinite(scores)
    if not finite.any():
        return np.nan
    if scores.size == 1:
        return float(scores[0])

    estimator = SurvivalFunctionEstimator()
    estimator.fit(y_eval)
    s_times = estimator.predict_proba(np.asarray(eval_times, dtype=float))
    weights = -np.diff(np.r_[1.0, s_times])

    if finite.all():
        denominator = 1.0 - s_times[-1]
        if not np.isfinite(denominator) or denominator <= 0:
            return np.nan
        return float((scores * weights).sum() / denominator)

    covered = weights[finite]
    total = covered.sum()
    if not np.isfinite(total) or total <= 0:
        return np.nan
    return float((scores[finite] * covered).sum() / total)


def evaluate_surv_model(
    surv_model,
    X_eval,
    y_train,
    y_eval,
    eval_times: np.ndarray,
    *,
    return_auc_curve: bool = False,
):
    """
    Evaluate a survival model on test/validation data.

    Computes:
        - Time-dependent AUC
        - Integrated Brier Score
        - Concordance index

    Each metric is computed from the linear predictor where it can be and fails on its own:

    - C-index: ``surv_model.score`` (Harrell's C on ``predict``), as before.
    - AUC(t): ``cumulative_dynamic_auc`` on the linear predictor. Under proportional hazards a
      patient's cumulative hazard is ``H0(t) * exp(lp)``, so at every t with a finite, positive
      baseline it ranks patients exactly as ``lp`` does and AUC(t) is identical. It used to be
      fed the per-patient CHF matrix, which breaks when ``exp(lp)`` overflows in the Breslow
      baseline (one extreme training patient makes ``H0`` zero or NaN): every CHF then ties
      (AUC exactly 0.5) or is NaN (the whole row became NaN). The scalar is
      ``_mean_auc_ignoring_nan``, the CV's own average, which equals sksurv's mean whenever
      every AUC(t) is finite instead of turning NaN when one is not.
    - IBS: needs survival probabilities, so it still uses the Breslow baseline; it is NaN when
      those are not finite instead of taking the other metrics down with it.

    Args:
        surv_model: Fitted survival model (CoxPHSurvivalAnalysis or CoxnetSurvivalAnalysis).
        X_eval: Evaluation features as a NumPy-compatible array.
        y_train: Training structured survival array for dynamic AUC calculation.
        y_eval: Evaluation structured survival array.
        eval_times (np.ndarray): Times at which to compute AUC and Brier score.

    Returns:
        ``(mean_auc_t, ibs, c_index)`` by default. When ``return_auc_curve`` is
        true, appends the time-specific AUC array. A metric that cannot be computed is NaN.
    """
    eval_times = np.asarray(eval_times, dtype=float)
    mean_auc_t, ibs, c_index = np.nan, np.nan, np.nan
    auc_curve = np.full(len(eval_times), np.nan, dtype=float)
    try:
        c_index = surv_model.score(X_eval, y_eval)
    except Exception as e:
        logger.warning("evaluate_surv_model: C-index failed: %s", e)
    try:
        linear_predictor = np.asarray(surv_model.predict(X_eval), dtype=float)
        if not np.isfinite(linear_predictor).all():
            raise ValueError("non-finite linear predictor")
        auc_curve, _ = cumulative_dynamic_auc(y_train, y_eval, linear_predictor, eval_times)
        auc_curve = np.atleast_1d(np.asarray(auc_curve, dtype=float))
        mean_auc_t = _mean_auc_ignoring_nan(auc_curve, y_eval, eval_times)
    except Exception as e:
        logger.warning("evaluate_surv_model: time-dependent AUC failed: %s", e)
    try:
        chf_funcs = surv_model.predict_cumulative_hazard_function(X_eval, return_array=False)
        cum_hazard = np.vstack([chf(eval_times) for chf in chf_funcs])
        surv_probs = np.exp(-cum_hazard)  # S(t) = exp(-H(t)); IBS requires survival probs in [0,1]
        if not np.isfinite(surv_probs).all():
            raise ValueError("non-finite survival probabilities (Breslow baseline overflow)")
        ibs = integrated_brier_score(y_train, y_eval, surv_probs, eval_times)
    except Exception as e:
        logger.warning("evaluate_surv_model: integrated Brier score failed: %s", e)
    result = (mean_auc_t, ibs, c_index)
    if return_auc_curve:
        return (*result, np.asarray(auc_curve, dtype=float))
    return result


# =========================
# Fast NumPy preprocessing
# =========================

def _standardize_train_test(Xtr: np.ndarray, Xte: np.ndarray, eps: float = 1e-12):
    mu = Xtr.mean(axis=0, dtype=np.float32)
    sig = Xtr.std(axis=0, dtype=np.float32)
    sig = np.maximum(sig, eps).astype(np.float32, copy=False)
    return (Xtr - mu) / sig, (Xte - mu) / sig

def apply_group_pca_np(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    colnames: list[str],
    group_cols: list[str],
    group_name: str,
    k: int,
    random_state: int = 1234,
    iterated_power: int = 1,   # faster default at your scale
):
    if k is None or k <= 0:
        return X_tr, X_te, colnames, []

    name_to_idx = {c: i for i, c in enumerate(colnames)}
    idx = [name_to_idx[c] for c in group_cols if c in name_to_idx]
    if not idx:
        return X_tr, X_te, colnames, []

    n_train = X_tr.shape[0]
    k_eff = int(min(k, len(idx), n_train))
    if k_eff <= 0:
        return X_tr, X_te, colnames, []

    idx = np.asarray(idx, dtype=np.int32)

    G_tr = X_tr[:, idx]
    G_te = X_te[:, idx]
    G_trz, G_tez = _standardize_train_test(G_tr, G_te)

    pca = PCA(
        n_components=k_eff,
        svd_solver="randomized",
        random_state=random_state,
        iterated_power=iterated_power,
    )
    Z_tr = pca.fit_transform(G_trz).astype(np.float32, copy=False)
    Z_te = pca.transform(G_tez).astype(np.float32, copy=False)

    pc_names = [f"{group_name}_PC{i+1}" for i in range(k_eff)]

    keep_mask = np.ones(len(colnames), dtype=bool)
    keep_mask[idx] = False

    X_tr_new = np.concatenate([X_tr[:, keep_mask], Z_tr], axis=1)
    X_te_new = np.concatenate([X_te[:, keep_mask], Z_te], axis=1)
    new_colnames = [c for j, c in enumerate(colnames) if keep_mask[j]] + pc_names

    return X_tr_new, X_te_new, new_colnames, pc_names

def _scale_continuous_train_test_np(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    colnames: list[str],
    continuous_vars: list[str],
    eps: float = 1e-12,
):
    name_to_idx = {c: i for i, c in enumerate(colnames)}
    idx = [name_to_idx[c] for c in continuous_vars if c in name_to_idx]
    if not idx:
        return X_tr, X_te

    idx = np.asarray(idx, dtype=np.int32)
    mu = X_tr[:, idx].mean(axis=0, dtype=np.float32)
    sig = X_tr[:, idx].std(axis=0, dtype=np.float32)
    sig = np.maximum(sig, eps).astype(np.float32, copy=False)

    X_tr[:, idx] = (X_tr[:, idx] - mu) / sig
    X_te[:, idx] = (X_te[:, idx] - mu) / sig
    return X_tr, X_te

def _impute_train_test_np(
    X_tr: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-fold mean imputation: fill NaN using training column means only."""
    col_means = np.nanmean(X_tr, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)  # all-NaN columns → 0
    X_tr = np.where(np.isnan(X_tr), col_means, X_tr)
    X_te = np.where(np.isnan(X_te), col_means, X_te)
    return X_tr, X_te


