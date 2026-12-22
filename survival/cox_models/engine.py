"""Nested elastic-net Cox engine: warm-started penalty paths on a process pool.

One call produces everything the pipeline needs for an endpoint: the cross-validation table,
the held-out test metrics and an out-of-fold risk score for every patient.

Where the time goes, and what this module does about it
-------------------------------------------------------
* **One fit per penalty path, not one per penalty.** For a fixed training split and
  ``l1_ratio`` the whole descending alpha grid is solved by a single coordinate-descent call
  that warm-starts each alpha from the previous one. Every alpha is then scored with one
  matrix product. scikit-survival may stop a path early (it stops once the deviance stops
  changing, including while every penalized coefficient is still zero); ``fit_alpha_path``
  resumes from the first alpha it skipped, so every requested alpha is still solved.
* **Processes, not threads.** The Coxnet solver holds the GIL, so a thread pool runs the fits
  one after another. Work is dispatched to ``loky`` worker processes that read the feature
  matrix from a shared read-only memory map, so it is neither pickled nor copied per task.
* **One flat task pool.** Every (outer fold, inner fold, l1_ratio) unit of the nested
  cross-validation is an independent task, so all allocated CPUs stay busy instead of
  parallelising five folds at a time.
* **No discarded work.** Outer fold 0 is the canonical 20% hold-out, so its inner
  cross-validation *is* the reported grid search and its outer-test scores *are* the reported
  test predictions: five grids give the test metrics and all out-of-fold scores.
* **Group PCA once per outer fold** (PRS), reused by that fold's inner splits, rather than
  refit inside every inner split. The PCA never sees the outer-test patients.

Selection uses the same criterion as before (mean inner-fold AUC(t) by default), and the final
model for each outer fold is a single fit at the selected pair.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold, train_test_split
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc

from .scoring import SplitScorer
from ._common import (
    _SUPPRESSED_WARNINGS,
    _is_coxnet_overflow,
    _make_surv_array,
    _mean_auc_ignoring_nan,
    apply_group_pca_np,
)

logger = logging.getLogger(__name__)

SPLIT_SEED = 1234
TEST_FRACTION = 0.2
SELECTION_METRICS = ("mean_auc(t)", "mean_c_index")
MAX_FINAL_CANDIDATES = 8
# Bytes of working memory per matrix element while one Coxnet fit runs: the float64 training
# slice plus scikit-survival's own time-sorted Fortran copy, with headroom for the transient.
_BYTES_PER_ELEMENT = 26


# --------------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------------

def outer_splits(event: np.ndarray, n_splits: int = 5, *, holdout_only: bool = False,
                 seed: int = SPLIT_SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Outer (train, test) index pairs.

    Fold 0 is the canonical stratified 20% hold-out (``train_test_split(test_size=0.2,
    stratify=event, random_state=1234)``), the partition every held-out test metric in this
    project is reported on. Folds 1..n_splits-1 partition the remaining 80%, so each patient is
    an outer-test patient exactly once.
    """
    event = np.asarray(event).astype(int)
    idx = np.arange(event.shape[0])
    trainval, test = train_test_split(idx, test_size=TEST_FRACTION, stratify=event, random_state=seed)
    splits = [(np.sort(trainval), np.sort(test))]
    if holdout_only or n_splits <= 1:
        return splits
    rest = StratifiedKFold(n_splits=n_splits - 1, shuffle=True, random_state=seed)
    for _, part in rest.split(trainval, event[trainval]):
        test_k = np.sort(trainval[part])
        train_k = np.setdiff1d(idx, test_k, assume_unique=True)
        splits.append((train_k, test_k))
    return splits


def inner_splits(event: np.ndarray, train_idx: np.ndarray, n_splits: int = 5,
                 seed: int = SPLIT_SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified inner CV over one outer-training set, as global row indices."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    labels = np.asarray(event).astype(int)[train_idx]
    return [(train_idx[tr], train_idx[va]) for tr, va in cv.split(train_idx, labels)]


def evaluation_times(time_train: np.ndarray, percentiles: tuple[float, float] = (5, 95)) -> np.ndarray:
    lower, upper = np.percentile(time_train, list(percentiles))
    return np.linspace(lower, upper, 50) if lower != upper else np.array([lower], dtype=float)


# --------------------------------------------------------------------------------------------
# Shared feature store
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Design:
    """A feature matrix on disk plus the column roles the solver needs."""
    path: str
    colnames: tuple[str, ...]
    penalty: tuple[float, ...]          # 0 = unpenalized, 1 = elastic-net penalized
    scale_idx: tuple[int, ...]          # columns z-scored with training statistics

    @property
    def n_cols(self) -> int:
        return len(self.colnames)


def _open(path: str) -> np.ndarray:
    # The OS shares pages. Keep maps task-local so idle workers never pin unlinked files.
    return np.load(path, mmap_mode="r")


def _store_dir(required: int = 0) -> str:
    """Scratch directory for the shared matrices: the first candidate with room for `required`
    bytes, RAM-backed when the node offers it.

    The free-space figure is an estimate on both sides (`required` is an upper bound, and a
    tmpfs reports its size rather than the job's memory grant), so a shortfall everywhere is
    a warning, not an error: the fit proceeds in the roomiest writable candidate.
    """
    candidates = (os.environ.get("COX_STORE_DIR"), "/dev/shm", os.environ.get("TMPDIR"),
                  tempfile.gettempdir())
    writable: dict[str, int] = {}
    for root in candidates:
        if root and root not in writable and os.path.isdir(root) and os.access(root, os.W_OK):
            writable[root] = shutil.disk_usage(root).free
            if writable[root] >= required + (16 << 20):
                return tempfile.mkdtemp(prefix="cox_store_", dir=root)
    if not writable:
        return tempfile.mkdtemp(prefix="cox_store_")
    root = max(writable, key=writable.get)
    logger.warning("Cox scratch estimate of %.1f GiB exceeds the free space of every candidate; "
                   "using %s (%.1f GiB free). Set COX_STORE_DIR to a larger directory if the fit "
                   "fails while writing.", required / 2**30, root, writable[root] / 2**30)
    return tempfile.mkdtemp(prefix="cox_store_", dir=root)


def _make_design(path: str, colnames: list[str], unpenalized: set[str], continuous: list[str]) -> Design:
    position = {c: i for i, c in enumerate(colnames)}
    return Design(
        path=path,
        colnames=tuple(colnames),
        penalty=tuple(0.0 if c in unpenalized else 1.0 for c in colnames),
        scale_idx=tuple(position[c] for c in dict.fromkeys(continuous) if c in position),
    )


def _prepare_split(design: Design, train_idx: np.ndarray, eval_idx: np.ndarray):
    """Training-only imputation, scaling and centring; returns float64 (train, eval) matrices.

    Centring every column on its training mean makes the model offset zero, so the linear
    predictor is simply ``X @ coef`` and the training matrix can be reused across fits.
    """
    X = _open(design.path)
    X_tr = np.asarray(X[train_idx], dtype=np.float64)
    X_ev = np.asarray(X[eval_idx], dtype=np.float64)
    if np.isnan(X_tr).any() or np.isnan(X_ev).any():
        means = np.nanmean(X_tr, axis=0)
        means = np.where(np.isnan(means), 0.0, means)
        np.copyto(X_tr, means[None, :], where=np.isnan(X_tr))
        np.copyto(X_ev, means[None, :], where=np.isnan(X_ev))
    mu = X_tr.mean(axis=0)
    X_tr -= mu
    X_ev -= mu
    if design.scale_idx:
        idx = np.asarray(design.scale_idx, dtype=np.intp)
        sigma = np.maximum(X_tr[:, idx].std(axis=0), 1e-12)
        X_tr[:, idx] /= sigma
        X_ev[:, idx] /= sigma
    return X_tr, X_ev


# --------------------------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------------------------

def _coxnet(alphas, l1_ratio: float, penalty: np.ndarray, max_iter: int) -> CoxnetSurvivalAnalysis:
    # scikit-survival's ``max_iter`` is one budget for the whole path, so it is scaled by the
    # number of alphas to keep the per-alpha budget of a single-alpha fit.
    return CoxnetSurvivalAnalysis(
        alphas=list(alphas), l1_ratio=l1_ratio, penalty_factor=penalty,
        max_iter=int(max_iter) * len(alphas), fit_baseline_model=False, copy_X=True,
    )


def fit_alpha_path(X_tr: np.ndarray, y_tr: np.ndarray, alphas_desc: np.ndarray, l1_ratio: float,
                   penalty: np.ndarray, max_iter: int = 1000) -> tuple[np.ndarray, list[str]]:
    """Coefficients for every alpha of a descending grid, shape ``(n_features, n_alphas)``.

    Columns are NaN for alphas that could not be solved. Two solver behaviours are handled:

    * *Early path termination.* The solver returns fewer alphas than requested once the
      deviance stops changing. The remaining alphas are solved by a new path that starts at
      the first one skipped, so no requested alpha is silently dropped.
    * *Overflow* ("weights are too large", at very small alpha). The longest prefix of the
      remaining grid that still fits is kept; if even its first alpha overflows from a cold
      start, that alpha and every smaller one are left as NaN.

    ``X_tr`` must already be centred (see ``_prepare_split``).
    """
    alphas_desc = np.asarray(alphas_desc, dtype=float)
    if alphas_desc.size > 1 and np.any(np.diff(alphas_desc) >= 0):
        raise ValueError("alphas must be strictly descending")
    k = alphas_desc.size
    coef = np.full((X_tr.shape[1], k), np.nan, dtype=np.float64)
    errors: list[str] = []
    start = 0

    def attempt(chunk):
        model = _coxnet(chunk, l1_ratio, penalty, max_iter)
        model.fit(X_tr, y_tr)
        return model.coef_

    while start < k:
        chunk = alphas_desc[start:]
        try:
            solved = attempt(chunk)
        except Exception as exc:  # noqa: BLE001 - classified below
            if not _is_coxnet_overflow(exc):
                errors.append(f"alpha<={chunk[0]:.2e}, l1={l1_ratio:g}: {type(exc).__name__}: {exc}")
                break
            solved, lo, hi = None, 0, chunk.size       # prefix lo fits (0 = none yet), hi overflows
            while hi - lo > 1:
                mid = (lo + hi) // 2
                try:
                    candidate = attempt(chunk[:mid])
                except Exception as inner:  # noqa: BLE001
                    if not _is_coxnet_overflow(inner):
                        errors.append(f"alpha<={chunk[0]:.2e}, l1={l1_ratio:g}: "
                                      f"{type(inner).__name__}: {inner}")
                        return coef, errors
                    hi = mid
                else:
                    solved, lo = candidate, mid
            if solved is None:
                errors.append(f"alpha<={chunk[0]:.2e}, l1={l1_ratio:g}: Coxnet overflow")
                break
        n_solved = solved.shape[1]
        if n_solved == 0:
            errors.append(f"alpha<={chunk[0]:.2e}, l1={l1_ratio:g}: solver returned no alphas")
            break
        coef[:, start:start + n_solved] = solved
        start += n_solved
    return coef, errors


def _score(y_tr, y_ev, lp: np.ndarray, eval_times: np.ndarray) -> tuple[float, float, np.ndarray]:
    """(Harrell's C, mean AUC(t), AUC(t) curve) of one linear predictor; NaN where undefined."""
    c_index, mean_auc = np.nan, np.nan
    curve = np.full(len(eval_times), np.nan)
    if not np.isfinite(lp).all():
        return c_index, mean_auc, curve
    try:
        c_index = float(concordance_index_censored(y_ev["Status"], y_ev["Survival_in_days"], lp)[0])
    except Exception as exc:  # noqa: BLE001
        logger.debug("C-index failed: %s", exc)
    try:
        # AUC(t) is only defined inside the evaluation rows' follow-up. Times outside it are
        # left NaN and the mean is renormalized over the rest, rather than losing the fold.
        t_ev = y_ev["Survival_in_days"]
        inside = (eval_times >= t_ev.min()) & (eval_times < t_ev.max())
        if inside.any():
            part, _ = cumulative_dynamic_auc(y_tr, y_ev, lp, eval_times[inside])
            curve[inside] = np.atleast_1d(np.asarray(part, dtype=float))
            mean_auc = _mean_auc_ignoring_nan(curve, y_ev, eval_times)
    except Exception as exc:  # noqa: BLE001
        logger.debug("AUC(t) failed: %s", exc)
    return c_index, mean_auc, curve


# --------------------------------------------------------------------------------------------
# Worker tasks (module-level so loky can pickle them)
# --------------------------------------------------------------------------------------------

def _quiet():
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    for category, message in _SUPPRESSED_WARNINGS:
        warnings.filterwarnings("ignore", category=category, message=message)
    warnings.filterwarnings("ignore", message="all coefficients are zero")
    return ctx


def _cv_task(design: Design, event, time_, train_idx, eval_idx, l1_ratios, alphas_desc,
             max_iter: int, eval_times, tag):
    """Fit one inner split for the given l1 ratios and score every alpha on its validation rows."""
    started = time.time()
    ctx = _quiet()
    try:
        X_tr, X_ev = _prepare_split(design, train_idx, eval_idx)
        y_tr = _make_surv_array(event[train_idx], time_[train_idx])
        y_ev = _make_surv_array(event[eval_idx], time_[eval_idx])
        penalty = np.asarray(design.penalty, dtype=np.float64)
        n_l1, n_alpha = len(l1_ratios), len(alphas_desc)
        auc = np.full((n_l1, n_alpha), np.nan)
        cidx = np.full((n_l1, n_alpha), np.nan)
        errors: list[str] = []
        scorer = SplitScorer(y_tr, y_ev, eval_times)
        for li, l1 in enumerate(l1_ratios):
            coef, errs = fit_alpha_path(X_tr, y_tr, alphas_desc, float(l1), penalty, max_iter)
            errors.extend(errs)
            solved = np.isfinite(coef).all(axis=0)
            lp = X_ev @ np.where(solved[None, :], coef, 0.0)
            for ai in np.flatnonzero(solved):
                cidx[li, ai], auc[li, ai] = scorer.score(lp[:, ai])
    finally:
        ctx.__exit__(None, None, None)
    return {"tag": tag, "auc": auc, "cidx": cidx, "errors": errors, "seconds": time.time() - started}


def _final_task(design: Design, event, time_, train_idx, eval_idx, candidates, max_iter: int,
                tag, return_model: bool = False):
    """Fit the selected pair on an outer-training set and score the outer-test rows.

    ``candidates`` is the inner-CV ranking, best first. A pair that fit on every inner split
    can still overflow on the larger outer-training set, in which case the next one is used.
    """
    ctx = _quiet()
    try:
        X_tr, X_ev = _prepare_split(design, train_idx, eval_idx)
        y_tr = _make_surv_array(event[train_idx], time_[train_idx])
        penalty = np.asarray(design.penalty, dtype=np.float64)
        result = {"tag": tag, "lp": None, "rank": None, "l1_ratio": np.nan, "alpha": np.nan,
                  "errors": []}
        for rank, (l1, alpha) in enumerate(candidates):
            try:
                model = _coxnet([alpha], float(l1), penalty, max_iter)
                model.fit(X_tr, y_tr)
            except Exception as exc:  # noqa: BLE001
                if not _is_coxnet_overflow(exc):
                    raise
                result["errors"].append(f"rank {rank + 1} (l1={l1:g}, alpha={alpha:.2e}) overflowed")
                continue
            coef = model.coef_[:, -1]
            result.update(lp=X_ev @ coef, rank=rank, l1_ratio=float(l1), alpha=float(alpha))
            if return_model:
                result["coef"] = coef
            break
    finally:
        ctx.__exit__(None, None, None)
    return result


def _unpenalized_task(design: Design, event, time_, train_idx, eval_idx, max_iter: int, tag):
    """Unpenalized Cox (the base model) on one split."""
    ctx = _quiet()
    try:
        X_tr, X_ev = _prepare_split(design, train_idx, eval_idx)
        y_tr = _make_surv_array(event[train_idx], time_[train_idx])
        try:
            model = CoxPHSurvivalAnalysis(n_iter=max_iter)
            model.fit(X_tr, y_tr)
            lp, error = X_ev @ model.coef_, None
        except Exception as exc:  # noqa: BLE001
            lp, error = None, f"{type(exc).__name__}: {exc}"
    finally:
        ctx.__exit__(None, None, None)
    return {"tag": tag, "lp": lp, "error": error}


def _pca_task(source_path: str, colnames, pca_config, train_idx, out_path: str,
              iterated_power: int, seed: int):
    """Write one outer fold's design: group PCA fit on its training rows, applied to all rows."""
    X = np.asarray(_open(source_path), dtype=np.float32)
    if len(pca_config) == 1:
        from sklearn.decomposition import PCA

        group, (cols, k) = next(iter(pca_config.items()))
        positions = {name: i for i, name in enumerate(colnames)}
        idx = np.array([positions[c] for c in cols if c in positions], dtype=int)
        if idx.size and k and k > 0:
            keep = np.setdiff1d(np.arange(len(colnames)), idx)
            k = min(k, len(train_idx), len(idx))
            train = X[train_idx]
            means = np.nanmean(train, axis=0)
            means[np.isnan(means)] = 0
            np.copyto(train, means, where=np.isnan(train))
            z = train[:, idx]
            del train
            mu, sd = z.mean(axis=0), np.maximum(z.std(axis=0), 1e-12)
            z -= mu
            z /= sd
            pca = PCA(n_components=k, svd_solver="randomized", random_state=seed,
                      iterated_power=iterated_power).fit(z)
            del z
            dest = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32,
                                             shape=(len(X), len(keep) + k))
            for first in range(0, len(X), 2048):
                rows = slice(first, first + 2048)
                block = np.where(np.isnan(X[rows]), means, X[rows])
                dest[rows, :len(keep)] = block[:, keep]
                dest[rows, len(keep):] = pca.transform((block[:, idx] - mu) / sd)
            dest.flush()
            return [colnames[i] for i in keep] + [f"{group}_PC{i+1}" for i in range(k)]
    # Multiple sequential transforms can depend on previous groups.
    X_tr = X[train_idx]
    means = np.nanmean(X_tr, axis=0)
    means = np.where(np.isnan(means), 0.0, means).astype(np.float32)
    X_tr = np.where(np.isnan(X_tr), means, X_tr)
    X_all = np.where(np.isnan(X), means, X)
    names = list(colnames)
    for group, (cols, k) in pca_config.items():
        X_tr, X_all, names, _ = apply_group_pca_np(
            X_tr, X_all, names, cols, group, k, random_state=seed, iterated_power=iterated_power)
    np.save(out_path, np.ascontiguousarray(X_all, dtype=np.float32))
    return names


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------

def available_memory_bytes() -> int | None:
    """Memory granted to this Slurm task, when Slurm says."""
    per_node = os.environ.get("SLURM_MEM_PER_NODE")
    if per_node and per_node.isdigit():
        return int(per_node) * 1024 ** 2
    per_cpu, cpus = os.environ.get("SLURM_MEM_PER_CPU"), os.environ.get("SLURM_CPUS_PER_TASK")
    if per_cpu and cpus and per_cpu.isdigit() and cpus.isdigit():
        return int(per_cpu) * int(cpus) * 1024 ** 2
    return None


def resolve_workers(n_jobs: int | None, n_tasks: int, n_train: int, n_cols: int, *, shared_bytes: int = 0) -> int:
    """Worker processes to start: bounded by CPUs, tasks and the job's memory."""
    if n_jobs is None or n_jobs <= 0:
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK") or joblib.cpu_count())
    workers = max(1, min(int(n_jobs), int(n_tasks)))
    budget = available_memory_bytes()
    if budget:
        per_worker = n_train * n_cols * _BYTES_PER_ELEMENT + 400 * 1024 ** 2
        shared = max(shared_bytes, n_train * n_cols * 5)  # the float32 store, in page cache
        fit = max(1, int((0.9 * budget - shared) // per_worker))
        if fit < workers:
            print(f"[cox] memory allows {fit} of {workers} workers "
                  f"({per_worker / 1024 ** 3:.1f} GB each); lowering", flush=True)
            workers = fit
    return workers


def _run(tasks, workers: int, capacity: int | None = None):
    """Run delayed tasks on worker processes (in-process when one worker is enough)."""
    tasks = list(tasks)
    if not tasks:
        return []
    if workers <= 1 or len(tasks) == 1:
        return [fn(*args, **kwargs) for fn, args, kwargs in tasks]
    with joblib.parallel_backend("loky", inner_max_num_threads=1):
        # Keep the executor size stable between CV, final fits and base models.
        # If memory limits concurrency, never start extra workers for that phase.
        width = capacity if capacity and workers >= min(capacity, len(tasks)) else workers
        return joblib.Parallel(n_jobs=width, pre_dispatch="all", batch_size=1)(tasks)


def _json(values) -> str:
    arr = np.asarray(values, dtype=float)
    return json.dumps(np.where(np.isfinite(arr), arr, None).tolist(), separators=(",", ":"))


def _reference_row(eval_data: str, fold, ids, event, time_) -> dict:
    return {
        "eval_data": eval_data,
        "fold": fold,
        "reference_ids": json.dumps(np.asarray(ids).tolist(), separators=(",", ":")),
        "reference_events": json.dumps(np.asarray(event).astype(int).tolist(), separators=(",", ":")),
        "reference_times": json.dumps(np.asarray(time_, dtype=float).tolist(), separators=(",", ":")),
    }


@dataclass
class NestedResult:
    """Everything one endpoint/model produces.

    ``test_df``       one row: hold-out (outer fold 0) metrics and the selected pair.
    ``val_df``        outer fold 0's inner-CV table, one row per (l1_ratio, alpha).
    ``risk_scores``   one row per patient: id, outer_fold, selected pair, risk_score.
    ``fold_df``       one row per outer fold: sizes, selected pair, outer-test metrics.
    ``ipcw_df``       IPCW reference rows (hold-out training set and its inner folds).
    ``model``         hold-out model bundle (coefficients, columns) when requested.
    """
    test_df: pl.DataFrame
    val_df: pl.DataFrame
    risk_scores: pl.DataFrame
    fold_df: pl.DataFrame
    ipcw_df: pl.DataFrame
    model: dict | None = None
    timings: dict = field(default_factory=dict)


def _valid_rows(df: pl.DataFrame, event_col: str, tstop_col: str) -> pl.DataFrame:
    return df.filter(
        pl.col(tstop_col).cast(pl.Float64, strict=False).is_finite()
        & (pl.col(tstop_col) > 0)
        & pl.col(event_col).cast(pl.Float64, strict=False).is_finite()
    )


def _rank_candidates(auc: np.ndarray, cidx: np.ndarray, l1_ratios, alphas_desc, metric: str):
    """Mean-over-inner-folds table and the candidate ranking (best first).

    ``auc`` / ``cidx`` have shape (n_inner, n_l1, n_alpha).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_auc = np.nanmean(auc, axis=0)
        mean_c = np.nanmean(cidx, axis=0)
    primary = mean_auc if metric == "mean_auc(t)" else mean_c
    order = [(li, ai) for li in range(len(l1_ratios)) for ai in range(len(alphas_desc))
             if np.isfinite(primary[li, ai])]
    # Stable sort: ties keep grid order (l1 as given, alpha descending), i.e. prefer the
    # more strongly regularized model.
    order.sort(key=lambda pair: -primary[pair])
    return mean_auc, mean_c, primary, order


def run_nested_CoxPH(
    df: pl.DataFrame,
    base_cols: list[str],
    continuous_vars: list[str],
    penalized_cols: list[str],
    l1_ratios: list[float],
    alphas_to_test: list[float],
    *,
    pca_config: dict[str, tuple[list[str], int]] | None = None,
    event_col: str = "event",
    tstop_col: str = "tstop",
    id_col: str = "DFCI_MRN",
    n_splits: int = 5,
    max_iter: int = 1000,
    n_jobs: int | None = None,
    selection_metric: str = "mean_auc(t)",
    adaptive_low_alphas: list[float] | None = None,
    holdout_only: bool = False,
    time_evals: tuple[float, float] = (5, 95),
    pca_iterated_power: int = 1,
    return_model: bool = False,
    verbose: bool = True,
    label: str = "",
) -> NestedResult:
    """Nested cross-validated elastic-net Cox model for one endpoint.

    Outer folds come from ``outer_splits`` (fold 0 = the canonical 20% hold-out). Inside each
    outer-training set an ``n_splits``-fold CV scores every (l1_ratio, alpha); the best pair by
    ``selection_metric`` is refit on that outer-training set and scores its outer-test patients,
    who therefore never influence the model or the hyperparameters that score them.

    ``adaptive_low_alphas`` extends the grid downwards for an outer fold whose winner sits on
    the grid's lower boundary. ``holdout_only=True`` runs outer fold 0 alone (grid search plus
    hold-out test, no out-of-fold scores for the training patients).
    """
    if selection_metric not in SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {SELECTION_METRICS}")
    pca_config = pca_config or {}
    log = (lambda msg: print(f"[cox]{' ' + label if label else ''} {msg}", flush=True)) if verbose \
        else (lambda msg: None)
    t_start = time.time()

    df = _valid_rows(df, event_col, tstop_col)
    all_cols = list(dict.fromkeys(base_cols + continuous_vars + penalized_cols))
    unpenalized = set(base_cols) | (set(continuous_vars) - set(penalized_cols))
    event = df[event_col].cast(pl.Float64).to_numpy().astype(bool)
    time_ = df[tstop_col].cast(pl.Float64).to_numpy()
    ids = df[id_col].to_numpy() if id_col in df.columns else np.arange(df.height)
    n = df.height

    outers = outer_splits(event, n_splits, holdout_only=holdout_only)
    inners = [inner_splits(event, train, n_splits) for train, _ in outers]
    eval_times = [evaluation_times(time_[train], time_evals) for train, _ in outers]
    main_desc = np.sort(np.unique(np.asarray(alphas_to_test, dtype=float)))[::-1]
    low = np.asarray(adaptive_low_alphas if adaptive_low_alphas is not None else [], dtype=float)
    low = np.sort(np.unique(low[low < main_desc.min()]))[::-1] if low.size else low
    l1_ratios = [float(v) for v in l1_ratios]

    projected = len(all_cols)
    if pca_config and len(pca_config) == 1:
        cols, k = next(iter(pca_config.values()))
        count = len(set(cols).intersection(all_cols))
        if k and k > 0:
            projected -= max(0, count - k)
    scratch = n * 4 * (len(all_cols) + (len(outers) * projected if pca_config else 0))
    shared_bytes = scratch + df.estimated_size()
    capacity = resolve_workers(n_jobs, n_splits * n_splits * len(l1_ratios), n, 0, shared_bytes=shared_bytes)
    store = _store_dir(scratch)
    timings: dict[str, float] = {}
    try:
        source_path = os.path.join(store, "X.npy")
        np.save(source_path, df.select(all_cols).to_numpy().astype(np.float32, copy=False))
        n_train_max = max(len(train) for train, _ in outers)

        # ---- designs: one shared matrix, or one PCA-transformed matrix per outer fold ----
        if pca_config:
            t0 = time.time()
            pca_workers = resolve_workers(n_jobs, len(outers), n, len(all_cols) * 2, shared_bytes=shared_bytes)
            paths = [os.path.join(store, f"design_{o}.npy") for o in range(len(outers))]
            cpus = int(n_jobs or os.environ.get("SLURM_CPUS_PER_TASK") or joblib.cpu_count())
            tasks = [joblib.delayed(_pca_task)(source_path, all_cols, pca_config, train, paths[o],
                                               pca_iterated_power, SPLIT_SEED)
                     for o, (train, _) in enumerate(outers)]
            if pca_workers > 1 and len(tasks) > 1:
                with joblib.parallel_backend(
                        "loky", inner_max_num_threads=max(1, cpus // min(pca_workers, len(tasks)))):
                    names = joblib.Parallel(n_jobs=min(pca_workers, len(tasks)))(tasks)
            else:
                names = [fn(*a, **k) for fn, a, k in tasks]
            designs = [_make_design(paths[o], names[o], unpenalized, continuous_vars)
                       for o in range(len(outers))]
            timings["pca"] = time.time() - t0
            log(f"group PCA for {len(outers)} outer fold(s): {timings['pca']:.1f}s")
        else:
            shared = _make_design(source_path, all_cols, unpenalized, continuous_vars)
            designs = [shared] * len(outers)
        n_cols = designs[0].n_cols

        # ---- phase 1: inner CV, one task per (outer fold, inner fold[, l1_ratio]) ----
        # Share preprocessing and IPCW across ratios whenever independent
        # splits already occupy the available workers.
        def cv_tasks(outer_ids, alphas_desc):
            step = len(l1_ratios) if len(outer_ids) * n_splits >= workers else 1
            for o in outer_ids:
                for f, (tr, va) in enumerate(inners[o]):
                    for li in range(0, len(l1_ratios), step):
                        yield joblib.delayed(_cv_task)(
                            designs[o], event, time_, tr, va, l1_ratios[li:li+step], alphas_desc, max_iter,
                            eval_times[o], (o, f, li))

        def collect(results, outer_ids, n_alpha):
            auc = {o: np.full((n_splits, len(l1_ratios), n_alpha), np.nan) for o in outer_ids}
            cidx = {o: np.full((n_splits, len(l1_ratios), n_alpha), np.nan) for o in outer_ids}
            errors = {o: [] for o in outer_ids}
            for res in results:
                o, f, li = res["tag"]
                block = slice(li, li + len(res["auc"]))
                auc[o][f, block, :] = res["auc"]
                cidx[o][f, block, :] = res["cidx"]
                errors[o].extend(res["errors"])
            return auc, cidx, errors

        outer_ids = list(range(len(outers)))
        n_inner_train = max(len(tr) for splits in inners for tr, _ in splits)
        n_tasks = len(outers) * n_splits * len(l1_ratios)
        workers = resolve_workers(n_jobs, n_tasks, n_inner_train, n_cols, shared_bytes=shared_bytes)
        log(f"{n} patients, {int(event.sum())} events, {n_cols} features "
            f"({int(sum(designs[0].penalty))} penalized); {len(outers)} outer x {n_splits} inner "
            f"folds x {len(l1_ratios)} l1 ratios x {main_desc.size} alphas on {workers} worker(s)")
        t0 = time.time()
        results = _run(cv_tasks(outer_ids, main_desc), workers, capacity)
        auc, cidx, errors = collect(results, outer_ids, main_desc.size)
        grids = {o: main_desc for o in outer_ids}
        timings["inner_cv"] = time.time() - t0
        log(f"inner CV ({len(results)} tasks): {timings['inner_cv']:.1f}s")

        # ---- adaptive low-alpha extension for outer folds whose winner is on the boundary ----
        if low.size:
            extend = []
            for o in outer_ids:
                _, _, _, order = _rank_candidates(auc[o], cidx[o], l1_ratios, grids[o], selection_metric)
                if order and order[0][1] == main_desc.size - 1:
                    extend.append(o)
            if extend:
                t0 = time.time()
                # Only the new alphas are solved; a path that starts at the first of them
                # costs about the same as continuing the main path and avoids refitting it.
                low_results = _run(cv_tasks(extend, low), workers, capacity)
                low_auc, low_cidx, low_errors = collect(low_results, extend, low.size)
                for o in extend:
                    auc[o] = np.concatenate([auc[o], low_auc[o]], axis=2)
                    cidx[o] = np.concatenate([cidx[o], low_cidx[o]], axis=2)
                    errors[o].extend(low_errors[o])
                    grids[o] = np.concatenate([main_desc, low])
                timings["low_alpha"] = time.time() - t0
                log(f"low-alpha extension for outer fold(s) {extend}: {timings['low_alpha']:.1f}s")

        # ---- selection ----
        tables, rankings = {}, {}
        for o in outer_ids:
            mean_auc, mean_c, primary, order = _rank_candidates(
                auc[o], cidx[o], l1_ratios, grids[o], selection_metric)
            if not order:
                unique = list(dict.fromkeys(errors[o]))
                detail = ("; ".join(unique[:3]) if unique else
                          "every fit succeeded but no validation fold could be scored - check "
                          "follow-up coverage of the evaluation times")
                raise RuntimeError(
                    f"All CV evaluations failed for outer fold {o} (no finite {selection_metric}). "
                    f"{detail}")
            tables[o] = (mean_auc, mean_c, primary)
            rankings[o] = [(l1_ratios[li], float(grids[o][ai])) for li, ai in order[:MAX_FINAL_CANDIDATES]]

        # ---- phase 2: one final fit per outer fold ----
        t0 = time.time()
        final_workers = resolve_workers(n_jobs, len(outers), n_train_max, n_cols, shared_bytes=shared_bytes)
        finals = _run(
            (joblib.delayed(_final_task)(designs[o], event, time_, outers[o][0], outers[o][1],
                                         rankings[o], max_iter, o, return_model and o == 0)
             for o in outer_ids), final_workers, capacity)
        timings["final_fits"] = time.time() - t0
        log(f"final fits ({len(finals)}): {timings['final_fits']:.1f}s")

        # ---- assemble ----
        scores = np.full(n, np.nan)
        fold_of = np.full(n, -1, dtype=np.int32)
        sel_l1 = np.full(n, np.nan)
        sel_alpha = np.full(n, np.nan)
        fold_rows, holdout = [], None
        for res in sorted(finals, key=lambda r: r["tag"]):
            o = res["tag"]
            train, test = outers[o]
            for message in res["errors"]:
                logger.warning("Outer fold %d: %s; using the next inner-CV candidate", o, message)
            if res["lp"] is None:
                raise RuntimeError(f"Outer fold {o}: every inner-CV candidate overflowed in the Coxnet fit")
            y_tr = _make_surv_array(event[train], time_[train])
            y_te = _make_surv_array(event[test], time_[test])
            c_index, mean_auc_t, curve = _score(y_tr, y_te, res["lp"], eval_times[o])
            scores[test], fold_of[test] = res["lp"], o
            sel_l1[test], sel_alpha[test] = res["l1_ratio"], res["alpha"]
            mean_auc, mean_c, _primary = tables[o]
            li = l1_ratios.index(res["l1_ratio"])
            ai = int(np.argmin(np.abs(grids[o] - res["alpha"])))
            row = {
                "outer_fold": o, "n_train": int(len(train)), "n_test": int(len(test)),
                "n_test_events": int(event[test].sum()),
                "selected_l1_ratio": res["l1_ratio"], "selected_alpha": res["alpha"],
                "selected_rank": int(res["rank"]) + 1,
                "selected_cv_mean_auc(t)": float(mean_auc[li, ai]),
                "selected_cv_mean_c_index": float(mean_c[li, ai]),
                "test_c_index": c_index, "test_mean_auc(t)": mean_auc_t,
            }
            fold_rows.append(row)
            if o == 0:
                holdout = (row, curve, res)

        row0, curve0, res0 = holdout
        test_df = pl.DataFrame({
            "mean_auc(t)": [row0["test_mean_auc(t)"]], "mean_ibs": [None],
            "mean_c_index": [row0["test_c_index"]],
            "auc_eval_times": [_json(eval_times[0])], "auc_curve": [_json(curve0)],
            "selected_l1_ratio": [row0["selected_l1_ratio"]], "selected_alpha": [row0["selected_alpha"]],
            "selected_cv_mean_auc(t)": [row0["selected_cv_mean_auc(t)"]],
            "selected_cv_mean_c_index": [row0["selected_cv_mean_c_index"]],
            "selection_metric": [selection_metric],
            "n_train": [row0["n_train"]], "n_test": [row0["n_test"]],
            "n_test_events": [row0["n_test_events"]],
        }, schema_overrides={"mean_ibs": pl.Float64})

        mean_auc0, mean_c0, _ = tables[0]
        val_rows = []
        for li, l1 in enumerate(l1_ratios):
            for ai, alpha in enumerate(grids[0]):
                fold_auc = auc[0][:, li, ai]
                val_rows.append({
                    "l1_ratio": l1, "alpha": float(alpha),
                    "mean_c_index": float(mean_c0[li, ai]), "mean_auc(t)": float(mean_auc0[li, ai]),
                    "mean_ibs": None,
                    "n_folds_contributing": int(np.isfinite(fold_auc).sum()),
                    "error_rate": float(np.mean(~np.isfinite(fold_auc))),
                    "auc_eval_times": _json(eval_times[0]),
                    "fold_aucs": _json(fold_auc), "fold_c_indices": _json(cidx[0][:, li, ai]),
                })
        val_df = pl.DataFrame(val_rows, schema_overrides={"mean_ibs": pl.Float64})

        id_name = id_col if id_col in df.columns else "index"
        scored = fold_of >= 0
        risk_scores = pl.DataFrame({
            id_name: ids[scored], "outer_fold": fold_of[scored],
            "selected_l1_ratio": sel_l1[scored], "selected_alpha": sel_alpha[scored],
            "risk_score": scores[scored],
        })

        train0 = outers[0][0]
        ipcw_rows = [_reference_row("test", None, ids[train0], event[train0], time_[train0])]
        ipcw_rows += [_reference_row("cv", f, ids[tr], event[tr], time_[tr])
                      for f, (tr, _va) in enumerate(inners[0])]

        model = None
        if return_model and "coef" in res0:
            model = {"coef": res0["coef"], "colnames": list(designs[0].colnames),
                     "l1_ratio": res0["l1_ratio"], "alpha": res0["alpha"]}
        timings["total"] = time.time() - t_start
        log(f"done in {timings['total']:.1f}s; hold-out C-index {row0['test_c_index']:.4f} "
            f"(l1_ratio={row0['selected_l1_ratio']:g}, alpha={row0['selected_alpha']:.3g})")
        return NestedResult(test_df, val_df, risk_scores, pl.DataFrame(fold_rows),
                            pl.DataFrame(ipcw_rows), model, timings)
    finally:
        shutil.rmtree(store, ignore_errors=True)


def run_nested_base_CoxPH(
    df: pl.DataFrame,
    base_cols: list[str],
    continuous_vars: list[str],
    *,
    event_col: str = "event",
    tstop_col: str = "tstop",
    id_col: str = "DFCI_MRN",
    n_splits: int = 5,
    max_iter: int = 1000,
    n_jobs: int | None = None,
    holdout_only: bool = False,
    time_evals: tuple[float, float] = (5, 95),
) -> NestedResult:
    """Unpenalized base Cox model on the same outer folds as ``run_nested_CoxPH``.

    ``val_df`` is the 5-fold CV of the hold-out training set (one row of fold means), matching
    what the penalized model reports for its selected pair.
    """
    df = _valid_rows(df, event_col, tstop_col)
    cols = list(dict.fromkeys(base_cols + continuous_vars))
    df = df.filter(pl.all_horizontal([pl.col(c).cast(pl.Float64, strict=False).is_finite() for c in cols]))
    event = df[event_col].cast(pl.Float64).to_numpy().astype(bool)
    time_ = df[tstop_col].cast(pl.Float64).to_numpy()
    ids = df[id_col].to_numpy() if id_col in df.columns else np.arange(df.height)
    n = df.height
    outers = outer_splits(event, n_splits, holdout_only=holdout_only)
    inner0 = inner_splits(event, outers[0][0], n_splits)
    times0 = evaluation_times(time_[outers[0][0]], time_evals)

    store = _store_dir(n * len(cols) * 4)
    try:
        path = os.path.join(store, "X.npy")
        np.save(path, df.select(cols).to_numpy().astype(np.float32, copy=False))
        design = _make_design(path, cols, set(cols), continuous_vars)
        jobs = [("outer", o, tr, te) for o, (tr, te) in enumerate(outers)]
        jobs += [("inner", f, tr, va) for f, (tr, va) in enumerate(inner0)]
        workers = resolve_workers(n_jobs, len(jobs), len(outers[0][0]), len(cols))
        results = _run((joblib.delayed(_unpenalized_task)(design, event, time_, tr, ev, max_iter, (kind, k))
                        for kind, k, tr, ev in jobs), workers,
                       resolve_workers(n_jobs, 2 * n_splits * n_splits, n, 0, shared_bytes=df.estimated_size()))
    finally:
        shutil.rmtree(store, ignore_errors=True)

    by_tag = {res["tag"]: res for res in results}
    scores = np.full(n, np.nan)
    fold_of = np.full(n, -1, dtype=np.int32)
    fold_rows, curve0, c0, auc0 = [], np.full(len(times0), np.nan), np.nan, np.nan
    for o, (train, test) in enumerate(outers):
        res = by_tag[("outer", o)]
        c_index = mean_auc_t = np.nan
        if res["lp"] is None:
            logger.warning("Base model failed on outer fold %d: %s", o, res["error"])
        else:
            y_tr, y_te = _make_surv_array(event[train], time_[train]), _make_surv_array(event[test], time_[test])
            c_index, mean_auc_t, curve = _score(y_tr, y_te, res["lp"], evaluation_times(time_[train], time_evals))
            scores[test] = res["lp"]
            if o == 0:
                curve0, c0, auc0 = curve, c_index, mean_auc_t
        fold_of[test] = o
        fold_rows.append({"outer_fold": o, "n_train": int(len(train)), "n_test": int(len(test)),
                          "n_test_events": int(event[test].sum()),
                          "test_c_index": c_index, "test_mean_auc(t)": mean_auc_t})

    cv_c, cv_auc = [], []
    for f, (tr, va) in enumerate(inner0):
        res = by_tag[("inner", f)]
        if res["lp"] is None:
            logger.warning("Base model failed on CV fold %d: %s", f, res["error"])
            cv_c.append(np.nan), cv_auc.append(np.nan)
            continue
        c_index, mean_auc_t, _ = _score(_make_surv_array(event[tr], time_[tr]),
                                        _make_surv_array(event[va], time_[va]), res["lp"], times0)
        cv_c.append(c_index), cv_auc.append(mean_auc_t)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        cv_mean_c, cv_mean_auc = float(np.nanmean(cv_c)), float(np.nanmean(cv_auc))

    test_df = pl.DataFrame({
        "mean_c_index": [c0], "mean_auc(t)": [auc0], "mean_ibs": [None],
        "auc_eval_times": [_json(times0)], "auc_curve": [_json(curve0)],
        "n_train": [int(len(outers[0][0]))], "n_test": [int(len(outers[0][1]))],
        "n_test_events": [int(event[outers[0][1]].sum())],
    }, schema_overrides={"mean_ibs": pl.Float64})
    val_df = pl.DataFrame({
        "mean_c_index": [cv_mean_c], "mean_auc(t)": [cv_mean_auc], "mean_ibs": [None],
        "auc_eval_times": [_json(times0)],
        "fold_aucs": [_json(cv_auc)], "fold_c_indices": [_json(cv_c)],
    }, schema_overrides={"mean_ibs": pl.Float64})
    id_name = id_col if id_col in df.columns else "index"
    scored = np.isfinite(scores)
    risk_scores = pl.DataFrame({id_name: ids[scored], "outer_fold": fold_of[scored],
                                "risk_score": scores[scored]})
    train0 = outers[0][0]
    ipcw_rows = [_reference_row("test", None, ids[train0], event[train0], time_[train0])]
    ipcw_rows += [_reference_row("cv", f, ids[tr], event[tr], time_[tr]) for f, (tr, _va) in enumerate(inner0)]
    return NestedResult(test_df, val_df, risk_scores, pl.DataFrame(fold_rows), pl.DataFrame(ipcw_rows))
