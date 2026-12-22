"""Pre-compute inputs for Figure 3 (six-modality comparison, including somatic).

Writes to FIGURE_DATA_DIR:
- fig3_modality_cindex.csv        scheme, event, modality, cindex, auc  (both metrics side by side;
                                  auc is the sibling mean_auc(t) column from the same {mod}_test.csv)
- fig3_modality_avg_rank_cindex.csv   modality, mean_rank, sem_rank, n_events  (ranked by cindex)
- fig3_modality_ranks_long_cindex.csv scheme, event, modality, rank  (per-endpoint, cindex-ranked)
                                  (supports the Friedman test across modalities using C-index)
- fig3_joint_betas.csv            scheme, event, fit_variant, modality, beta, se, hr, p_value, n, n_events
"""

from __future__ import annotations

import logging
import os

# The joint Cox refits fan out over schemes (see _map_schemes), so several
# lifelines fits run concurrently in-process. Each would otherwise size its BLAS
# pool to the whole machine, and some cluster nodes advertise more CPUs than the
# precompiled OpenBLAS build supports -- which segfaults while allocating thread
# metadata rather than raising. Cap before NumPy/lifelines initialize a BLAS
# runtime. Kept in sync with the identical block in figure4.py.
_BLAS_THREAD_LIMIT = 8
for _thread_var in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    try:
        _configured_threads = int(os.environ.get(_thread_var, _BLAS_THREAD_LIMIT))
    except ValueError:
        _configured_threads = _BLAS_THREAD_LIMIT + 1
    if not 1 <= _configured_threads <= _BLAS_THREAD_LIMIT:
        os.environ[_thread_var] = str(_BLAS_THREAD_LIMIT)
    else:
        os.environ.setdefault(_thread_var, str(_BLAS_THREAD_LIMIT))

from concurrent.futures import ThreadPoolExecutor
from functools import reduce

import numpy as np
import pandas as pd
import polars as pl
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError
from sklearn.preprocessing import StandardScaler

from figures.io import save_figure_data
from figures.prep.parallel import process_pool, resolve_workers
from pipelines.training.slurm_array_utils import get_events_from_df
from anchors import MULTIMODAL_ANCHOR
from schemes import (feature_comps_root, feature_held_out_dir, feature_held_out_root,
                     load_embedding_prediction_df)
from shared.palette import MODALITY_ORDER
from shared.polars_utils import filter_finite_rows

SCHEMES = ["death_met", "icd3_post", "icd4_post", "phecode_post"]
DEATH_SCHEME = "death_met"    # scheme for the correlation heatmap

logger = logging.getLogger(__name__)

MAX_WORKERS_FALLBACK = 4      # == len(SCHEMES); more workers than schemes buys nothing

MODALITY_CINDEX_COLUMNS = ["scheme", "event", "modality", "cindex", "auc"]
MODALITY_AVG_RANK_COLUMNS = ["modality", "mean_rank", "sem_rank", "n_events"]
MODALITY_RANKS_LONG_COLUMNS = ["scheme", "event", "modality", "rank"]
JOINT_BETA_COLUMNS = [
    "scheme", "event", "fit_variant", "modality",
    "beta", "se", "hr", "p_value", "n", "n_events",
]
RISK_SCORE_CORR_COLUMNS = ["modality", *MODALITY_ORDER, "n_patients"]


def _resolve_n_jobs() -> int:
    """Concrete worker count for the per-scheme fan-out.

    Mirrors run_IPTW_analysis._resolve_n_jobs: prefer the SLURM allocation over
    the machine's core count, which on a shared node is far more than the job
    was given. FIG3_N_JOBS overrides both. Capped at the scheme count.
    """
    for var in ("FIG3_N_JOBS", "SLURM_CPUS_PER_TASK"):
        raw = os.getenv(var)
        if raw:
            try:
                value = int(raw)
            except ValueError:
                logger.warning("%s=%r is not an integer; ignoring", var, raw)
                continue
            if value > 0:
                return min(value, MAX_WORKERS_FALLBACK)
    return min(os.cpu_count() or 1, MAX_WORKERS_FALLBACK)


def _map_schemes(fn, label: str) -> list[pl.DataFrame]:
    """Run `fn` over SCHEMES concurrently, preserving SCHEMES order in the result.

    Threads, not processes: the work is polars IO (read_parquet/read_csv) and
    lifelines fits, both of which release the GIL. Processes would re-import
    polars and re-read every parquet per worker for no gain. Ordered output
    keeps the concatenated CSVs byte-identical to the serial version.

    A scheme that raises is logged and contributes nothing, matching the
    serial behaviour of the per-scheme helpers, which already swallow their own
    expected failures — one bad scheme must not lose the other three.
    """
    n_workers = min(_resolve_n_jobs(), len(SCHEMES))
    if n_workers <= 1:
        results = []
        for scheme in SCHEMES:
            try:
                results.append(fn(scheme))
            except Exception:
                logger.exception("  [%s/%s] failed; skipping scheme", label, scheme)
        return results

    print(f"  [{label}] {len(SCHEMES)} scheme(s) across {n_workers} worker(s)")
    with ThreadPoolExecutor(max_workers=n_workers,
                            thread_name_prefix=f"fig3-{label}") as pool:
        futures = [(scheme, pool.submit(fn, scheme)) for scheme in SCHEMES]
        results = []
        for scheme, future in futures:
            try:
                results.append(future.result())
            except Exception:
                logger.exception("  [%s/%s] failed; skipping scheme", label, scheme)
    return results


def _modality_cindex(scheme: str) -> pl.DataFrame:
    root = feature_comps_root(scheme)
    events = sorted(os.listdir(root)) if os.path.isdir(root) else []
    rows = []
    n_failed = 0
    for ev in events:
        d = os.path.join(root, ev)
        for mod in MODALITY_ORDER:
            fp = os.path.join(d, f"{mod}_test.csv")
            if not os.path.exists(fp):
                continue
            try:
                _df = pl.read_csv(fp)
                if _df.is_empty():
                    raise IndexError("empty test metrics file")
                row = _df.row(0, named=True)
                rows.append({
                    "scheme": scheme, "event": ev, "modality": mod,
                    "cindex": row["mean_c_index"], "auc": row["mean_auc(t)"],
                })
            except (KeyError, IndexError, pl.exceptions.NoDataError, pl.exceptions.ComputeError) as e:
                print(f"  [{ev}:{mod}] failed to load test metrics — {type(e).__name__}: {e}")
                n_failed += 1
                continue
    if n_failed:
        print(f"  total skipped: {n_failed}")
    if rows:
        return pl.DataFrame(rows).select(MODALITY_CINDEX_COLUMNS)
    return pl.DataFrame(schema={c: pl.Float64 for c in MODALITY_CINDEX_COLUMNS})


def _joint_event_frames(scheme: str):
    """Yield (event, merged, risk_cols) for each endpoint with >= 2 modality scores.

    `merged` holds DFCI_MRN, the modality risk scores, the event flag and time,
    restricted to rows finite in all of them with positive time.
    """
    risk_root = feature_held_out_root(scheme)
    if not os.path.isdir(risk_root):
        print(f"  missing {risk_root}; skipping joint refit")
        return
    try:
        tte_df = load_embedding_prediction_df(scheme, MULTIMODAL_ANCHOR, outcomes_only=True)
    except FileNotFoundError as exc:
        print(f"  {scheme}: cannot load embedding prediction df ({exc})")
        return
    available_events = sorted(set(get_events_from_df(tte_df)))
    for event in available_events:
        event_dir = os.path.join(risk_root, event)
        if not os.path.isdir(event_dir):
            continue
        risk_dfs = []
        for mod in MODALITY_ORDER:
            fp = os.path.join(event_dir, f"{mod}_risk_scores.csv")
            if not os.path.exists(fp):
                continue
            d = pl.read_csv(fp)
            risk_col = f"{mod}_risk_score"
            if risk_col not in d.columns and "risk_score" in d.columns:
                d = d.rename({"risk_score": risk_col})
            if risk_col not in d.columns:
                continue
            risk_dfs.append(d.select(["DFCI_MRN", risk_col]).unique(subset=["DFCI_MRN"]))
        if len(risk_dfs) < 2:
            continue
        merged = reduce(lambda l, r: l.join(r, on="DFCI_MRN", how="inner"), risk_dfs)
        keep = ["DFCI_MRN", event, f"tt_{event}"]
        if not set(keep).issubset(tte_df.columns):
            continue
        merged = merged.join(tte_df.select(keep), on="DFCI_MRN", how="inner")
        risk_cols = [c for c in merged.columns if c.endswith("_risk_score")]
        # Drop rows with NaN in *any* feature or in event/time. The per-modality
        # held-out risk-score files don't all cover the same patients (their
        # outer join can leave NaNs for partially-overlapping cohorts), and
        # lifelines refuses NaNs outright.
        merged = filter_finite_rows(
            merged, risk_cols + [event, f"tt_{event}"]
        ).filter(pl.col(f"tt_{event}") > 0)
        yield event, merged, risk_cols


def _fit_joint_cox(merged: pl.DataFrame, risk_cols: list[str], *, scheme: str,
                   event: str, tag: str = "") -> list[dict[str, object]]:
    """Fit the standardized joint Cox model (unpenalized and ridge) on `merged`.

    Returns JOINT_BETA_COLUMNS rows; empty when the slice is too small (n < 20,
    < 5 events or < 5 non-events), has < 2 non-constant modalities, or every
    fit fails. `tag` only labels log lines (e.g. a cancer type).
    """
    label = f"{scheme}/{event}" + (f"/{tag}" if tag else "")
    # Drop constant risk-score columns within this event slice; a feature
    # with zero variance breaks StandardScaler and makes the Cox design
    # matrix singular.
    constant_cols = [c for c in risk_cols if merged[c].n_unique() <= 1]
    if constant_cols:
        print(f"  [{label}] dropping constant risk columns: {constant_cols}")
        merged = merged.drop(constant_cols)
        risk_cols = [c for c in risk_cols if c not in constant_cols]
    if len(risk_cols) < 2:
        return []
    n = len(merged)
    n_events = int(merged[event].sum()) if n else 0
    if n < 20 or n_events < 5 or n - n_events < 5:
        return []
    try:
        X = StandardScaler().fit_transform(merged.select(risk_cols).cast(pl.Float64).to_numpy())
    except ValueError as exc:
        print(f"  [{label}] standardize failed: {exc}")
        return []
    if not np.isfinite(X).all():
        print(f"  [{label}] non-finite values after standardize; skipping")
        return []
    fit_df = pd.DataFrame(X, columns=risk_cols)
    fit_df[event] = merged[event].cast(pl.Int64).to_numpy()
    fit_df[f"tt_{event}"] = merged[f"tt_{event}"].cast(pl.Float64).to_numpy()
    rows: list[dict[str, object]] = []
    # The unpenalized model is the inferential/reporting analysis. Ridge is
    # retained explicitly as a sensitivity variant and is never substituted
    # for a failed unpenalized fit.
    for fit_variant, penalizer in (("unpenalized", 0.0), ("ridge_0.01", 1e-2)):
        cph = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
        try:
            cph.fit(fit_df, duration_col=f"tt_{event}", event_col=event)
        except (ConvergenceError, TypeError, ValueError,
                np.linalg.LinAlgError) as exc:
            print(f"  [{label}/{fit_variant}] CoxPH refit failed: "
                  f"{type(exc).__name__}: {exc}")
            continue
        summary = cph.summary
        if (summary["coef"].abs() > 5).any():
            offenders = summary.loc[summary["coef"].abs() > 5, "coef"].to_dict()
            print(f"  [{label}/{fit_variant}] dropping pathological fit: {offenders}")
            continue
        for risk_col, srow in summary.iterrows():
            rows.append({
                "scheme": scheme, "event": event, "fit_variant": fit_variant,
                "modality": str(risk_col).replace("_risk_score", ""),
                "beta": float(srow["coef"]), "se": float(srow["se(coef)"]),
                "hr": float(srow["exp(coef)"]), "p_value": float(srow["p"]),
                "n": n, "n_events": n_events,
            })
    return rows


def _fit_joint_cox_later(pool, merged: pl.DataFrame, risk_cols: list[str], **kwargs):
    """Start one joint Cox fit on `pool` (or run it now when pool is None).

    Returns a zero-argument callable giving the fit's rows, so callers can queue
    every fit before waiting on any and still collect them in submission order.
    """
    if pool is None:
        rows = _fit_joint_cox(merged, risk_cols, **kwargs)
        return lambda: rows
    return pool.submit(_fit_joint_cox, merged, risk_cols, **kwargs).result


def _joint_betas(scheme: str, pool=None) -> pl.DataFrame:
    """Refit the joint Cox model per (scheme, event) so we have p-values.

    The held-out modality risk scores are produced at training time by
    `run_feature_comp_task.py` (written under `<scheme>/held_out_risk_scores/`).
    sksurv's `CoxPHSurvivalAnalysis` does not expose SEs, so for Fig 3A we redo
    the joint fit here with `lifelines.CoxPHFitter` on the same merged inputs
    (held-out modality risk scores × event surv data), standardizing features.
    """
    fits = [_fit_joint_cox_later(pool, merged, risk_cols, scheme=scheme, event=event)
            for event, merged, risk_cols in _joint_event_frames(scheme)]
    return _collect_pooled(fits)


def _collect_pooled(fits):
    rows: list[dict[str, object]] = [row for fit in fits for row in fit()]
    if rows:
        return pl.DataFrame(rows).select(JOINT_BETA_COLUMNS)
    return pl.DataFrame(schema={c: pl.Float64 for c in JOINT_BETA_COLUMNS})


def _modality_cindex_all() -> pl.DataFrame:
    frames = [f for f in _map_schemes(_modality_cindex, "cindex") if not f.is_empty()]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame(schema={c: pl.Float64 for c in MODALITY_CINDEX_COLUMNS})


def _joint_betas_all(n_jobs: int | None = None) -> pl.DataFrame:
    # Scheme threads read inputs and queue fits; the fits themselves (GIL-bound
    # lifelines) run on one shared process pool across all schemes.
    with process_pool(resolve_workers(n_jobs)) as pool:
        results = _map_schemes(lambda scheme: _joint_betas(scheme, pool), "betas")
    frames = [f for f in results if not f.is_empty()]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame(schema={c: pl.Float64 for c in JOINT_BETA_COLUMNS})


def _complete_case_rank_matrix(metrics_df: pl.DataFrame, value_col: str):
    """Shared pivot+rank helper for _modality_avg_rank / _modality_ranks_long.

    Returns (scheme_event_df, modalities, ranks_2d) where ranks_2d is an
    (n_endpoints x n_modalities) numpy array of average ranks (1 = best),
    or (None, [], None) if there are no rankable endpoints.

    Complete-case ranking intentionally requires every modality present in the
    prepared metrics, including somatic. This can make the endpoint intersection
    small while somatic feature-comparison jobs are incomplete, but silently
    removing somatic would make Figure 3 report a different modality set. The
    coverage diagnostic below makes unfinished upstream work explicit.
    """
    mat = metrics_df.pivot(on="modality", index=["scheme", "event"], values=value_col, aggregate_function="mean")
    present = [m for m in MODALITY_ORDER if m in mat.columns]
    absent = [m for m in MODALITY_ORDER if m not in mat.columns]
    if absent:
        print(f"  [{value_col}] no data at all for {absent}")
    if not present:
        return None, [], None

    modalities = present
    finite = mat.select([
        pl.col(m).cast(pl.Float64, strict=False).is_finite().fill_null(False).alias(m)
        for m in modalities
    ])
    coverage = {m: int(finite[m].sum()) for m in modalities}
    print(f"  [{value_col}] modality coverage over {mat.height} endpoints: "
          + ", ".join(f"{m} {coverage[m]}" for m in modalities))

    key_df = mat.select(["scheme", "event"])
    mat = mat.select(modalities)
    # `is_finite()` is null where the pivot left a null, so fill to False: a
    # missing modality means the endpoint is not complete-case. Keeping the mask
    # a null-free Boolean Series also keeps it usable as a `filter` predicate.
    complete_mask = mat.select(
        pl.all_horizontal([
            pl.col(m).cast(pl.Float64, strict=False).is_finite().fill_null(False)
            for m in modalities
        ]).alias("_ok")
    )["_ok"]
    n_total, n_complete = mat.height, int(complete_mask.sum())
    if n_complete < n_total:
        # Name the modalities responsible, not just the count: with several
        # partially-covered modalities the endpoint loss is otherwise
        # untraceable back to which feature-comp tasks need re-running.
        blame = {
            m: int(mat.select(
                pl.col(m).cast(pl.Float64, strict=False).is_finite().fill_null(False)
            ).to_series().not_().sum())
            for m in modalities
        }
        blame = {m: k for m, k in sorted(blame.items(), key=lambda kv: -kv[1]) if k}
        print(f"  [{value_col}] complete-case: {n_complete}/{n_total} endpoints retained; "
              f"missing-by-modality: {blame}")
    if not complete_mask.any():
        print(f"  [{value_col}] no endpoint has every present modality; nothing to rank")
        return None, [], None
    key_df = key_df.filter(complete_mask)
    values = mat.filter(complete_mask).to_numpy()

    # Higher value -> better -> rank 1; ties share the average rank.
    order = np.argsort(-values, axis=1, kind="mergesort")
    ranks = np.empty_like(values, dtype=float)
    for i in range(values.shape[0]):
        row = values[i]
        row_order = order[i]
        sorted_vals = row[row_order]
        pos = np.arange(1, len(row) + 1, dtype=float)
        # average rank for ties
        avg_pos = pos.copy()
        j = 0
        while j < len(sorted_vals):
            k = j
            while k + 1 < len(sorted_vals) and sorted_vals[k + 1] == sorted_vals[j]:
                k += 1
            avg_pos[j:k + 1] = pos[j:k + 1].mean()
            j = k + 1
        ranks[i, row_order] = avg_pos
    return key_df, modalities, ranks


def _modality_avg_rank(metrics_df: pl.DataFrame, value_col: str = "cindex") -> pl.DataFrame:
    """Average performance rank per modality across endpoints.

    For each (scheme, event) endpoint, rank the modalities by `value_col` (cindex or
    auc; 1 = best); average those ranks per modality. Restricted to *complete-case*
    endpoints where every modality in MODALITY_ORDER has a value, so all averages
    rank the same set.
    """
    if metrics_df.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in MODALITY_AVG_RANK_COLUMNS})

    _key_df, modalities, ranks = _complete_case_rank_matrix(metrics_df, value_col)
    if ranks is None:
        return pl.DataFrame(schema={c: pl.Float64 for c in MODALITY_AVG_RANK_COLUMNS})

    n_events = ranks.shape[0]
    out = pl.DataFrame({
        "modality": modalities,
        "mean_rank": [float(ranks[:, i].mean()) for i in range(len(modalities))],
        "sem_rank": [float(ranks[:, i].std(ddof=1) / np.sqrt(n_events)) if n_events > 1 else 0.0
                     for i in range(len(modalities))],
        "n_events": [n_events] * len(modalities),
    })
    return out.select(MODALITY_AVG_RANK_COLUMNS)


def _modality_ranks_long(metrics_df: pl.DataFrame, value_col: str = "cindex") -> pl.DataFrame:
    """Per-endpoint modality ranks (1 = best) by `value_col`, complete-case only.

    Long-format companion to _modality_avg_rank's aggregated mean/SEM, so the
    R tier can run a Friedman test (repeated measures across modalities, one
    block per endpoint) for Fig 3C.
    """
    if metrics_df.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in MODALITY_RANKS_LONG_COLUMNS})

    key_df, modalities, ranks = _complete_case_rank_matrix(metrics_df, value_col)
    if ranks is None:
        return pl.DataFrame(schema={c: pl.Float64 for c in MODALITY_RANKS_LONG_COLUMNS})

    ranks_df = key_df.with_columns([
        pl.Series(m, ranks[:, i]) for i, m in enumerate(modalities)
    ])
    out = ranks_df.unpivot(
        index=["scheme", "event"], on=modalities, variable_name="modality", value_name="rank",
    )
    return out.select(MODALITY_RANKS_LONG_COLUMNS)


def _risk_score_corr(scheme: str, event: str = "death") -> pl.DataFrame:
    risk_dir = feature_held_out_dir(scheme, event)
    dfs = []
    for mod in MODALITY_ORDER:
        fp = os.path.join(risk_dir, f"{mod}_risk_scores.csv")
        if not os.path.exists(fp):
            print(f"  missing {fp}")
            continue
        d = pl.read_csv(fp)
        risk_col = f"{mod}_risk_score"
        if risk_col not in d.columns and "risk_score" in d.columns:
            d = d.rename({"risk_score": risk_col})
        dfs.append(d.select(["DFCI_MRN", risk_col]))
    if not dfs:
        return pl.DataFrame(schema={c: pl.Float64 for c in RISK_SCORE_CORR_COLUMNS})
    merged = reduce(lambda l, r: l.join(r, on="DFCI_MRN", how="inner"), dfs)
    cols = [c for c in merged.columns if c.endswith("_risk_score")]
    merged = filter_finite_rows(merged, cols)
    if merged.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in RISK_SCORE_CORR_COLUMNS})
    corr_mat = np.corrcoef(merged.select(cols).to_numpy(), rowvar=False)
    mod_names = [c.replace("_risk_score", "") for c in cols]
    out = pl.DataFrame({"modality": mod_names})
    out = out.with_columns([
        pl.Series(mod_names[i], corr_mat[:, i]) for i in range(len(mod_names))
    ])
    out = out.with_columns(pl.lit(len(merged)).alias("n_patients"))
    # Enforce stable schema: always emit all MODALITY_ORDER columns, NaN where
    # the modality risk-score file was missing for this scheme/event.
    missing = [c for c in RISK_SCORE_CORR_COLUMNS if c not in out.columns]
    if missing:
        out = out.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in missing])
    return out.select(RISK_SCORE_CORR_COLUMNS)


def main(include_within=False) -> None:
    if include_within:
        from figures.prep.within_cancer_joint import prepare_combined_joint
    # Start the joint refits while preparing the C-index ranks. Each refit
    # already fans out over schemes; the removed correlation panel needs no work.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fig3-main") as pool:
        betas_future = pool.submit(prepare_combined_joint if include_within else _joint_betas_all)
        metrics_all = _modality_cindex_all()

        save_figure_data(metrics_all, "fig3_modality_cindex.csv")
        for value_col, tag in [("cindex", "cindex")]:
            save_figure_data(_modality_avg_rank(metrics_all, value_col),
                              f"fig3_modality_avg_rank_{tag}.csv")
            save_figure_data(_modality_ranks_long(metrics_all, value_col),
                              f"fig3_modality_ranks_long_{tag}.csv")
        result = betas_future.result()
        if include_within:
            result, betas, fits = result
            save_figure_data(betas, "fig3_within_cancer_joint_betas.csv")
            save_figure_data(fits, "fig3_within_cancer_joint_fits.csv")
        save_figure_data(result, "fig3_joint_betas.csv")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-within", action="store_true")
    main(parser.parse_args().include_within)
