"""Refit the Figure 3 joint Cox model within each selected cancer type.

Unlike figures.prep.within_cancer, which evaluates the pooled models inside each
cancer type, this refits the joint model: per (scheme, event, cancer type), the
held-out modality risk scores are standardized within the cancer type and entered
together into a lifelines Cox model, with the same inputs, eligibility rules
(n >= 20, >= 5 events, >= 5 non-events, >= 2 non-constant modalities), variants
(unpenalized; ridge_0.01) and pathological-fit guard as fig3_joint_betas.csv.
Only SELECTED_CANCER_TYPES (shared/palette.json) are fitted.

Writes to FIGURE_DATA_DIR:
- fig3_within_cancer_joint_betas.csv  cancer_type + fig3_joint_betas.csv columns
- fig3_within_cancer_joint_fits.csv   scheme, event, cancer_type, n, n_events,
                                      n_modalities, status (fitted / not_fitted /
                                      no_patients); one row per attempted stratum
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from config import FEATURE_PATH
from figures.io import save_figure_data
from figures.prep.figure3 import (
    JOINT_BETA_COLUMNS, _collect_pooled, _fit_joint_cox_later, _joint_betas, _joint_event_frames,
    _map_schemes,
)
from figures.prep.parallel import process_pool, resolve_workers
from figures.prep.within_cancer import _load_cancer_types
from shared.palette import SELECTED_CANCER_TYPES

logger = logging.getLogger(__name__)

WITHIN_CANCER_JOINT_BETA_COLUMNS = ["cancer_type", *JOINT_BETA_COLUMNS]
FIT_SCHEMA = {
    "scheme": pl.String, "event": pl.String, "cancer_type": pl.String,
    "n": pl.Int64, "n_events": pl.Int64, "n_modalities": pl.Int64, "status": pl.String,
}
BETA_SCHEMA = {
    "cancer_type": pl.String, "scheme": pl.String, "event": pl.String,
    "fit_variant": pl.String, "modality": pl.String, "beta": pl.Float64,
    "se": pl.Float64, "hr": pl.Float64, "p_value": pl.Float64,
    "n": pl.Int64, "n_events": pl.Int64,
}


def _selected_cancer_labels() -> pl.DataFrame:
    """DFCI_MRN -> uppercase CANCER_GROUP code, restricted to the selected types."""
    cancer = _load_cancer_types(Path(FEATURE_PATH) / "cancer_type_df.csv.gz")
    return cancer.select(
        "DFCI_MRN", pl.col("cancer_type").str.to_uppercase().alias("cancer_type"),
    ).filter(pl.col("cancer_type").is_in(list(SELECTED_CANCER_TYPES)))


def within_cancer_joint_betas(
    scheme: str, cancer: pl.DataFrame, pool=None, *, pooled=None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Joint Cox betas and per-stratum fit status for one scheme.

    With a process pool, every (event, cancer type) fit is queued before any is
    collected; results are gathered in the serial order.
    """
    pending = []
    for event, merged, risk_cols in _joint_event_frames(scheme):
        if pooled is not None:
            pooled.append(_fit_joint_cox_later(pool, merged, risk_cols, scheme=scheme, event=event))
        merged = merged.with_columns(pl.col("DFCI_MRN").cast(pl.String).str.strip_chars())
        labelled = merged.join(cancer, on="DFCI_MRN", how="inner", validate="1:1")
        for cancer_type in SELECTED_CANCER_TYPES:
            stratum = labelled.filter(pl.col("cancer_type") == cancer_type)
            n_events = int(stratum[event].sum()) if stratum.height else 0
            fit = (_fit_joint_cox_later(pool, stratum, risk_cols, scheme=scheme, event=event,
                                        tag=cancer_type)
                   if stratum.height else (lambda: []))
            pending.append((event, cancer_type, stratum.height, n_events, fit))
    betas: list[dict[str, object]] = []
    fits: list[dict[str, object]] = []
    for event, cancer_type, n, n_events, fit in pending:
        rows = fit()
        betas.extend({"cancer_type": cancer_type, **row} for row in rows)
        fits.append({
            "scheme": scheme, "event": event, "cancer_type": cancer_type,
            "n": n, "n_events": n_events,
            "n_modalities": len({row["modality"] for row in rows}),
            "status": ("fitted" if rows else "not_fitted") if n else "no_patients",
        })
    return (pl.DataFrame(betas, schema=BETA_SCHEMA).select(WITHIN_CANCER_JOINT_BETA_COLUMNS),
            pl.DataFrame(fits, schema=FIT_SCHEMA))


def prepare_within_cancer_joint(n_jobs: int | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    cancer = _selected_cancer_labels()
    with process_pool(resolve_workers(n_jobs)) as pool:
        results = _map_schemes(lambda scheme: within_cancer_joint_betas(scheme, cancer, pool),
                               "within-cancer betas")
    return _combine_strata(results)


def prepare_combined_joint(n_jobs=None):
    """Submit pooled and stratified fits from each joined table in one pass.

    The two analyses fail independently, as when they run separately: a scheme whose
    within-cancer refits raise still contributes its pooled betas (refitted on their own,
    since the shared pass may have queued only some of its events), and a scheme whose pooled
    fits raise still contributes its within-cancer rows. One bad scheme never loses another.
    """
    cancer = _selected_cancer_labels()
    no_pooled = _collect_pooled([])
    no_strata = (pl.DataFrame(schema=BETA_SCHEMA), pl.DataFrame(schema=FIT_SCHEMA))

    def pooled_or_empty(collect, scheme):
        try:
            return collect()
        except Exception:
            logger.exception("  [betas/%s] failed; skipping scheme", scheme)
            return no_pooled

    with process_pool(resolve_workers(n_jobs)) as pool:
        def fit(scheme):
            jobs = []
            try:
                strata = within_cancer_joint_betas(scheme, cancer, pool, pooled=jobs)
            except Exception:
                logger.exception("  [within-cancer betas/%s] failed; skipping scheme "
                                 "(its pooled betas are refitted on their own)", scheme)
                return pooled_or_empty(lambda: _joint_betas(scheme, pool), scheme), no_strata
            return pooled_or_empty(lambda: _collect_pooled(jobs), scheme), strata

        results = _map_schemes(fit, "pooled and within-cancer betas")
    frames = [pooled for pooled, _ in results if not pooled.is_empty()]
    pooled = pl.concat(frames, how="diagonal_relaxed") if frames else no_pooled
    return pooled, *_combine_strata([strata for _, strata in results])


def _combine_strata(results):
    betas = [b for b, _ in results if not b.is_empty()]
    fits = [f for _, f in results if not f.is_empty()]
    return (pl.concat(betas) if betas else pl.DataFrame(schema=BETA_SCHEMA),
            pl.concat(fits) if fits else pl.DataFrame(schema=FIT_SCHEMA))


def main() -> None:
    betas, fits = prepare_within_cancer_joint()
    save_figure_data(betas, "fig3_within_cancer_joint_betas.csv")
    save_figure_data(fits, "fig3_within_cancer_joint_fits.csv")


if __name__ == "__main__":
    main()
