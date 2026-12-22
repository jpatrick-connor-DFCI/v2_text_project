"""Pre-compute inputs for Figure 2 (text vs base full-cohort prediction).

Writes to FIGURE_DATA_DIR:
- fig2_full_cohort_metrics.csv      scheme, event, event_lbl, phecode_id, phecode_ids,
                                    top_hit_eligible, text_cindex, base_cindex,
                                    text_auc, base_auc  (event_lbl is a human-readable description:
                                    "Death" for death_met/death, "Mets: <site>" for other death_met
                                    events, the cohort diagnosis name for icd3_post/icd4_post codes
                                    (with survival.find_icd_code as fallback), and a cohort
                                    diagnosis name mapped to each phecode_post code (with
                                    code_data/phecode_descriptions.csv as fallback; raw code if both
                                    miss). phecode_id identifies each
                                    row's underlying condition — the event itself for phecode_post,
                                    a representative mapped phecode (via
                                    code_data/icd10_to_phecode_mapping.csv) for
                                    icd3_post/icd4_post, else NA. Deduplication uses the complete
                                    set of mapped phecodes serialized in phecode_ids, not only the
                                    representative display column, so duplicate conditions are not
                                    annotated under two schemes.)
- fig2_km_stage_vs_risk.csv         DFCI_MRN, tt_death, death, text_risk_score, stage_group,
                                    stage_ordinal, risk_quartile   (known-stage cohort)
- fig2_stage_vs_risk_cindex.csv     predictor, cindex, n   (stage ordinal vs text risk score, OS)
- fig2_stage_vs_risk_cindex_by_stage.csv  stage_group, cindex, n   (within-stratum C-index of text
                                    risk score for OS, including pooled I-II; FigS2 annotation)
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
import polars as pl
from sksurv.metrics import concordance_index_censored
from sklearn.linear_model import LogisticRegression

from config import CODE_PATH, COHORT_PATH, RESULTS_PATH, SURV_PATH
from figures.io import save_figure_data
from pipelines.training.slurm_array_utils import filter_event_rows
from schemes import full_cohort_event_dir, full_cohort_risk_dir, list_trained_events, load_embedding_prediction_df
from shared.polars_utils import filter_finite_rows
from shared.stages import STAGE_ORDER, load_stage_map, normalize_stage
from survival import find_icd_code

# code_data/ (CODE_PATH) holds the code lookups this module labels its panels from. They are
# built by `python run_pipeline.py code_lookups` (the R generators in
# pipelines/preprocessing/); this module only reads them. See _initialize_code_lookups().
CODE_LOOKUP_FILES = (
    "icd10_to_phecode_mapping.csv",
    "phecode_descriptions.csv",
)


SCHEMES = ["death_met", "icd3_post", "icd4_post", "phecode_post"]

# Major-stage ordering / ordinal encoding for the stage-vs-risk comparison
STAGE_ORDINAL = {"I": 1, "II": 2, "III": 3, "IV": 4}
RISK_QUARTILE_LABELS = ["Q1", "Q2", "Q3", "Q4"]

FULL_COHORT_METRIC_COLUMNS = [
    "scheme", "event", "event_lbl", "phecode_id", "phecode_ids",
    "top_hit_eligible", "text_cindex", "base_cindex", "text_auc", "base_auc",
]
# Metastatic-site codes get a custom "Mets: <site>" label instead of an ICD lookup.
MET_SITES = {"brainM", "boneM", "adrenalM", "liverM", "lungM", "nodeM", "peritonealM"}

# Code lookups are generated and loaded once at the start of main().
def _normalize_phecode(code: object) -> str | None:
    """Canonicalize phecodes exactly as endpoint generation does."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return None
    value = re.sub(r"[^0-9.]", "", str(code).strip())
    if not value:
        return None
    if value.count(".") > 1:
        left, right = value.split(".", 1)
        value = f"{left}.{right.replace('.', '')}"
    if "." in value:
        left, right = value.split(".", 1)
        left = left.lstrip("0") or "0"
        right = right.rstrip("0")
        value = left if not right else f"{left}.{right}"
    else:
        value = value.lstrip("0") or "0"
    return value


def _normalize_icd10(code: object) -> str | None:
    """Return the uppercase, undotted ICD-10-CM representation."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return None
    value = re.sub(r"[^A-Z0-9]", "", str(code).strip().upper())
    return value or None


def _lookup_columns(df: pl.DataFrame, *required: str) -> list[str]:
    """Resolve lookup-table columns without depending on capitalization."""
    available = {str(col).strip().lower(): col for col in df.columns}
    missing = [col for col in required if col.lower() not in available]
    if missing:
        raise ValueError(
            f"Missing columns {missing}; available columns: {list(df.columns)}"
        )
    return [available[col.lower()] for col in required]


def _load_icd_descriptions() -> dict[str, str]:
    """Load ICD-10-CM names from the cohort used to build the endpoints.

    The timestamped cohort file carries the diagnosis name alongside every code,
    making it the primary authority for exactly the codes in these figures. This
    also covers newer codes such as R05.1 that older third-party catalogs miss.
    """
    path = os.path.join(COHORT_PATH, "timestamped_icd_info.parquet")
    if not os.path.exists(path):
        print(f"  [ICD labels] {path} not found — package lookup only")
        return {}

    out: dict[str, str] = {}
    try:
        icd_df = pl.read_parquet(path)
        code_col, description_col = _lookup_columns(
            icd_df, "DIAGNOSIS_ICD10_CD", "DIAGNOSIS_ICD10_NM"
        )
        for raw_code, raw_description in zip(
            icd_df[code_col].to_list(), icd_df[description_col].to_list()
        ):
            code = _normalize_icd10(raw_code)
            description = (
                "" if raw_description is None else str(raw_description).strip()
            )
            if code and description:
                out.setdefault(code, description)
    except (OSError, ValueError) as exc:
        print(f"  [ICD labels] could not read {path}: {exc} — package lookup only")
        return {}
    return out


def _load_phecode_descriptions() -> dict[str, str]:
    path = os.path.join(CODE_PATH, "phecode_descriptions.csv")
    if not os.path.exists(path):
        print(f"  [phecode labels] {path} not found — phecode events will fall back to raw codes")
        return {}
    df = pl.read_csv(path, infer_schema=False)
    phecode_col, description_col = _lookup_columns(df, "phecode", "description")
    out: dict[str, str] = {}
    for raw_code, raw_description in zip(df[phecode_col].to_list(), df[description_col].to_list()):
        code = _normalize_phecode(raw_code)
        description = (
            "" if raw_description is None else str(raw_description).strip()
        )
        if code and description:
            out.setdefault(code, description)
    return out


def _load_icd10_to_phecode() -> tuple[
    dict[str, frozenset[str]],
    dict[str, str],
    dict[str, frozenset[str]],
]:
    """Load ICD-prefix mappings and phecode labels inferred from mapped ICD names.

    The second result supplies the primary figure label for a phecode directly
    from the original cohort's diagnosis names. The canonical Phecode definition
    table remains a fallback when none of its mapped ICD codes has a cohort name.
    """
    path = os.path.join(CODE_PATH, "icd10_to_phecode_mapping.csv")
    if not os.path.exists(path):
        print(f"  [icd->phecode map] {path} not found — cross-scheme event dedup disabled")
        return {}, {}, {}
    df = pl.read_csv(path, infer_schema=False)
    icd_col, phecode_col = _lookup_columns(df, "icd10_code", "phecode")
    # icd3_post/icd4_post events are level-3/4 ICD prefixes, not full codes; the mapping
    # file is keyed on full codes, so retain every phecode reachable from a mapped
    # code sharing each event prefix.
    out: dict[str, set[str]] = {}
    phecode_cohort_descriptions: dict[str, str] = {}
    phecode_to_icd10: dict[str, set[str]] = {}
    for raw_icd, raw_phecode in zip(df[icd_col].to_list(), df[phecode_col].to_list()):
        icd_code = _normalize_icd10(raw_icd)
        phecode = _normalize_phecode(raw_phecode)
        if not icd_code or not phecode:
            continue
        phecode_to_icd10.setdefault(phecode, set()).add(icd_code)
        icd_description = ICD_DESCRIPTIONS.get(icd_code)
        if icd_description:
            phecode_cohort_descriptions.setdefault(phecode, icd_description)
        for plen in (3, 4):
            prefix = icd_code[:plen]
            if len(prefix) == plen:
                out.setdefault(prefix, set()).add(phecode)
    return (
        {prefix: frozenset(phecodes) for prefix, phecodes in out.items()},
        phecode_cohort_descriptions,
        {phecode: frozenset(codes) for phecode, codes in phecode_to_icd10.items()},
    )


ICD_DESCRIPTIONS: dict[str, str] = {}
PHECODE_DESCRIPTIONS: dict[str, str] = {}
ICD10_TO_PHECODES: dict[str, frozenset[str]] = {}
PHECODE_COHORT_DESCRIPTIONS: dict[str, str] = {}
PHECODE_TO_ICD10: dict[str, frozenset[str]] = {}


def _initialize_code_lookups() -> None:
    """Load all code-description inputs used by Figure 2.

    The lookups themselves are built by the R scripts in pipelines/preprocessing/
    (`python run_pipeline.py code_lookups`). They are static reference data — regenerated only
    on a cohort rebuild or a Phecode package upgrade — so this module reads them and never
    invokes R, keeping the whole Python figure tier runnable without Rscript on PATH.

    Missing lookups are a degraded run, not a failure: labels fall back to raw codes and
    cross-scheme event dedup is disabled. _report_lookup_misses() surfaces the cost at the end
    of the run, so warn loudly here rather than failing.
    """
    missing = [name for name in CODE_LOOKUP_FILES
               if not os.path.exists(os.path.join(CODE_PATH, name))]
    if missing:
        print(
            "  [code lookups] WARNING: missing " + ", ".join(missing)
            + " — falling back to raw codes; run `python run_pipeline.py code_lookups`"
        )

    global ICD_DESCRIPTIONS
    global PHECODE_DESCRIPTIONS
    global ICD10_TO_PHECODES
    global PHECODE_COHORT_DESCRIPTIONS
    global PHECODE_TO_ICD10
    ICD_DESCRIPTIONS = _load_icd_descriptions()
    PHECODE_DESCRIPTIONS = _load_phecode_descriptions()
    (
        ICD10_TO_PHECODES,
        PHECODE_COHORT_DESCRIPTIONS,
        PHECODE_TO_ICD10,
    ) = _load_icd10_to_phecode()

# Hit/miss counts for the two code-description lookups, so a silent raw-code
# fallback (missing CSV, package not installed, or a genuine normalization
# mismatch) is visible in the run log instead of only showing up as an
# unlabeled code in the figure. See _report_lookup_misses(), called at the
# end of this script.
_ICD_LOOKUP_STATS = {"hit": 0, "miss": 0, "misses": []}
_PHECODE_LOOKUP_STATS = {"hit": 0, "miss": 0, "misses": []}


def _event_label(scheme: str, event: str) -> str:
    """Human-readable label for a single (scheme, event) — mirrors plot_figure_2.R's
    prior R-side event_description(), but resolves real ICD-10 descriptions for
    icd3_post/icd4_post codes via survival.find_icd_code (unavailable in R),
    and real phecode descriptions for phecode_post codes via PHECODE_DESCRIPTIONS."""
    if scheme == "death_met" and event == "death":
        return "Death"
    if scheme == "death_met" and event in MET_SITES:
        return f"Mets: {event.replace('M', '').title()}"
    if scheme == "death_met":
        return event.replace("_", " ").title()
    if scheme in ("icd3_post", "icd4_post"):
        label = ICD_DESCRIPTIONS.get(_normalize_icd10(event), event)
        if label == event:
            label = find_icd_code(event)
        if label == event:
            _ICD_LOOKUP_STATS["miss"] += 1
            _ICD_LOOKUP_STATS["misses"].append(event)
        else:
            _ICD_LOOKUP_STATS["hit"] += 1
        return label
    if scheme == "phecode_post":
        normalized_event = _normalize_phecode(event)
        label = PHECODE_COHORT_DESCRIPTIONS.get(
            normalized_event,
            PHECODE_DESCRIPTIONS.get(normalized_event, event),
        )
        if label == event:
            _PHECODE_LOOKUP_STATS["miss"] += 1
            _PHECODE_LOOKUP_STATS["misses"].append(event)
        else:
            _PHECODE_LOOKUP_STATS["hit"] += 1
        return label
    return event.replace("_", " ").title()[:22]


def _report_lookup_misses() -> None:
    """Print a summary of ICD/phecode description lookup failures. Call once,
    after all _event_label() calls, so raw-code fallbacks (missing generator
    CSV, survival's icd10 package not installed, or a genuine
    normalization mismatch) are visible in the run log instead of only
    showing up silently as unlabeled codes in the figure panels."""
    for name, stats in (("ICD-10", _ICD_LOOKUP_STATS), ("phecode", _PHECODE_LOOKUP_STATS)):
        total = stats["hit"] + stats["miss"]
        if total == 0:
            continue
        if stats["miss"] == 0:
            print(f"  [{name} labels] {stats['hit']}/{total} resolved")
        else:
            examples = ", ".join(stats["misses"][:10])
            more = "" if stats["miss"] <= 10 else f" (+{stats['miss'] - 10} more)"
            print(f"  [{name} labels] {stats['hit']}/{total} resolved, "
                  f"{stats['miss']} fell back to raw code: {examples}{more}")


# Category grouping for the Fig 2 per-scheme Δ C-index barplots + event KM panels: mets =
# death_met minus the literal "death" event, ICD10 = icd3_post + icd4_post pooled,
# phecodes = phecode_post. death_met's "death" event itself has no category (excluded).
# Order matters for _scheme_delta_topk's cross-scheme dedup: ICD10 is ranked before
# phecodes so phecode events already represented by a selected ICD10 event are skipped.
CATEGORY_ORDER = ["mets", "ICD10", "phecodes"]
TOPK_PER_CATEGORY = 3
SCHEME_DELTA_TOPK_COLUMNS = [
    "category", "rank", "scheme", "event", "event_lbl", "metric",
    "text_value", "base_value", "delta",
]
SCHEME_EVENT_KM_COLUMNS = [
    "category", "scheme", "event", "event_lbl", "DFCI_MRN",
    "text_risk_score", "base_risk_score", "event_flag", "tt",
    "text_tertile", "base_tertile",
]


def _event_category(scheme: str, event: str) -> str | None:
    """Map a (scheme, event) row to one of CATEGORY_ORDER, or None to exclude it."""
    if scheme == "death_met":
        return None if event == "death" else "mets"
    if scheme in ("icd3_post", "icd4_post"):
        return "ICD10"
    if scheme == "phecode_post":
        return "phecodes"
    return None


def _event_phecode(scheme: str, event: str) -> str | None:
    """The phecode identifying a row's underlying condition, used to detect the same
    condition surfacing under two schemes (e.g. an ICD-10 code for nutritional
    marasmus and its mapped phecode): the event itself for phecode_post, or one
    deterministic representative from ICD10_TO_PHECODES for icd3_post/icd4_post.
    The complete set used for deduplication is returned by _event_phecodes()."""
    if scheme == "phecode_post":
        return _normalize_phecode(event)
    if scheme in ("icd3_post", "icd4_post"):
        phecodes = _event_phecodes(scheme, event)
        return min(phecodes) if phecodes else None
    return None


def _event_phecodes(scheme: str, event: str) -> frozenset[str]:
    """All phecodes reachable from an event, for cross-scheme deduplication.

    An ICD-10 code can map to multiple phecodes. Keeping only one arbitrary
    mapping allows the same condition to be selected again under phecode_post.
    """
    if scheme == "phecode_post":
        phecode = _normalize_phecode(event)
        return frozenset((phecode,)) if phecode else frozenset()
    if scheme in ("icd3_post", "icd4_post"):
        normalized_event = _normalize_icd10(event)
        return ICD10_TO_PHECODES.get(normalized_event, frozenset())
    return frozenset()


# Social determinants rather than medical diagnoses: education/literacy,
# employment, environment, housing/economic and psychosocial circumstances.
_SOCIAL_DETERMINANT_ICD_PREFIXES = frozenset(
    f"Z{category}" for category in range(55, 66)
)


def _is_social_determinant_icd(code: str) -> bool:
    normalized = _normalize_icd10(code)
    return bool(
        normalized
        and len(normalized) >= 3
        and normalized[:3] in _SOCIAL_DETERMINANT_ICD_PREFIXES
    )


def _top_hit_eligible(scheme: str, event: str) -> bool:
    """Whether an event may be highlighted as an antineoplastic-therapy top hit.

    This is intentionally a narrow, predeclared exclusion rather than a causal
    claim: social-determinant Z55-Z65 outcomes remain plotted but are not eligible
    for top-hit labels/bars. Unknown mappings are retained.
    """
    if scheme in ("icd3_post", "icd4_post"):
        return not _is_social_determinant_icd(event)
    if scheme == "phecode_post":
        phecode = _normalize_phecode(event)
        mapped_icds = PHECODE_TO_ICD10.get(phecode, frozenset())
        return not mapped_icds or any(
            not _is_social_determinant_icd(code) for code in mapped_icds
        )
    return True


KM_TERTILE_COLUMNS = [
    "DFCI_MRN", "text_risk_score", "base_risk_score", "death", "tt_death",
    "outer_fold", "text_tertile", "base_tertile",
]
CALIBRATION_COLUMNS = [
    "model", "bin", "mean_predicted", "observed", "se", "n", "horizon_months",
]
DCA_COLUMNS = ["model", "threshold", "net_benefit", "n", "horizon_months"]
STAGE_VS_RISK_COLUMNS = [
    "DFCI_MRN", "tt_death", "death", "text_risk_score",
    "outer_fold", "stage_group", "stage_ordinal", "risk_quartile",
]
STAGE_VS_RISK_CINDEX_COLUMNS = ["predictor", "cindex", "n"]


def _full_cohort_metrics() -> pl.DataFrame:
    rows = []
    n_skipped = 0
    for scheme in SCHEMES:
        for ev in list_trained_events(scheme):
            d = full_cohort_event_dir(scheme, ev)
            try:
                text = pl.read_csv(os.path.join(d, "text_test.csv")).row(0, named=True)
                base = pl.read_csv(os.path.join(d, "base_test.csv")).row(0, named=True)
            except (FileNotFoundError, KeyError, IndexError, pl.exceptions.OutOfBoundsError) as e:
                print(f"  [{scheme}:{ev}] skipped — {type(e).__name__}: {e}")
                n_skipped += 1
                continue
            rows.append({
                "scheme": scheme, "event": ev, "event_lbl": _event_label(scheme, ev),
                "phecode_id": _event_phecode(scheme, ev),
                "phecode_ids": ";".join(sorted(_event_phecodes(scheme, ev))),
                "top_hit_eligible": _top_hit_eligible(scheme, ev),
                "text_cindex": text["mean_c_index"], "base_cindex": base["mean_c_index"],
                "text_auc": text["mean_auc(t)"], "base_auc": base["mean_auc(t)"],
            })
    if n_skipped:
        print(f"  total skipped: {n_skipped}")
    if not rows:
        return pl.DataFrame(schema={c: pl.Float64 for c in FULL_COHORT_METRIC_COLUMNS})
    return pl.DataFrame(rows).select(FULL_COHORT_METRIC_COLUMNS)


def _full_cohort_validation_metrics() -> pl.DataFrame:
    """Training/CV-only metrics used for endpoint selection.

    Test metrics remain the reported performance estimates, but must never
    choose which endpoints receive top-hit follow-up.  The text row is the
    AUC-selected hyperparameter row; base_val contains the aggregate CV row.
    """
    rows = []
    for scheme in SCHEMES:
        for ev in list_trained_events(scheme):
            d = full_cohort_event_dir(scheme, ev)
            try:
                text_val = pl.read_csv(os.path.join(d, "text_val.csv"))
                text = (
                    text_val.filter(pl.col("mean_auc(t)").is_finite())
                    .sort("mean_auc(t)", descending=True)
                    .row(0, named=True)
                )
                base = pl.read_csv(os.path.join(d, "base_val.csv")).row(0, named=True)
            except (FileNotFoundError, KeyError, IndexError, pl.exceptions.OutOfBoundsError):
                continue
            rows.append({
                "scheme": scheme, "event": ev, "event_lbl": _event_label(scheme, ev),
                "phecode_id": _event_phecode(scheme, ev),
                "phecode_ids": ";".join(sorted(_event_phecodes(scheme, ev))),
                "top_hit_eligible": _top_hit_eligible(scheme, ev),
                "text_cindex": text["mean_c_index"], "base_cindex": base["mean_c_index"],
                "text_auc": text["mean_auc(t)"], "base_auc": base["mean_auc(t)"],
            })
    return (
        pl.DataFrame(rows).select(FULL_COHORT_METRIC_COLUMNS)
        if rows else pl.DataFrame(schema={c: pl.Float64 for c in FULL_COHORT_METRIC_COLUMNS})
    )


def _merge_risk_with_surv(
    event: str, surv_df: pl.DataFrame, scheme: str = "death_met",
) -> pl.DataFrame | None:
    """Merge a scheme's per-event held-out text/base risk scores with survival labels.

    `surv_df` must already carry the `event`/`tt_{event}` columns for `scheme` (for
    death_met that's death_met_surv_df.parquet; for other schemes, the scheme's
    embedding_prediction_df via load_embedding_prediction_df)."""
    rd = full_cohort_risk_dir(scheme, event)
    tp = os.path.join(rd, "text_risk_scores.csv")
    bp = os.path.join(rd, "base_risk_scores.csv")
    if not (os.path.exists(tp) and os.path.exists(bp)):
        return None
    text_rs = pl.read_csv(tp)
    base_rs = pl.read_csv(bp)
    survival_cols = ["DFCI_MRN", event, f"tt_{event}"]
    if "outer_fold" in surv_df.columns:
        survival_cols.append("outer_fold")
    merged = (text_rs.join(base_rs, on="DFCI_MRN")
                     .join(surv_df.select(survival_cols), on="DFCI_MRN"))
    if "outer_fold" not in merged.columns:
        merged = merged.with_columns(pl.lit(None, dtype=pl.Int64).alias("outer_fold"))
    merged = filter_finite_rows(
        merged, ["text_risk_score", "base_risk_score", event, f"tt_{event}"]
    ).filter(pl.col(f"tt_{event}") > 0)
    return merged


def _safe_quantiles(scores: pl.Series, n: int, labels: list[str], label: str) -> pl.Series:
    """qcut into n equal-frequency bins, falling back to rank-based bins when ties at
    boundaries would otherwise raise. Base-model risk often has many ties
    (e.g. age + sex + cancer-type alone collapses many patients onto identical
    linear predictors)."""
    try:
        out = scores.qcut(n, labels=labels, allow_duplicates=False)
        return out.cast(pl.Utf8)
    except pl.exceptions.DuplicateError:
        ranks = scores.rank(method="ordinal")
        out = ranks.qcut(n, labels=labels, allow_duplicates=False).cast(pl.Utf8)
        print(f"  [{label}] qcut hit duplicate edges; used rank-based bins (n={n})")
        return out


def _safe_tertiles(scores: pl.Series, label: str) -> pl.Series:
    """Backwards-compatible low/mid/high tertiles (used by the Fig 2D panel)."""
    return _safe_quantiles(scores, 3, ["low", "mid", "high"], label)


def _km_tertiles(surv_df: pl.DataFrame) -> pl.DataFrame:
    """Patient-level table for the Fig 2D text-vs-base tertile KM panel."""
    m = _merge_risk_with_surv("death", surv_df)
    if m is None:
        return pl.DataFrame(schema={c: pl.Float64 for c in KM_TERTILE_COLUMNS})
    m = m.with_columns([
        _safe_tertiles(m["text_risk_score"], "text").alias("text_tertile"),
        _safe_tertiles(m["base_risk_score"], "base").alias("base_tertile"),
    ])
    return m.select(KM_TERTILE_COLUMNS)


def _calibration_and_dca(km: pl.DataFrame, horizon_months: float = 24.0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Cross-fitted fixed-horizon calibration and decision curves.

    A Platt model is fit on every set of training folds and applied only to its
    held-out fold. Fixed-horizon outcomes use inverse-probability-of-censoring
    weights (IPCW), with the censoring distribution estimated on the training
    folds, avoiding both in-sample calibration and complete-case censoring bias.
    """
    empty_cal = pl.DataFrame(schema={c: pl.Float64 for c in CALIBRATION_COLUMNS})
    empty_dca = pl.DataFrame(schema={c: pl.Float64 for c in DCA_COLUMNS})
    if km.is_empty() or "outer_fold" not in km.columns or km["outer_fold"].null_count() == km.height:
        print("  [calibration/DCA] outer_fold unavailable; emitting empty cross-fitted outputs")
        return empty_cal, empty_dca

    pdf = km.to_pandas()
    horizon_days = horizon_months * 30.44

    def _censor_survival(train_all: pd.DataFrame, query_times: np.ndarray) -> np.ndarray:
        """Kaplan-Meier G(t)=P(not censored through t), training fold only."""
        times = train_all["tt_death"].to_numpy(dtype=float)
        censored = (train_all["death"].to_numpy() == 0).astype(int)
        order = np.argsort(times)
        times, censored = times[order], censored[order]
        unique_times = np.unique(times)
        survival, values = 1.0, []
        for time in unique_times:
            at_risk = np.sum(times >= time)
            n_censored = np.sum(censored[times == time])
            if at_risk:
                survival *= 1.0 - n_censored / at_risk
            values.append(survival)
        idx = np.searchsorted(unique_times, query_times, side="right") - 1
        out = np.ones(len(query_times), dtype=float)
        valid = idx >= 0
        out[valid] = np.asarray(values)[idx[valid]]
        return np.clip(out, 0.02, 1.0)

    def _known_outcomes(frame: pd.DataFrame, censor_train: pd.DataFrame) -> pd.DataFrame:
        known = ((frame["death"] == 1) & (frame["tt_death"] <= horizon_days)) | \
                (frame["tt_death"] > horizon_days)
        out = frame.loc[known].copy()
        out["outcome"] = ((out["death"] == 1) &
                          (out["tt_death"] <= horizon_days)).astype(int)
        eval_time = np.minimum(out["tt_death"].to_numpy(dtype=float), horizon_days)
        out["ipcw"] = 1.0 / _censor_survival(censor_train, eval_time)
        return out

    prediction_rows: list[pd.DataFrame] = []
    for model in ("text", "base"):
        score_col = f"{model}_risk_score"
        for fold in sorted(pdf["outer_fold"].dropna().unique()):
            train_all = pdf[pdf["outer_fold"] != fold]
            test_all = pdf[pdf["outer_fold"] == fold]
            train = _known_outcomes(train_all, train_all)
            test = _known_outcomes(test_all, train_all)
            if test.empty or train["outcome"].nunique() < 2:
                continue
            calibrator = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000)
            calibrator.fit(train[[score_col]], train["outcome"], sample_weight=train["ipcw"])
            prediction_rows.append(pd.DataFrame({
                "model": model,
                "predicted": calibrator.predict_proba(test[[score_col]])[:, 1],
                "outcome": test["outcome"].to_numpy(),
                "ipcw": test["ipcw"].to_numpy(),
            }))
    if not prediction_rows:
        print("  [calibration/DCA] no estimable held-out folds")
        return empty_cal, empty_dca
    pred = pd.concat(prediction_rows, ignore_index=True)

    cal_rows: list[dict[str, object]] = []
    for model, sub in pred.groupby("model"):
        # Quantile bins retain approximately equal precision; duplicate cut
        # points are allowed to collapse when predictions are tied.
        sub = sub.copy()
        sub["bin"] = pd.qcut(sub["predicted"], q=10, labels=False, duplicates="drop") + 1
        for bin_id, cell in sub.groupby("bin"):
            observed = float(np.average(cell["outcome"], weights=cell["ipcw"]))
            n = len(cell)
            n_eff = float(cell["ipcw"].sum() ** 2 / np.square(cell["ipcw"]).sum())
            cal_rows.append({
                "model": model, "bin": int(bin_id),
                "mean_predicted": float(np.average(cell["predicted"], weights=cell["ipcw"])),
                "observed": observed,
                "se": float(np.sqrt(observed * (1 - observed) / n_eff)),
                "n": n, "horizon_months": horizon_months,
            })

    dca_rows: list[dict[str, object]] = []
    thresholds = np.arange(0.02, 0.51, 0.01)
    reference = pred[pred["model"] == "text"]
    prevalence = float(np.average(reference["outcome"], weights=reference["ipcw"]))
    for model, sub in pred.groupby("model"):
        y = sub["outcome"].to_numpy()
        p = sub["predicted"].to_numpy()
        w = sub["ipcw"].to_numpy()
        n = len(sub)
        for threshold in thresholds:
            positive = p >= threshold
            tp = np.sum(w * (positive & (y == 1)))
            fp = np.sum(w * (positive & (y == 0)))
            nb = tp / np.sum(w) - fp / np.sum(w) * threshold / (1 - threshold)
            dca_rows.append({"model": model, "threshold": threshold, "net_benefit": nb,
                             "n": n, "horizon_months": horizon_months})
    n_all = len(reference)
    for threshold in thresholds:
        dca_rows.extend([
            {"model": "treat_all", "threshold": threshold,
             "net_benefit": prevalence - (1 - prevalence) * threshold / (1 - threshold),
             "n": n_all, "horizon_months": horizon_months},
            {"model": "treat_none", "threshold": threshold, "net_benefit": 0.0,
             "n": n_all, "horizon_months": horizon_months},
        ])
    return (pl.DataFrame(cal_rows).select(CALIBRATION_COLUMNS),
            pl.DataFrame(dca_rows).select(DCA_COLUMNS))


def _scheme_delta_topk(
    metrics: pl.DataFrame, metric: str = "cindex", k: int = TOPK_PER_CATEGORY
) -> pl.DataFrame:
    """Top-k events per category by largest positive text-minus-base metric delta.

    ``metric`` is ``cindex`` or ``auc``; both use the same eligibility and
    cross-scheme deduplication rules. Events with text-minus-base delta <= 0 are
    excluded — a "top" event is never a
    net-negative one. Social-determinant outcomes are not eligible for highlighting.
    Categories with fewer than k eligible positive-delta events yield fewer rows.

    Cross-scheme dedup: ICD10 and phecodes can both surface an event for the same
    underlying condition (e.g. an ICD-10 code for nutritional marasmus and its mapped
    phecode). CATEGORY_ORDER ranks ICD10 before phecodes, so once an ICD10 event is
    selected, any later phecode event mapping to the same phecode is skipped in favor
    of the next-best-delta phecode event."""
    if metrics.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in SCHEME_DELTA_TOPK_COLUMNS})
    if metric not in {"cindex", "auc"}:
        raise ValueError("metric must be 'cindex' or 'auc'")
    text_col, base_col = f"text_{metric}", f"base_{metric}"
    d = metrics
    d = d.with_columns(
        pl.Series("category",
                   [_event_category(s, e) for s, e in zip(d["scheme"].to_list(), d["event"].to_list())])
    )
    if "phecode_id" not in d.columns:
        d = d.with_columns(
            pl.Series("phecode_id",
                       [_event_phecode(s, e) for s, e in zip(d["scheme"].to_list(), d["event"].to_list())])
        )
    d = d.with_columns((pl.col(text_col) - pl.col(base_col)).alias("delta"))
    d = filter_finite_rows(d.drop_nulls(subset=["category"]), ["delta"])
    eligible = [_top_hit_eligible(scheme, event)
                for scheme, event in zip(d["scheme"].to_list(), d["event"].to_list())]
    d = d.filter(pl.Series(eligible))
    d = d.filter(pl.col("delta") > 0)
    rows = []
    seen_phecodes: set[str] = set()
    for category in CATEGORY_ORDER:
        sub = d.filter(pl.col("category") == category).sort("delta", descending=True)
        selected = []
        for r in sub.iter_rows(named=True):
            event_phecodes = _event_phecodes(r["scheme"], r["event"])
            if event_phecodes & seen_phecodes:
                continue
            selected.append(r)
            seen_phecodes.update(event_phecodes)
            if len(selected) == k:
                break
        for rank, r in enumerate(selected, start=1):
            rows.append({
                "category": category, "rank": rank, "scheme": r["scheme"], "event": r["event"],
                "event_lbl": r["event_lbl"], "metric": metric,
                "text_value": r[text_col], "base_value": r[base_col], "delta": r["delta"],
            })
    if not rows:
        return pl.DataFrame(schema={c: pl.Float64 for c in SCHEME_DELTA_TOPK_COLUMNS})
    return pl.DataFrame(rows).select(SCHEME_DELTA_TOPK_COLUMNS)


def _scheme_event_km(topk: pl.DataFrame) -> pl.DataFrame:
    """Patient-level held-out text/base risk scores + survival for the events selected in
    the metric-specific top-k CSV, one row per (event, patient). Events whose held-out
    risk-score files don't yet exist on disk (run_full_cohort_event.py not yet run
    for that scheme/event) are skipped with a printed note rather than raising."""
    if topk.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in SCHEME_EVENT_KM_COLUMNS})
    frames = []
    surv_cache: dict[str, pl.DataFrame] = {}
    for row in topk.iter_rows(named=True):
        scheme, event = row["scheme"], row["event"]
        if scheme not in surv_cache:
            surv_cache[scheme] = load_embedding_prediction_df(scheme)
        surv_df = filter_event_rows(surv_cache[scheme], event)
        m = _merge_risk_with_surv(event, surv_df, scheme=scheme)
        if m is None:
            print(f"  [{scheme}:{event}] skipped fig2_scheme_event_km — missing risk-score files")
            continue
        if m.is_empty():
            print(f"  [{scheme}:{event}] skipped fig2_scheme_event_km — no overlapping patients")
            continue
        m = m.with_columns([
            pl.lit(row["category"]).alias("category"),
            pl.lit(row["event_lbl"]).alias("event_lbl"),
            _safe_tertiles(m["text_risk_score"], f"{scheme}:{event} text").alias("text_tertile"),
            _safe_tertiles(m["base_risk_score"], f"{scheme}:{event} base").alias("base_tertile"),
        ])
        m = m.rename({event: "event_flag", f"tt_{event}": "tt"})
        m = m.with_columns([
            pl.lit(scheme).alias("scheme"),
            pl.lit(event).alias("event"),
        ])
        frames.append(m.select(SCHEME_EVENT_KM_COLUMNS))
    if not frames:
        return pl.DataFrame(schema={c: pl.Float64 for c in SCHEME_EVENT_KM_COLUMNS})
    return pl.concat(frames, how="diagonal_relaxed")


# Raw, complete stage labels from cancer_stage_df.csv.gz's raw CANCER_STAGE
# column. Mirrors generate_all_non_text_covariates.py:17.
def _major_stage_labels() -> pl.DataFrame:
    """DFCI_MRN -> stage_group (I/II/III/IV) from the raw derived-stage column."""
    mrn_to_stage = load_stage_map()
    if mrn_to_stage is None:
        print("  cancer_stage_df.csv.gz unavailable, no stage data")
        return pl.DataFrame(schema={"DFCI_MRN": pl.Int64, "stage_group": pl.Utf8})
    df = pl.DataFrame({"DFCI_MRN": list(mrn_to_stage.keys()),
                       "stage_group": [normalize_stage(v) for v in mrn_to_stage.values()]})

    df = df.drop_nulls(subset=["stage_group"])
    df = df.filter(pl.col("stage_group").is_in(STAGE_ORDER)).unique(subset=["DFCI_MRN"])
    counts = df["stage_group"].value_counts()
    count_map = dict(zip(counts["stage_group"].to_list(), counts["count"].to_list()))
    summary = "\n".join(f"{s}    {count_map.get(s, 0)}" for s in STAGE_ORDER)
    print("  normalized stage value_counts:\n" + summary)
    return df


def _stage_vs_risk(surv_df: pl.DataFrame) -> pl.DataFrame:
    """Patient-level table for the Fig 2E stage-vs-text-risk KM panel.

    Cohort = patients with a known major stage AND a death text risk score; this same
    set drives both KM subpanels and both c-indices for an apples-to-apples comparison."""
    m = _merge_risk_with_surv("death", surv_df)
    if m is None:
        return pl.DataFrame(schema={c: pl.Float64 for c in STAGE_VS_RISK_COLUMNS})
    stage_df = _major_stage_labels()
    m = m.join(stage_df, on="DFCI_MRN", how="inner")
    if m.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in STAGE_VS_RISK_COLUMNS})
    stage_ordinal_map = STAGE_ORDINAL
    m = m.with_columns([
        pl.col("stage_group").replace_strict(stage_ordinal_map, default=None).alias("stage_ordinal"),
        _safe_quantiles(m["text_risk_score"], 4, RISK_QUARTILE_LABELS, "text_risk").alias("risk_quartile"),
    ])
    return m.select(STAGE_VS_RISK_COLUMNS)


def _stage_vs_risk_cindex(df: pl.DataFrame) -> pl.DataFrame:
    """Concordance of clinical stage (ordinal) vs text risk score for predicting OS,
    on the shared cohort from _stage_vs_risk. Higher estimate = higher risk for both."""
    if df.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in STAGE_VS_RISK_CINDEX_COLUMNS})
    event = df["death"].cast(pl.Boolean, strict=False).to_numpy()
    time = df["tt_death"].cast(pl.Float64, strict=False).to_numpy()
    rows = []
    for predictor, estimate in [
        ("stage", df["stage_ordinal"].cast(pl.Float64, strict=False).to_numpy()),
        ("text_risk", df["text_risk_score"].cast(pl.Float64, strict=False).to_numpy()),
    ]:
        try:
            cidx = concordance_index_censored(event, time, estimate)[0]
        except (ValueError, ZeroDivisionError) as e:
            print(f"  c-index failed for {predictor}: {e}")
            cidx = float("nan")
        rows.append({"predictor": predictor, "cindex": cidx, "n": df.height})
    return pl.DataFrame(rows).select(STAGE_VS_RISK_CINDEX_COLUMNS)


def _stage_vs_risk_cindex_by_stage(df: pl.DataFrame) -> pl.DataFrame:
    """Concordance of the text risk score within each stage and pooled Stages I-II.

    Per-stage analogue of _stage_vs_risk_cindex (which reports one pooled
    cindex for the whole known-stage cohort), matching the per-stage grouping
    needed by the within-stage C-index annotations in FigS2.
    """
    out_cols = ["stage_group", "cindex", "n"]
    if df.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in out_cols})
    rows = []
    groups = [(k, g) for (k,), g in df.group_by(["stage_group"], maintain_order=True)]
    early_stage = df.filter(pl.col("stage_group").is_in(["I", "II"]))
    if not early_stage.is_empty():
        groups.append(("I-II", early_stage))
    for stage_lbl, sub in groups:
        event = sub["death"].cast(pl.Boolean, strict=False).to_numpy()
        time = sub["tt_death"].cast(pl.Float64, strict=False).to_numpy()
        try:
            cidx = concordance_index_censored(
                event, time, sub["text_risk_score"].cast(pl.Float64, strict=False).to_numpy())[0]
        except (ValueError, ZeroDivisionError) as e:
            print(f"  c-index failed for stage {stage_lbl}: {e}")
            cidx = float("nan")
        rows.append({"stage_group": stage_lbl, "cindex": cidx, "n": sub.height})
    return pl.DataFrame(rows).select(out_cols)


def main() -> None:
    _initialize_code_lookups()
    surv_df = pl.read_parquet(os.path.join(SURV_PATH, "death_met_surv_df.parquet"))

    full_cohort_metrics = _full_cohort_metrics()
    _report_lookup_misses()
    save_figure_data(full_cohort_metrics, "fig2_full_cohort_metrics.csv")
    stage_vs_risk_df = _stage_vs_risk(surv_df)
    save_figure_data(stage_vs_risk_df, "fig2_km_stage_vs_risk.csv")
    save_figure_data(_stage_vs_risk_cindex(stage_vs_risk_df), "fig2_stage_vs_risk_cindex.csv")
    save_figure_data(_stage_vs_risk_cindex_by_stage(stage_vs_risk_df),
                      "fig2_stage_vs_risk_cindex_by_stage.csv")



if __name__ == "__main__":
    main()
