"""Build the published-prognostic-score catalog (`shared/published_scores.py`)
against real cohort data: mGPS, RMH, LIPI, ALBI, MELD, CAPRA (modified) and
IPI/IMDC/MSKCC, each both full (ECOG from notes) and ECOG-free modified, plus
the Khorana VTE score.

Command line: `--anchor {treatment,sequencing} --lab-window-days 30`.

Inputs
------
- `COHORT_PATH/cohort_df.parquet`: anchor date (`anchors.date_col`), age
  (`anchors.age_col`), `GENDER`.
- `met_burden_df{suffix}.csv.gz` (`generate_all_non_text_covariates._feature_path`):
  `N_MET_SITES` for RMH's site-count item and IPI's extranodal-site proxy.
- CAREG (`profile_sources.load_careg`): diagnosis date, registry stage
  (`profile_sources.registry_stage_expr`), Ann Arbor stage for lymphoid
  patients.
- Cancer type / group (`profile_sources.load_cancer_type`): raw
  `CANCER_GROUP`, not the >=500-patient-collapsed `cancer_type_df` (which
  would lose AGGR_NHL and LIVER/HCC-sized strata).
- LABS (`profile_sources.load_labs`), harmonized in-repo by
  `shared.lab_harmonizer.harmonize_labs` (exact `TEST_TYPE_CD` match against
  a hand-built analyte/unit table for the ~10 analytes these scores need; no
  external repo dependency).
- The LLM Gleason timeline (`config.GLEASON_TIMELINE_PATH`) for CAPRA.
- HEALTH_HISTORY (`profile_sources.load_health_history`): BMI for Khorana,
  under the same window as the labs (latest day, that day's median, values
  outside 10-100 kg/m^2 dropped).
- MEDICATIONS (`profile_sources.load_medications`): an erythropoiesis-
  stimulating agent (`ESA_NAME_PATTERN`) ordered in the same window scores
  Khorana's hemoglobin item; no such order is `esa_recent = False`.
- `published_scores_note_df{anchor_suffix}.csv.gz` from
  `extract_note_scores.py` (run it first): `ecog__note_value`, the latest
  ECOG (or KPS converted to ECOG) documented 0..90 days before the anchor,
  as the performance-status item of the full IPI/IMDC/MSKCC. Without that
  file the full scores are never complete and only the ECOG-free variants
  are scored.

No-leakage windowing
---------------------
Lab rows are kept only when `0 <= anchor_date - collect_date <= window_days`.
For each analyte, the latest qualifying day is used, taking that day's
median if multiple results were drawn. Paired inputs (dNLR, corrected
calcium) use the latest day on which *both* component analytes were
measured, not each analyte's own latest day independently, so the two
inputs are never combined across two different draws.
`labs_observable` marks patients whose anchor date falls inside the LABS
date range in the cohort; patients outside that range are excluded from
lab-based scores as "not observable" (a coverage/censoring fact), not
counted as "missing" (a completeness fact) — the coverage CSV keeps the two
counts separate.

CAREG and Gleason-timeline rows are used only when their date is on or
before the anchor. CAPRA's PSA is the closest measurement to the CAREG
diagnosis date within [-180, +30] days of diagnosis, and only if that date
is also <= the anchor (CAPRA is scored at diagnosis, not at anchor).

Outputs
-------
- `FEATURE_PATH/published_scores_df{anchor_suffix}[__lab{N}d].csv.gz`: one
  row per cohort patient with component values, days-before-anchor per lab,
  eligibility flags, and per score `{id}__eligible`, `{id}__complete`,
  `{id}__points` (or `{id}__continuous` for ALBI/MELD), `{id}__group`,
  `{id}__missing_items`, `{id}__item_*`.
- `FEATURE_PATH/published_scores_coverage{anchor_suffix}[__lab{N}d].csv.gz`:
  long table of filtering counts per score and stratum.

Eligibility population notes
-----------------------------
Raw `CANCER_GROUP` values in PROFILE_data_processing's compiled
CANCER_TYPE.parquet are `LIVER` and `KIDNEY`, not "HCC"/"RCC". ALBI/MELD
treat every LIVER patient as HCC. IMDC/MSKCC restrict KIDNEY to renal-cell
carcinoma via the OncoTree `GENOMICS_CANCER_TYPE` (`RCC_HISTOLOGY_PATTERN`),
keeping KIDNEY patients with no genomic type (ICD-only). The same column
drives the LIPI SCLC/carcinoid exclusion and the DLBCL flag; CAREG carries no
histology text.
Khorana is scored for every patient with a CANCER_GROUP outside
`KHORANA_INELIGIBLE_GROUPS` (leukemia, myeloma/myeloid): solid tumors and
lymphoma.
"advanced" (mGPS/RMH eligibility) means `N_MET_SITES >= 1` from
`met_burden_df`, or registry stage IV diagnosed on or before the anchor.
"""

import argparse
import os

import polars as pl

from anchors import ANCHORS, DEFAULT_ANCHOR, age_col, anchor_suffix, date_col
from config import COHORT_PATH, FEATURE_PATH, GLEASON_TIMELINE_PATH, require_own_inputs
try:
    from data.schema import assert_schema
except ModuleNotFoundError:
    from pipelines.preprocessing.schema import assert_schema
from pipelines.preprocessing import profile_sources as ps
from pipelines.preprocessing.generate_all_non_text_covariates import _feature_path
from shared.lab_harmonizer import harmonize_labs
from pipelines.preprocessing.extract_note_scores import note_score_path, read_note_score_frame
from shared.published_scores import (
    CATALOG_COLUMNS,
    CATALOG_SCORE_IDS,
    ECOG_FREE_OF,
    DLBCL_SUBTYPE_NAMES,
    KHORANA_INELIGIBLE_GROUPS,
    SCLC_CARCINOID_EXCLUSION_NAMES,
    build_catalog,
    corrected_calcium_expr,
    group_expr,
    khorana_site_points_expr,
    score_expr,
)

# Harmonized (canonical-unit) analyte columns this builder needs, matching
# collapsed_measurement names in OMOP_to_DFCI_lab_ids.csv.
NEEDED_ANALYTES = [
    "WBC", "Hemoglobin", "Calcium", "LDH", "Creatinine", "CRP", "Albumin",
    "Platelets", "Total bilirubin", "INR", "Neutrophils absolute",
]
_ANALYTE_COL = {
    "WBC": "wbc", "Hemoglobin": "hemoglobin", "Calcium": "calcium", "LDH": "ldh",
    "Creatinine": "creatinine", "CRP": "crp", "Albumin": "albumin",
    "Platelets": "platelets", "Total bilirubin": "bilirubin", "INR": "inr",
    "Neutrophils absolute": "anc",
}

def _to_datetime_col(frame: pl.DataFrame, col: str) -> pl.DataFrame:
    """Cast `col` to Datetime regardless of whether it arrives as Date,
    Datetime or String -- `.cast(pl.Datetime, strict=False)` silently
    returns all-null for a String column instead of parsing it, so String
    columns must go through `str.to_datetime` instead."""
    if frame.schema[col] == pl.String:
        return frame.with_columns(pl.col(col).str.to_datetime(strict=False))
    return frame.with_columns(pl.col(col).cast(pl.Datetime, strict=False))


DEFAULT_LAB_WINDOW_DAYS = 30

COVERAGE_SCHEMA = {
    "score": pl.String,
    "stratum": pl.String,
    "n_eligible": pl.Int64,
    "n_complete": pl.Int64,
    "n_events_placeholder": pl.Int64,
}

def _load_cohort_df() -> pl.DataFrame:
    return pl.read_parquet(os.path.join(COHORT_PATH, "cohort_df.parquet"))


def _load_met_burden(anchor: str) -> pl.DataFrame:
    return pl.read_csv(
        _feature_path("met_burden_df.csv.gz", anchor),
        schema_overrides={"DFCI_MRN": pl.Int64},
    ).select("DFCI_MRN", "N_MET_SITES")


def _load_careg_frame() -> pl.DataFrame:
    careg = ps.load_careg()
    stage = ps.registry_stage_expr("BEST_AJCC_STAGE_CD").alias("_REGISTRY_STAGE")
    return careg.with_columns(stage)


def _load_cancer_group() -> pl.DataFrame:
    return ps.load_cancer_type().select(
        pl.col(ps.MRN).alias("DFCI_MRN"), pl.col(ps.CANCER_GROUP).alias("CANCER_GROUP"),
        pl.col("GENOMICS_CANCER_TYPE"),
    )


def _load_gleason() -> pl.DataFrame:
    if not os.path.exists(GLEASON_TIMELINE_PATH):
        return pl.DataFrame(
            schema={
                "DFCI_MRN": pl.Int64, "gleason_date": pl.Datetime,
                "gleason_primary": pl.Int64, "gleason_secondary": pl.Int64,
            }
        )
    return pl.read_parquet(
        GLEASON_TIMELINE_PATH,
        columns=["DFCI_MRN", "gleason_date", "gleason_primary", "gleason_secondary"],
    ).with_columns(pl.col("DFCI_MRN").cast(pl.Int64, strict=False))


RCC_HISTOLOGY_PATTERN = r"(?i)renal cell|renal (non-)?clear cell carcinoma|renal medullary carcinoma"

PERFORMANCE_STATUS_SCHEMA = {
    "DFCI_MRN": pl.Int64, "ecog": pl.Float64, "ecog__source": pl.String, "ecog__days_before_anchor": pl.Int64,
}


def _load_performance_status(anchor: str) -> pl.DataFrame:
    """Note-documented ECOG per patient (extract_note_scores output), or an
    empty frame with a warning when that stage has not run."""
    path = note_score_path(anchor)
    notes = read_note_score_frame(path) if os.path.exists(path) else None
    if notes is None or "ecog__note_value" not in notes.columns:
        print(f"[published scores] WARNING: no note ECOG in {path}; run "
              "pipelines.preprocessing.extract_note_scores first. Full IPI/IMDC/MSKCC will be incomplete.")
        return pl.DataFrame(schema=PERFORMANCE_STATUS_SCHEMA)
    return notes.select(
        "DFCI_MRN",
        pl.col("ecog__note_value").cast(pl.Float64, strict=False).alias("ecog"),
        pl.col("ecog__note_source").cast(pl.String).alias("ecog__source"),
        pl.col("ecog__note_days_before_anchor").cast(pl.Int64, strict=False).alias("ecog__days_before_anchor"),
    ).filter(pl.col("ecog").is_not_null())


def _latest_day_median(
    labs: pl.DataFrame, analyte_col: str, anchor_col: str, window_days: int, out_name: str
) -> pl.DataFrame:
    """For one analyte: keep rows with 0 <= anchor - collect_date <= window,
    take the latest qualifying day, median that day's values."""
    day = labs.filter(
        (pl.col("_days_before_anchor") >= 0) & (pl.col("_days_before_anchor") <= window_days)
        & (pl.col("_analyte_col_name") == analyte_col)
    )
    per_day = day.group_by(["DFCI_MRN", "_collect_day"]).agg(
        pl.col("_value").median().alias("_day_value"),
        pl.col("_days_before_anchor").min().alias("_day_days_before"),
    )
    latest = per_day.sort(["DFCI_MRN", "_day_days_before"]).group_by("DFCI_MRN", maintain_order=True).first()
    return latest.select(
        "DFCI_MRN",
        pl.col("_day_value").alias(out_name),
        pl.col("_day_days_before").alias(f"{out_name}__days_before_anchor"),
    )


def _paired_latest_day(
    labs: pl.DataFrame, col_a: str, col_b: str, window_days: int, out_a: str, out_b: str
) -> pl.DataFrame:
    """Latest day both `col_a` and `col_b` were measured, medianed per day
    per analyte on that shared day (for dNLR / corrected calcium)."""
    day = labs.filter(
        (pl.col("_days_before_anchor") >= 0) & (pl.col("_days_before_anchor") <= window_days)
        & pl.col("_analyte_col_name").is_in([col_a, col_b])
    )
    per_day = day.group_by(["DFCI_MRN", "_collect_day", "_analyte_col_name"]).agg(
        pl.col("_value").median().alias("_day_value"),
        pl.col("_days_before_anchor").min().alias("_day_days_before"),
    )
    wide = per_day.pivot(on="_analyte_col_name", index=["DFCI_MRN", "_collect_day", "_day_days_before"], values="_day_value")
    for col in (col_a, col_b):
        if col not in wide.columns:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))
    both = wide.filter(pl.col(col_a).is_not_null() & pl.col(col_b).is_not_null())
    latest = both.sort(["DFCI_MRN", "_day_days_before"]).group_by("DFCI_MRN", maintain_order=True).first()
    return latest.select(
        "DFCI_MRN",
        pl.col(col_a).alias(out_a),
        pl.col(col_b).alias(out_b),
        pl.col("_day_days_before").alias(f"{out_a}__paired_days_before_anchor"),
    )


def _harmonized_labs(cohort_df: pl.DataFrame, anchor: str) -> pl.DataFrame:
    anchor_col = date_col(anchor)
    cohort_mrns = cohort_df.get_column("DFCI_MRN").unique().to_list()
    anchor_dates = cohort_df.select("DFCI_MRN", anchor_col)

    raw = ps.load_labs(
        columns=["DFCI_MRN", ps.LAB_TEST_CD, ps.LAB_COLLECT_DT, ps.LAB_NUMERIC_RESULT, ps.LAB_RESULT_UOM]
    ).filter(pl.col("DFCI_MRN").is_in(cohort_mrns)).collect()

    harmonized = harmonize_labs(
        raw, test_cd_col=ps.LAB_TEST_CD, result_col=ps.LAB_NUMERIC_RESULT, uom_col=ps.LAB_RESULT_UOM,
    )

    labs = harmonized.select(
        "DFCI_MRN", "_analyte",
        pl.col(ps.LAB_COLLECT_DT).alias("_collect_dt"),
        pl.col("_harmonized_value").alias("_value"),
    ).filter(pl.col("_analyte").is_in(NEEDED_ANALYTES))

    labs = labs.with_columns(pl.col("_analyte").replace(_ANALYTE_COL).alias("_analyte_col_name"))
    labs = labs.join(anchor_dates, on="DFCI_MRN", how="inner").with_columns(
        pl.col("_collect_dt").cast(pl.Datetime, strict=False),
        pl.col(anchor_col).cast(pl.Datetime, strict=False),
    ).with_columns(
        (pl.col(anchor_col) - pl.col("_collect_dt")).dt.total_days().alias("_days_before_anchor"),
        pl.col("_collect_dt").dt.date().alias("_collect_day"),
    ).drop_nulls(["_days_before_anchor", "_value"])

    return labs


def build_lab_features(
    cohort_df: pl.DataFrame,
    anchor: str,
    window_days: int,
    *, labs: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Harmonize LABS for the cohort and window, then pivot to one
    wide row per patient with a `{col}` value and `{col}__days_before_anchor`
    per analyte, plus paired dNLR/corrected-Ca inputs measured same-day."""
    if labs is None:
        labs = _harmonized_labs(cohort_df, anchor)
    anchor_col = date_col(anchor)
    anchor_dates = cohort_df.select("DFCI_MRN", anchor_col)
    wide = cohort_df.select("DFCI_MRN").unique()
    for analyte_col in _ANALYTE_COL.values():
        per_analyte = _latest_day_median(labs, analyte_col, anchor_col, window_days, analyte_col)
        wide = wide.join(per_analyte, on="DFCI_MRN", how="left")

    dnlr_pair = _paired_latest_day(labs, "anc", "wbc", window_days, "dnlr_anc", "dnlr_wbc")
    ca_pair = _paired_latest_day(labs, "calcium", "albumin", window_days, "cacorr_ca", "cacorr_alb")
    wide = wide.join(dnlr_pair, on="DFCI_MRN", how="left").join(ca_pair, on="DFCI_MRN", how="left")

    labs_min_date = labs.select(pl.col("_collect_dt").min()).item()
    labs_max_date = labs.select(pl.col("_collect_dt").max()).item()
    wide = wide.join(anchor_dates, on="DFCI_MRN", how="left").with_columns(
        (
            pl.col(anchor_col).is_not_null()
            & (labs_min_date is not None)
            & pl.col(anchor_col).ge(labs_min_date if labs_min_date is not None else pl.col(anchor_col))
            & pl.col(anchor_col).le(labs_max_date if labs_max_date is not None else pl.col(anchor_col))
        ).alias("labs_observable")
    ).drop(anchor_col)

    return wide.with_columns(corrected_calcium_expr("cacorr_ca", "cacorr_alb").alias("corrected_calcium"))


# Erythropoiesis-stimulating agents, generic and brand names.
ESA_NAME_PATTERN = r"(?i)epoetin|darbepoetin|aranesp|epogen|procrit|retacrit|mircera"
BMI_PLAUSIBLE_RANGE = (10.0, 100.0)

KHORANA_INPUTS_SCHEMA = {
    "DFCI_MRN": pl.Int64, "bmi": pl.Float64, "bmi__days_before_anchor": pl.Int64, "esa_recent": pl.Boolean,
}


def _days_before_anchor(frame: pl.DataFrame, dt_col: str, anchor_dates: pl.DataFrame, anchor_col: str) -> pl.DataFrame:
    """Join anchor dates and add `_days_before_anchor` (anchor - `dt_col`)
    and `_collect_day`, dropping rows where either date is missing."""
    frame = _to_datetime_col(frame, dt_col)
    if getattr(frame.schema[dt_col], "time_zone", None):
        frame = frame.with_columns(pl.col(dt_col).dt.replace_time_zone(None))
    anchors = _to_datetime_col(anchor_dates, anchor_col)
    return frame.join(anchors, on="DFCI_MRN", how="inner").with_columns(
        (pl.col(anchor_col) - pl.col(dt_col)).dt.total_days().alias("_days_before_anchor"),
        pl.col(dt_col).dt.date().alias("_collect_day"),
    ).drop_nulls("_days_before_anchor")


def build_bmi_feature(
    health_history: pl.DataFrame, anchor_dates: pl.DataFrame, anchor_col: str, window_days: int,
) -> pl.DataFrame:
    """`bmi` and `bmi__days_before_anchor` per patient from HEALTH_HISTORY
    rows: the latest in-window day's median, implausible values dropped."""
    lo, hi = BMI_PLAUSIBLE_RANGE
    bmi = health_history.filter(pl.col(ps.HH_TYPE) == ps.HH_BMI_TYPE).select(
        pl.col("DFCI_MRN").cast(pl.Int64, strict=False),
        pl.col(ps.HH_START_DT),
        pl.col(ps.HH_RESULTS).cast(pl.Float64, strict=False).alias("_value"),
        pl.lit("bmi").alias("_analyte_col_name"),
    ).filter(pl.col("_value").is_between(lo, hi))
    bmi = _days_before_anchor(bmi, ps.HH_START_DT, anchor_dates, anchor_col)
    return _latest_day_median(bmi, "bmi", anchor_col, window_days, "bmi")


def build_esa_feature(
    medications: pl.DataFrame, anchor_dates: pl.DataFrame, anchor_col: str, window_days: int,
) -> pl.DataFrame:
    """`esa_recent` per cohort patient: an ESA order started 0..window_days
    before the anchor (False when there is none)."""
    name = pl.concat_str(
        [pl.col(ps.MEDS_NCI_NM).fill_null(""), pl.col(ps.MEDS_OTHER_NM).fill_null("")], separator=" ",
    )
    esa = medications.select(
        pl.col("DFCI_MRN").cast(pl.Int64, strict=False), pl.col(ps.MEDS_START_DT), name.alias("_name"),
    ).filter(pl.col("_name").str.contains(ESA_NAME_PATTERN))
    esa = _days_before_anchor(esa, ps.MEDS_START_DT, anchor_dates, anchor_col).filter(
        pl.col("_days_before_anchor").is_between(0, window_days)
    )
    esa_mrns = esa.get_column("DFCI_MRN").unique().implode()
    return anchor_dates.select(
        "DFCI_MRN", pl.col("DFCI_MRN").is_in(esa_mrns).alias("esa_recent"),
    )


def _khorana_sources(cohort_df):
    cohort_mrns = cohort_df["DFCI_MRN"].cast(pl.Int64).unique().implode()
    health_history = ps.load_health_history(
        columns=["DFCI_MRN", ps.HH_TYPE, ps.HH_RESULTS, ps.HH_START_DT],
    ).filter(pl.col("DFCI_MRN").is_in(cohort_mrns) & (pl.col(ps.HH_TYPE) == ps.HH_BMI_TYPE)).collect()
    medications = ps.load_medications(
        columns=["DFCI_MRN", ps.MEDS_NCI_NM, ps.MEDS_OTHER_NM, ps.MEDS_START_DT],
    ).filter(pl.col("DFCI_MRN").is_in(cohort_mrns)).collect()
    return health_history, medications


def build_khorana_inputs(cohort_df: pl.DataFrame, anchor: str, window_days: int, *, sources=None) -> pl.DataFrame:
    """Load HEALTH_HISTORY and MEDICATIONS for the cohort and return
    `KHORANA_INPUTS_SCHEMA` columns, one row per cohort patient."""
    anchor_col = date_col(anchor)
    anchor_dates = cohort_df.select(pl.col("DFCI_MRN").cast(pl.Int64), anchor_col)
    health_history, medications = sources if sources is not None else _khorana_sources(cohort_df)
    bmi = build_bmi_feature(health_history, anchor_dates, anchor_col, window_days)
    esa = build_esa_feature(medications, anchor_dates, anchor_col, window_days)
    print(f"[published scores] Khorana inputs: BMI for {bmi.height:,}, "
          f"ESA for {int(esa['esa_recent'].sum()):,} of {anchor_dates.height:,} patients")
    return esa.join(bmi, on="DFCI_MRN", how="left").select(list(KHORANA_INPUTS_SCHEMA))


def build_eligibility(
    cohort_df: pl.DataFrame, anchor: str, careg: pl.DataFrame, cancer_group: pl.DataFrame, met_burden: pl.DataFrame,
) -> pl.DataFrame:
    """One row per cohort patient with the raw CANCER_GROUP, registry stage
    IV flag, "advanced" flag, diagnosis date/days-to-anchor, DLBCL/AGGR_NHL
    and SCLC-exclusion flags, Khorana site points, and per-score eligibility
    booleans."""
    anchor_col = date_col(anchor)

    diag = _to_datetime_col(careg, "DIAGNOSIS_DT").select(
        "DFCI_MRN",
        pl.col("DIAGNOSIS_DT").alias("_diagnosis_dt"),
        pl.col("_REGISTRY_STAGE"),
    ).sort("_diagnosis_dt").group_by("DFCI_MRN", maintain_order=True).first()

    base = (
        cohort_df.select("DFCI_MRN", pl.col(anchor_col).cast(pl.Datetime, strict=False).alias("_anchor_dt"))
        .join(cancer_group, on="DFCI_MRN", how="left")
        .join(diag, on="DFCI_MRN", how="left")
        .join(met_burden, on="DFCI_MRN", how="left")
    )

    base = base.with_columns(
        pl.col("N_MET_SITES").fill_null(0),
        (pl.col("_anchor_dt") - pl.col("_diagnosis_dt")).dt.total_days().alias("diagnosis_to_anchor_days"),
    )

    stage_iv_by_anchor = (
        (pl.col("_REGISTRY_STAGE") == 4) & pl.col("_diagnosis_dt").is_not_null()
        & (pl.col("_diagnosis_dt") <= pl.col("_anchor_dt"))
    )
    advanced = (pl.col("N_MET_SITES") >= 1) | stage_iv_by_anchor.fill_null(False)

    # CAREG has no histology column; the detailed type is CANCER_TYPE.parquet's
    # OncoTree GENOMICS_CANCER_TYPE (null for ICD-only patients).
    histology = (
        pl.col("GENOMICS_CANCER_TYPE").fill_null("")
        if "GENOMICS_CANCER_TYPE" in cancer_group.columns else pl.lit("")
    )
    hcc = pl.col("CANCER_GROUP") == "LIVER"
    # OncoTree RCC names; "Renal Clear Cell Carcinoma" lacks "renal cell".
    rcc = (pl.col("CANCER_GROUP") == "KIDNEY") & (
        histology.str.contains(RCC_HISTOLOGY_PATTERN) | (histology == "")
    )
    sclc_or_carcinoid = histology.str.contains(
        "|".join(SCLC_CARCINOID_EXCLUSION_NAMES), literal=False
    )
    dlbcl = histology.is_in(DLBCL_SUBTYPE_NAMES)

    base = base.with_columns(
        advanced.alias("_advanced"),
        hcc.alias("_hcc"),
        rcc.alias("_rcc"),
        sclc_or_carcinoid.alias("_sclc_or_carcinoid"),
        dlbcl.alias("_is_dlbcl"),
        (pl.col("_REGISTRY_STAGE") <= 3).fill_null(False).alias("_ann_arbor_lt3"),
        khorana_site_points_expr("CANCER_GROUP").alias("khorana_site_points"),
    )

    return base.with_columns(
        (pl.col("_advanced")).alias("mgps__eligible"),
        (pl.col("_advanced")).alias("rmh__eligible"),
        (pl.col("_advanced") & (pl.col("CANCER_GROUP") == "LUNG") & ~pl.col("_sclc_or_carcinoid")).alias("lipi__eligible"),
        (pl.col("_hcc")).alias("albi__eligible"),
        (pl.col("_hcc")).alias("meld__eligible"),
        ((pl.col("CANCER_GROUP") == "PROSTATE") & ~pl.col("_advanced")).alias("capra_mod__eligible"),
        (pl.col("CANCER_GROUP") == "AGGR_NHL").alias("ipi_noecog__eligible"),
        (pl.col("_advanced") & pl.col("_rcc")).alias("imdc_noecog__eligible"),
        (pl.col("_advanced") & pl.col("_rcc")).alias("mskcc_noecog__eligible"),
        (pl.col("CANCER_GROUP").is_not_null() & ~pl.col("CANCER_GROUP").is_in(KHORANA_INELIGIBLE_GROUPS))
        .alias("khorana__eligible"),
    ).with_columns(
        # A full score's population is its ECOG-free variant's.
        pl.col(f"{noecog}__eligible").alias(f"{full}__eligible") for noecog, full in ECOG_FREE_OF.items()
    )


def build_score_frame(
    cohort_df: pl.DataFrame, anchor: str, lab_features: pl.DataFrame, eligibility: pl.DataFrame, gleason: pl.DataFrame,
    performance_status: pl.DataFrame | None = None, khorana_inputs: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Join everything into one wide frame and score every catalog entry.
    `performance_status` is `_load_performance_status` output (None: no
    ECOG, so the full IPI/IMDC/MSKCC are incomplete for everyone).
    `khorana_inputs` is `build_khorana_inputs` output (None: no BMI, so
    Khorana is incomplete for everyone)."""
    if performance_status is None:
        performance_status = pl.DataFrame(schema=PERFORMANCE_STATUS_SCHEMA)
    if khorana_inputs is None:
        khorana_inputs = pl.DataFrame(schema=KHORANA_INPUTS_SCHEMA)
    age_column = age_col(anchor)

    gleason_at_dx = _to_datetime_col(
        gleason.join(eligibility.select("DFCI_MRN", "_diagnosis_dt"), on="DFCI_MRN", how="left"),
        "gleason_date",
    ).with_columns(
        (pl.col("gleason_date") - pl.col("_diagnosis_dt")).dt.total_days().alias("_gleason_offset")
    ).filter(
        (pl.col("_gleason_offset") >= -180) & (pl.col("_gleason_offset") <= 30)
        & (pl.col("gleason_date") <= pl.col("_diagnosis_dt").dt.offset_by("30d"))
    ).sort(pl.col("_gleason_offset").abs()).group_by("DFCI_MRN", maintain_order=True).first().select(
        "DFCI_MRN", "gleason_primary", "gleason_secondary"
    )

    frame = (
        cohort_df.select(
            "DFCI_MRN", pl.col(age_column).alias("age"),
            pl.col("GENDER").alias("gender") if "GENDER" in cohort_df.columns else pl.lit(None, dtype=pl.Int64).alias("gender"),
        )
        .join(lab_features, on="DFCI_MRN", how="left")
        .join(eligibility, on="DFCI_MRN", how="left")
        .join(gleason_at_dx, on="DFCI_MRN", how="left")
        .join(performance_status, on="DFCI_MRN", how="left")
        .join(khorana_inputs, on="DFCI_MRN", how="left")
    )

    # PSA and clinical-T are not independently confirmed against a real
    # CAREG column name locally (data lives only on the cluster); left as
    # null placeholders so CAPRA is complete-case-excluded rather than
    # silently wrong until the audit confirms the real column names.
    frame = frame.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("psa"),
        pl.lit(None, dtype=pl.Boolean).alias("clinical_t_ge_t3a"),
        pl.lit(None, dtype=pl.Int64).alias("n_extranodal_sites"),
        pl.col("N_MET_SITES").alias("n_met_sites"),
        pl.lit(1).alias("ann_arbor_stage_ge_3_int"),
    )
    frame = frame.with_columns(
        (~pl.col("_ann_arbor_lt3")).fill_null(False).alias("ann_arbor_stage_ge_3"),
    )

    eligibility_exprs = {
        score_id: pl.col(f"{score_id}__eligible").fill_null(False) for score_id in CATALOG_SCORE_IDS
    }
    catalog = build_catalog(CATALOG_COLUMNS, eligibility_exprs)

    out = frame
    for score in catalog.values():
        points, complete, missing = score_expr(score)
        out = out.with_columns(points, complete, missing)
        points_col = f"{score.id}__continuous" if score.continuous_formula is not None else f"{score.id}__points"
        if score.continuous_formula is not None:
            out = out.with_columns(score.continuous_formula)
        out = out.with_columns(group_expr(score, points_col).alias(f"{score.id}__group"))
        for item in score.items:
            out = out.with_columns(item.point_expr.alias(f"{score.id}__item_{item.name}"))

    return out


def build_coverage(score_frame: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for score_id in CATALOG_SCORE_IDS:
        eligible = score_frame.filter(pl.col(f"{score_id}__eligible"))
        rows.append({
            "score": score_id,
            "stratum": "all",
            "n_eligible": eligible.height,
            "n_complete": eligible.filter(pl.col(f"{score_id}__complete")).height,
            "n_events_placeholder": 0,
        })
    return pl.DataFrame(rows, schema=COVERAGE_SCHEMA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", choices=sorted(ANCHORS), default=DEFAULT_ANCHOR)
    parser.add_argument("--lab-window-days", type=int, nargs="+", default=[DEFAULT_LAB_WINDOW_DAYS])
    args = parser.parse_args()
    anchor = args.anchor
    require_own_inputs("build_published_scores", FEATURE_PATH)
    os.makedirs(FEATURE_PATH, exist_ok=True)

    cohort_df = _load_cohort_df()
    met_burden = _load_met_burden(anchor)
    careg = _load_careg_frame()
    cancer_group = _load_cancer_group()
    gleason = _load_gleason()
    performance_status = _load_performance_status(anchor)

    eligibility = build_eligibility(cohort_df, anchor, careg, cancer_group, met_burden)
    labs = _harmonized_labs(cohort_df, anchor)
    sources = _khorana_sources(cohort_df)
    for window_days in dict.fromkeys(args.lab_window_days):
        lab_features = build_lab_features(cohort_df, anchor, window_days, labs=labs)
        khorana_inputs = build_khorana_inputs(cohort_df, anchor, window_days, sources=sources)
        score_frame = build_score_frame(
            cohort_df, anchor, lab_features, eligibility, gleason, performance_status, khorana_inputs,
        )

        required = ["DFCI_MRN"] + [
            f"{s}__{suffix}" for s in CATALOG_SCORE_IDS for suffix in ("eligible", "complete")
        ]
        assert_schema(score_frame, "published_scores_df", required_cols=required, key_col="DFCI_MRN")

        suffix = anchor_suffix(anchor)
        lab_suffix = "" if window_days == DEFAULT_LAB_WINDOW_DAYS else f"__lab{window_days}d"
        out_path = os.path.join(FEATURE_PATH, f"published_scores_df{suffix}{lab_suffix}.csv.gz")
        # CSV can't hold the list-typed `{score}__missing_items` columns -- join
        # them to a comma-separated string only at this write boundary so
        # `score_expr` can keep returning a true list expression for in-memory
        # consumers (e.g. tests/test_published_scores_formulas.py).
        missing_items_cols = [f"{s}__missing_items" for s in CATALOG_SCORE_IDS]
        score_frame.with_columns(
            pl.col(col).list.join(",") for col in missing_items_cols
        ).write_csv(out_path, compression="gzip")

        coverage = build_coverage(score_frame)
        coverage_path = os.path.join(FEATURE_PATH, f"published_scores_coverage{suffix}{lab_suffix}.csv.gz")
        coverage.write_csv(coverage_path, compression="gzip")


if __name__ == "__main__":
    main()
