"""Confirm every reused input is in place before any dataset is built.

v2 does not rebuild the cohort, diagnosis codes, phecode lookups, covariates, published-score
tables or note embeddings: it reads the ones ``clinical_text_embedding_project`` already built
(``config.INPUT_DATA_PATH``, ``config.NOTES_PATH``). This step lists them and stops if one is
missing, then repeats the sequencing-date check on the somatic features: every eligible patient's
features must come from the report dated on their sequencing date, the time zero of the modality
comparison.

    python -m pipelines.preprocessing.check_inputs
"""

from __future__ import annotations

import os

import polars as pl

from anchors import ANCHORS, MULTIMODAL_ANCHOR, anchor_suffix
from config import (CODE_PATH, COHORT_PATH, FEATURE_PATH, INPUT_DATA_PATH, MED_CLASSES_FILE,
                    NOTES_ARRAY_FILE, NOTES_META_FILE, NOTES_PATH, PROCESSED_DATA_PATH)
from schemes import feature_file
from shared.feature_tables import read_features

ANCHOR_FEATURES = ("cancer_type_df.csv.gz", "cancer_stage_df.csv.gz", "complete_somatic_data_df.csv.gz",
                   "categorical_treatment_data_by_line.csv.gz", "met_burden_df.csv.gz")
LAB_WINDOWS = (30, 90)
DEFAULT_LAB_WINDOW = 30
REPORT_DT = "REPORT_DT"

REBUILD_HINT = ("To build the missing inputs, set V2_INPUT_DATA_PATH to a folder of your own and run "
                "`python run_pipeline.py cohort code_lookups covariates published_scores`.")


def required_inputs() -> list[tuple[str, str]]:
    """(what it is, path) for every file the default pipeline reads but does not build."""
    items = [
        ("cohort", os.path.join(COHORT_PATH, "cohort_df.parquet")),
        ("time-stamped diagnosis codes", os.path.join(COHORT_PATH, "timestamped_icd_info.parquet")),
        ("ICD-10 to phecode mapping", os.path.join(CODE_PATH, "icd10_to_phecode_mapping.csv")),
        ("phecode descriptions", os.path.join(CODE_PATH, "phecode_descriptions.csv")),
        ("germline (PRS) features", os.path.join(FEATURE_PATH, "complete_germline_data_df.csv.gz")),
    ]
    for anchor in sorted(ANCHORS):
        suffix = anchor_suffix(anchor)
        items += [(f"{name.split('.')[0]} ({anchor})", os.path.join(FEATURE_PATH, feature_file(name, anchor)))
                  for name in ANCHOR_FEATURES]
        items.append((f"note-documented scores ({anchor})",
                      os.path.join(FEATURE_PATH, f"published_scores_note_df{suffix}.csv.gz")))
        for window in LAB_WINDOWS:
            lab = "" if window == DEFAULT_LAB_WINDOW else f"__lab{window}d"
            items.append((f"published scores ({anchor}, {window}-day labs)",
                          os.path.join(FEATURE_PATH, f"published_scores_df{suffix}{lab}.csv.gz")))
    items += [
        ("note-embedding metadata", os.path.join(NOTES_PATH, NOTES_META_FILE)),
        ("note-embedding array", os.path.join(NOTES_PATH, NOTES_ARRAY_FILE)),
        ("medication classes", MED_CLASSES_FILE),
        ("metastasis tables", PROCESSED_DATA_PATH),
    ]
    return items


def missing_inputs() -> list[tuple[str, str]]:
    return [(label, path) for label, path in required_inputs() if not os.access(path, os.R_OK)]


def _report_dates(path: str) -> pl.DataFrame:
    """DFCI_MRN and the report date of the somatic features, whatever type the file stores it as."""
    frame = read_features(path, columns=["DFCI_MRN", REPORT_DT])
    if frame.schema[REPORT_DT] == pl.String:
        parsed = frame.with_columns(pl.col(REPORT_DT).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False))
        unreadable = parsed[REPORT_DT].null_count() - frame[REPORT_DT].null_count()
        if unreadable:
            raise ValueError(f"{unreadable} report dates in {path} could not be read as dates")
        frame = parsed
    return frame


def check_sequencing_somatic() -> dict:
    """Run the covariate builder's sequencing-date check on the somatic features being reused."""
    from pipelines.preprocessing.generate_all_non_text_covariates import check_anchor_report_included

    cohort = pl.read_parquet(os.path.join(COHORT_PATH, "cohort_df.parquet"),
                             columns=["DFCI_MRN", "eligible_sequencing", "sequencing_date"])
    somatic = _report_dates(os.path.join(
        FEATURE_PATH, feature_file("complete_somatic_data_df.csv.gz", MULTIMODAL_ANCHOR)))
    return check_anchor_report_included(somatic, cohort)


def main() -> None:
    print(f"Reused inputs: {INPUT_DATA_PATH}")
    missing = dict(missing_inputs())
    for label, path in required_inputs():
        print(f"  {'MISSING' if label in missing else 'ok     '}  {label}: {path}")
    if missing:
        raise SystemExit(f"{len(missing)} input(s) cannot be read. {REBUILD_HINT}")
    try:
        check_sequencing_somatic()
    except (AssertionError, ValueError) as exc:
        raise SystemExit(
            f"The reused sequencing-date somatic features failed the check: {exc}. {REBUILD_HINT}") from exc
    print("All reused inputs are in place.")


if __name__ == "__main__":
    main()
