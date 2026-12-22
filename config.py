"""Paths for the v2 text project, defined once.

Three kinds of location, kept apart on purpose:

* **Outputs** live under ``DATA_PATH`` and ``FIGURE_ROOT``: the endpoint tables and prediction
  frames (with the at-risk rule), every model result, the figure data and the figures.
* **Reused inputs** come from the ``clinical_text_embedding_project`` data folder and are only
  ever read: the cohort and time-stamped diagnosis codes, the phecode lookups, the covariates
  for both time zeros, the published-score tables, the note embeddings and the medication-class
  table. v1 builds them the same way, so v2 does not recompute them.
* **Raw inputs** (PROFILE clinical data, PRS matrix, metastasis tables) are read-only and are
  only needed in full when the reused inputs are rebuilt.

To rebuild the reused inputs from the raw tables, set ``V2_INPUT_DATA_PATH`` to a folder of your
own (``DATA_PATH`` works) and run the optional stages of ``run_pipeline.py``. The scripts that
write them refuse to run while that variable points at the v1 folder.

``R/config.R`` mirrors these paths and must stay in step with this file.
"""
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# --- Outputs ---------------------------------------------------------------------------------
DATA_PATH = os.environ.get("V2_DATA_PATH", "/data/gusev/USERS/jpconnor/data/v2_text_project/")
FIGURE_ROOT = os.environ.get("V2_FIGURE_ROOT", "/data/gusev/USERS/jpconnor/figures/v2_text_project/")

SURV_PATH = os.path.join(DATA_PATH, "time-to-event_analysis/")
RESULTS_PATH = os.path.join(SURV_PATH, "results/")
# Prepared figure-data CSVs: figures/prep/* write here and the R scripts read from here.
FIGURE_DATA_DIR = os.environ.get("V2_FIGURE_DATA_DIR", os.path.join(DATA_PATH, "figure_data/"))

FIGURE_OUT_DIR = os.environ.get("V2_FIGURES_OUT", os.path.join(FIGURE_ROOT, "manuscript_figures/"))
PNG_OUT_DIR = os.path.join(FIGURE_OUT_DIR, "png/")
PDF_OUT_DIR = os.path.join(FIGURE_OUT_DIR, "pdf/")

# --- Reused inputs (read-only unless V2_INPUT_DATA_PATH names a folder of your own) -----------
LEGACY_DATA_PATH = os.environ.get(
    "V2_LEGACY_DATA_PATH", "/data/gusev/USERS/jpconnor/data/clinical_text_embedding_project/")
INPUT_DATA_PATH = os.environ.get("V2_INPUT_DATA_PATH") or LEGACY_DATA_PATH
REUSING_V1_INPUTS = os.path.realpath(INPUT_DATA_PATH) == os.path.realpath(LEGACY_DATA_PATH)

# cohort_df.parquet, cohort_attrition.json, timestamped_icd_info.parquet
COHORT_PATH = os.path.join(INPUT_DATA_PATH, "time-to-event_analysis/")
# ICD-10 -> phecode mapping and phecode descriptions
CODE_PATH = os.path.join(INPUT_DATA_PATH, "code_data/")
# covariates for both time zeros, and the published-score tables
FEATURE_PATH = os.path.join(INPUT_DATA_PATH, "clinical_and_genomic_features/")


def require_own_inputs(what: str, folder: str) -> None:
    """Stop a script that rebuilds a reused input from writing into the v1 data folder."""
    legacy = os.path.realpath(LEGACY_DATA_PATH)
    if os.path.commonpath([legacy, os.path.realpath(folder)]) == legacy:
        raise SystemExit(
            f"{what} rebuilds an input that v2 reuses from {legacy}, which this project never "
            f"writes to. To rebuild the inputs, set V2_INPUT_DATA_PATH to a folder of your own "
            f"(for example {DATA_PATH}) and run the cohort, code_lookups, covariates and "
            f"published_scores stages there.")


NOTES_META_FILE = "full_clinical_notes_embeddings_metadata.parquet"
NOTES_ARRAY_FILE = "full_clinical_notes_embeddings_as_array.npy.zst"


def _resolve_notes_path() -> str:
    """The v2 embedding store when one has been built, otherwise the legacy store."""
    override = os.environ.get("V2_NOTES_PATH")
    if override:
        return os.path.join(override, "")
    own = os.path.join(DATA_PATH, "batched_datasets/processed_datasets/")
    if os.path.exists(os.path.join(own, NOTES_META_FILE)):
        return own
    return os.path.join(LEGACY_DATA_PATH, "batched_datasets/processed_datasets/")


NOTES_PATH = _resolve_notes_path()
MED_CLASSES_FILE = os.environ.get(
    "V2_MED_CLASSES_FILE", os.path.join(LEGACY_DATA_PATH, "GPT_generated_med_classes.csv"))

# --- Raw inputs (read-only, owned by other projects) -----------------------------------------
PROFILE_PATH = "/data/gusev/PROFILE/CLINICAL/"
PROFILE_DATA_PATH = os.environ.get("PROFILE_DATA_PATH", "/data/gusev/USERS/jpconnor/data/PROFILE_DATA/")
CLINICAL_NOTES_PATH = os.path.join(PROFILE_DATA_PATH, "CLINICAL_NOTES/")
CANCER_ANNOTATIONS_PATH = os.path.join(PROFILE_DATA_PATH, "CANCER_ANNOTATIONS/")

TREATMENT_FILE = "/data/gusev/USERS/mjsaleh/profile_lines_of_rx/profile_rxlines.csv"
PRS_MATRIX_FILE = "/data/gusev/USERS/mjsaleh/PRS_PGScatalog/pgs_matrix_with_avg.tsv"

METS_PROJECT = "/data/gusev/Recurrent_Mets_Project/"
PROCESSED_DATA_PATH = os.path.join(METS_PROJECT, "clinical_to_ag/")

# LLM-derived Gleason timeline (neighbouring LLM_annotations repo), used by the CAPRA score.
LLM_ANNOTATIONS_DATA_PATH = os.environ.get(
    "LLM_ANNOTATIONS_DATA_PATH", "/data/gusev/USERS/jpconnor/data/LLM_annotations/")
GLEASON_TIMELINE_PATH = os.environ.get(
    "GLEASON_TIMELINE_PATH",
    os.path.join(LLM_ANNOTATIONS_DATA_PATH, "LLM_gleason_timeline/gleason_timeline.parquet"))
