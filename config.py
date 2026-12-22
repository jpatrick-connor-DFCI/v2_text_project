"""Paths for the v2 text project, defined once.

Three kinds of location, kept apart on purpose:

* **Outputs** (everything this repo writes) live under ``DATA_PATH`` and ``FIGURE_ROOT``.
* **Raw inputs** (PROFILE clinical data, PRS matrix, treatment lines) are read-only.
* **Legacy inputs** are two artifacts of ``clinical_text_embedding_project`` that v2 reuses
  rather than recomputes: the Clinical ModernBERT note-embedding store (days of GPU time)
  and the hand-curated medication-class table. They are only ever read. Building a v2
  embedding store with the scripts in ``pipelines/preprocessing`` writes under
  ``DATA_PATH``, and ``NOTES_PATH`` then picks that store up automatically.

``R/config.R`` mirrors the output paths and must stay in step with this file.
"""
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# --- Outputs ---------------------------------------------------------------------------------
DATA_PATH = os.environ.get("V2_DATA_PATH", "/data/gusev/USERS/jpconnor/data/v2_text_project/")
FIGURE_ROOT = os.environ.get("V2_FIGURE_ROOT", "/data/gusev/USERS/jpconnor/figures/v2_text_project/")

CODE_PATH = os.path.join(DATA_PATH, "code_data/")
SURV_PATH = os.path.join(DATA_PATH, "time-to-event_analysis/")
FEATURE_PATH = os.path.join(DATA_PATH, "clinical_and_genomic_features/")
RESULTS_PATH = os.path.join(SURV_PATH, "results/")
# Prepared figure-data CSVs: figures/prep/* write here and the R scripts read from here.
FIGURE_DATA_DIR = os.environ.get("V2_FIGURE_DATA_DIR", os.path.join(DATA_PATH, "figure_data/"))

FIGURE_OUT_DIR = os.environ.get("V2_FIGURES_OUT", os.path.join(FIGURE_ROOT, "manuscript_figures/"))
PNG_OUT_DIR = os.path.join(FIGURE_OUT_DIR, "png/")
PDF_OUT_DIR = os.path.join(FIGURE_OUT_DIR, "pdf/")

# --- Legacy inputs (read-only) ---------------------------------------------------------------
LEGACY_DATA_PATH = os.environ.get(
    "V2_LEGACY_DATA_PATH", "/data/gusev/USERS/jpconnor/data/clinical_text_embedding_project/")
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
