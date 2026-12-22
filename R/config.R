# Single source of truth for REPO_ROOT, DATA_PATH and paths derived from them, the R
# counterpart to config.py. Every R entry point sources this file by its absolute
# path, and every other repo file is reached through REPO_ROOT, so scripts run from
# any working directory.

REPO_ROOT <- "/data/gusev/USERS/jpconnor/code/v2_text_project"

DATA_PATH <- Sys.getenv("V2_DATA_PATH", "/data/gusev/USERS/jpconnor/data/v2_text_project/")

SURV_PATH       <- file.path(DATA_PATH, "time-to-event_analysis")
RESULTS_PATH    <- file.path(SURV_PATH, "results")

# Inputs reused from clinical_text_embedding_project, read-only unless
# V2_INPUT_DATA_PATH names a folder of your own (see config.py).
LEGACY_DATA_PATH <- Sys.getenv(
  "V2_LEGACY_DATA_PATH",
  unset = "/data/gusev/USERS/jpconnor/data/clinical_text_embedding_project/"
)
INPUT_DATA_PATH <- Sys.getenv("V2_INPUT_DATA_PATH", unset = "")
if (!nzchar(INPUT_DATA_PATH)) INPUT_DATA_PATH <- LEGACY_DATA_PATH
COHORT_PATH     <- file.path(INPUT_DATA_PATH, "time-to-event_analysis")
CODE_PATH       <- file.path(INPUT_DATA_PATH, "code_data")
FEATURE_PATH    <- file.path(INPUT_DATA_PATH, "clinical_and_genomic_features")

# Stop a script that rebuilds a reused input from writing into the v1 data folder.
require_own_inputs <- function(what, folder) {
  legacy <- normalizePath(LEGACY_DATA_PATH, mustWork = FALSE)
  target <- normalizePath(folder, mustWork = FALSE)
  inside <- identical(target, legacy) ||
    startsWith(target, paste0(sub("/+$", "", legacy), "/"))
  if (inside) {
    stop(sprintf(paste0(
      "%s rebuilds an input that v2 reuses from %s, which this project never writes to. ",
      "To rebuild the inputs, set V2_INPUT_DATA_PATH to a folder of your own (for example %s) ",
      "and run the cohort, code_lookups, covariates and published_scores stages there."),
      what, legacy, DATA_PATH), call. = FALSE)
  }
}
# Prepared figure-data CSVs, written by figures/prep/* and read by the plot
# scripts here. Must stay in lockstep with FIGURE_DATA_DIR in config.py --
# including the V2_FIGURE_DATA_DIR override, or an override set for the
# Python prep tier would leave the R tier reading the old location.
FIGURE_DATA_DIR <- Sys.getenv(
  "V2_FIGURE_DATA_DIR",
  unset = file.path(DATA_PATH, "figure_data")
)

# Figure rendering output (Python figure-data prep + R plotting share this).
FIGURE_ROOT <- Sys.getenv("V2_FIGURE_ROOT", "/data/gusev/USERS/jpconnor/figures/v2_text_project/")
FIGURE_OUT_DIR <- Sys.getenv(
  "V2_FIGURES_OUT",
  unset = file.path(FIGURE_ROOT, "manuscript_figures")
)
PNG_OUT_DIR <- file.path(FIGURE_OUT_DIR, "png")
PDF_OUT_DIR <- file.path(FIGURE_OUT_DIR, "pdf")
