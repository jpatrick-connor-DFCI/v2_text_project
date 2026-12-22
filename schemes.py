"""The endpoint-scheme registry: where each scheme's inputs and results live.

Text-only results (``full_cohort``, ``full_cohort_risk_scores``) use the treatment anchor;
multimodal results (``feature_comps``, ``held_out_risk_scores``) use ``MULTIMODAL_ANCHOR``
and therefore sit under ``<scheme results>/anchor_sequencing/``.
"""
import os

import polars as pl

from anchors import DEFAULT_ANCHOR, MULTIMODAL_ANCHOR, anchor_suffix, ensure_anchor
from config import SURV_PATH

SCHEMES: dict[str, dict[str, str]] = {
    "icd3_post": {
        "embedding_file": "level_3_ICD_post_embedding_prediction_df.parquet",
        "results_dir": "level_3_ICD_post_results",
    },
    "icd4_post": {
        "embedding_file": "level_4_ICD_post_embedding_prediction_df.parquet",
        "results_dir": "level_4_ICD_post_results",
    },
    "phecode_post": {
        "embedding_file": "phecode_post_embedding_prediction_df.parquet",
        "results_dir": "phecode_post_results",
    },
    "death_met": {
        "embedding_file": "death_met_embedding_prediction_df.parquet",
        "results_dir": "death_met_results",
    },
    # Curated-ICD and phecode VTE endpoints (shared/vte.py), with prior-VTE
    # patients excluded; the Khorana comparison's endpoint.
    "vte": {
        "embedding_file": "vte_embedding_prediction_df.parquet",
        "results_dir": "vte_results",
    },
}


def ensure_scheme(scheme: str) -> str:
    if scheme not in SCHEMES:
        valid = ", ".join(sorted(SCHEMES))
        raise ValueError(f"Unsupported scheme '{scheme}'. Valid options: {valid}")
    return scheme


def embedding_file(scheme: str, anchor: str = DEFAULT_ANCHOR) -> str:
    """Embedding-prediction filename for `scheme`. Non-default anchors insert
    `anchor_suffix()` before the extension, e.g.
    `death_met_embedding_prediction_df__sequencing.parquet`; `treatment`
    reproduces the current filename exactly."""
    base = SCHEMES[ensure_scheme(scheme)]["embedding_file"]
    suffix = anchor_suffix(ensure_anchor(anchor))
    if not suffix:
        return base
    stem, ext = os.path.splitext(base)
    return f"{stem}{suffix}{ext}"


def scheme_results_dir(scheme: str, anchor: str = DEFAULT_ANCHOR) -> str:
    """Results directory for `scheme`. Non-default anchors nest under
    `<scheme_results_dir>/anchor_<anchor>/`, leaving the `treatment` path
    byte-identical to before anchors existed."""
    base = os.path.join(SURV_PATH, "results", SCHEMES[ensure_scheme(scheme)]["results_dir"])
    ensure_anchor(anchor)
    if anchor == DEFAULT_ANCHOR:
        return base
    return os.path.join(base, f"anchor_{anchor}")


def get_output_dir(scheme: str, run_type: str, anchor: str = DEFAULT_ANCHOR) -> str:
    """Result subdirectory for a training run, created if missing."""
    valid_run_types = {"full_cohort", "feature_comps", "full_cohort_risk_scores"}
    if run_type not in valid_run_types:
        raise ValueError(f"run_type must be one of {sorted(valid_run_types)}")
    out = os.path.join(scheme_results_dir(scheme, anchor), run_type)
    os.makedirs(out, exist_ok=True)
    return out


def full_cohort_event_dir(scheme: str, event: str, anchor: str = DEFAULT_ANCHOR) -> str:
    return os.path.join(scheme_results_dir(scheme, anchor), "full_cohort", event)


def full_cohort_risk_dir(scheme: str, event: str, anchor: str = DEFAULT_ANCHOR) -> str:
    return os.path.join(scheme_results_dir(scheme, anchor), "full_cohort_risk_scores", event)


def feature_comps_root(scheme: str, anchor: str = MULTIMODAL_ANCHOR) -> str:
    """Per-event hold-out metrics of every modality model."""
    return os.path.join(scheme_results_dir(scheme, anchor), "feature_comps")


def feature_held_out_root(scheme: str, anchor: str = MULTIMODAL_ANCHOR) -> str:
    """Per-event out-of-fold risk scores of every modality model."""
    return os.path.join(scheme_results_dir(scheme, anchor), "held_out_risk_scores")


def feature_held_out_dir(scheme: str, event: str, anchor: str = MULTIMODAL_ANCHOR) -> str:
    return os.path.join(feature_held_out_root(scheme, anchor), event)


def feature_file(filename: str, anchor: str = DEFAULT_ANCHOR) -> str:
    """Anchor-routed filename of a time-dependent feature file (PRS is anchor-free)."""
    if filename.startswith("complete_germline_data_df"):
        return filename
    stem, ext = filename.split(".csv", 1)
    return f"{stem}{anchor_suffix(ensure_anchor(anchor))}.csv{ext}"


def load_embedding_prediction_df(scheme: str, anchor: str = DEFAULT_ANCHOR, *,
                                 outcomes_only: bool = False, extra_columns=()) -> pl.DataFrame:
    path = os.path.join(SURV_PATH, embedding_file(scheme, anchor))
    if not outcomes_only:
        return pl.read_parquet(path)
    names = pl.read_parquet_schema(path).names()
    events = {c[3:] for c in names if c.startswith("tt_")}
    keep = events | {"tt_" + c for c in events} | {"DFCI_MRN", "CANCER_TYPE_BRAIN", *extra_columns}
    return pl.read_parquet(path, columns=[c for c in names if c in keep])


def list_trained_events(scheme: str, anchor: str = DEFAULT_ANCHOR) -> list[str]:
    """Events under <scheme>/full_cohort/ that have both text and base test files."""
    train_root = os.path.join(scheme_results_dir(scheme, anchor), "full_cohort")
    if not os.path.isdir(train_root):
        return []
    out = []
    for event in sorted(os.listdir(train_root)):
        text_fp = os.path.join(train_root, event, "text_test.csv")
        base_fp = os.path.join(train_root, event, "base_test.csv")
        if os.path.exists(text_fp) and os.path.exists(base_fp):
            out.append(event)
    return out
