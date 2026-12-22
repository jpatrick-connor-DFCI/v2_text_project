"""The time-zero-anchor registry.

Every survival model predicts from one of two time zeros:

* ``treatment``  first systemic treatment. The text-only analyses (Figures 2, 4 and 5).
* ``sequencing`` the date of the patient's first genomic report. The multimodal comparison
  (Figure 3) is anchored here so the somatic profile is known at time zero: every modality,
  text included, is built from data on or before the sequencing date, and the sequencing
  report dated that day is part of the somatic features.

``treatment`` paths and filenames carry no suffix; ``sequencing`` ones carry ``__sequencing``
(files) or sit under ``anchor_sequencing/`` (result directories).
"""

ANCHORS: dict[str, dict[str, str]] = {
    "treatment": {
        "date_col": "first_treatment_date",
        "note_time_col": "NOTE_TIME_REL_TREATMENT",
        "age_col": "AGE_AT_TREATMENTSTART",
    },
    "sequencing": {
        "date_col": "sequencing_date",
        "note_time_col": "NOTE_TIME_REL_SEQUENCING",
        "age_col": "AGE_AT_SEQUENCING",
    },
}
DEFAULT_ANCHOR = "treatment"
# Time zero of every multimodal (feature-comparison) model.
MULTIMODAL_ANCHOR = "sequencing"


def ensure_anchor(anchor: str) -> str:
    if anchor not in ANCHORS:
        valid = ", ".join(sorted(ANCHORS))
        raise ValueError(f"Unsupported anchor '{anchor}'. Valid options: {valid}")
    return anchor


def date_col(anchor: str) -> str:
    return ANCHORS[ensure_anchor(anchor)]["date_col"]


def note_time_col(anchor: str) -> str:
    return ANCHORS[ensure_anchor(anchor)]["note_time_col"]


def age_col(anchor: str) -> str:
    return ANCHORS[ensure_anchor(anchor)]["age_col"]


def anchor_suffix(anchor: str) -> str:
    """Path/filename suffix for a non-default anchor; empty for `treatment`."""
    ensure_anchor(anchor)
    return "" if anchor == DEFAULT_ANCHOR else f"__{anchor}"
