"""Text-only results are treatment-anchored; every multimodal path is sequencing-anchored."""
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anchors  # noqa: E402
import schemes  # noqa: E402
from figures.prep import figure3, figure3_combined, within_cancer  # noqa: E402
from pipelines.preprocessing import data_availability  # noqa: E402
from pipelines.training import run_feature_comp_task, run_full_cohort_event  # noqa: E402


def test_multimodal_anchor_is_the_sequencing_date():
    assert anchors.MULTIMODAL_ANCHOR == "sequencing"
    assert anchors.date_col(anchors.MULTIMODAL_ANCHOR) == "sequencing_date"
    assert anchors.note_time_col(anchors.MULTIMODAL_ANCHOR) == "NOTE_TIME_REL_SEQUENCING"
    assert anchors.age_col(anchors.MULTIMODAL_ANCHOR) == "AGE_AT_SEQUENCING"


def test_result_and_feature_paths():
    text = schemes.full_cohort_risk_dir("death_met", "death")
    multimodal = schemes.feature_held_out_dir("death_met", "death")
    assert "anchor_sequencing" not in text
    assert multimodal.endswith("death_met_results/anchor_sequencing/held_out_risk_scores/death")
    assert schemes.feature_comps_root("icd3_post").endswith("anchor_sequencing/feature_comps")
    assert schemes.embedding_file("death_met", "sequencing") == "death_met_embedding_prediction_df__sequencing.parquet"
    assert schemes.feature_file("complete_somatic_data_df.csv.gz", "sequencing") == \
        "complete_somatic_data_df__sequencing.csv.gz"
    assert schemes.feature_file("complete_somatic_data_df.csv.gz", "treatment") == "complete_somatic_data_df.csv.gz"
    # PRS is germline: one file whatever the anchor.
    assert schemes.feature_file("complete_germline_data_df.csv.gz", "sequencing") == "complete_germline_data_df.csv.gz"


def test_runner_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--scheme", "death_met", "--event", "death", "--modality", "all"])
    assert run_feature_comp_task._parse_args().anchor == "sequencing"
    monkeypatch.setattr(sys, "argv", ["x", "--scheme", "death_met", "--event", "death"])
    assert run_full_cohort_event._parse_args().anchor == "treatment"


def test_figure_3_prep_reads_only_sequencing_anchored_outputs():
    for module in (figure3, figure3_combined):
        source = inspect.getsource(module)
        assert "scheme_results_dir(" not in source, module.__name__
        assert "MULTIMODAL_ANCHOR" in source
    assert within_cancer.PHASE_ANCHORS == {"fig2": "treatment", "fig3": "sequencing",
                                           "os_sequencing": "sequencing"}
    assert "MULTIMODAL_ANCHOR" in inspect.getsource(data_availability.modality_mrn_sets)
