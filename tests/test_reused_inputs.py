"""Inputs are read from the v1 data folder, outputs go to the v2 folder, and v1 is never written to."""

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

import config
from pipelines.preprocessing import check_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
REBUILD_MODULES = ["build_cohort", "extract_ICD_times", "generate_all_non_text_covariates",
                   "audit_published_score_inputs", "extract_note_scores", "build_published_scores"]


def _paths(**env):
    code = ("import config, json; print(json.dumps({k: getattr(config, k) for k in "
            "('COHORT_PATH', 'CODE_PATH', 'FEATURE_PATH', 'SURV_PATH', 'RESULTS_PATH', 'FIGURE_DATA_DIR')}))")
    clean = {k: v for k, v in os.environ.items() if not k.startswith("V2_")}
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env={**clean, **env},
                         capture_output=True, text=True, check=True).stdout
    return __import__("json").loads(out)


def test_inputs_come_from_v1_and_outputs_go_to_v2():
    paths = _paths(V2_DATA_PATH="/new/", V2_LEGACY_DATA_PATH="/old/")
    assert all(paths[k].startswith("/old/") for k in ("COHORT_PATH", "CODE_PATH", "FEATURE_PATH"))
    assert all(paths[k].startswith("/new/") for k in ("SURV_PATH", "RESULTS_PATH", "FIGURE_DATA_DIR"))


def test_an_input_folder_of_your_own_replaces_v1_for_every_reused_input():
    paths = _paths(V2_DATA_PATH="/new/", V2_LEGACY_DATA_PATH="/old/", V2_INPUT_DATA_PATH="/mine/")
    assert all(paths[k].startswith("/mine/") for k in ("COHORT_PATH", "CODE_PATH", "FEATURE_PATH"))
    assert paths["SURV_PATH"].startswith("/new/")


def test_writing_inside_the_v1_folder_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LEGACY_DATA_PATH", str(tmp_path / "v1"))
    with pytest.raises(SystemExit, match="never\\s+writes to"):
        config.require_own_inputs("build_cohort", str(tmp_path / "v1" / "time-to-event_analysis"))
    config.require_own_inputs("build_cohort", str(tmp_path / "v1_copy" / "time-to-event_analysis"))
    config.require_own_inputs("build_cohort", str(tmp_path / "mine"))


@pytest.mark.parametrize("module", REBUILD_MODULES)
def test_every_input_builder_stops_before_touching_v1(tmp_path, module):
    v1 = tmp_path / "v1"
    env = {**os.environ, "V2_LEGACY_DATA_PATH": str(v1), "V2_DATA_PATH": str(tmp_path / "v2")}
    env.pop("V2_INPUT_DATA_PATH", None)
    done = subprocess.run([sys.executable, "-m", f"pipelines.preprocessing.{module}"], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode != 0
    assert "never writes to" in done.stderr
    assert not v1.exists()


def _reused_inputs(tmp_path, monkeypatch, report_date):
    inputs, notes = tmp_path / "v1", tmp_path / "notes"
    monkeypatch.setattr(check_inputs, "COHORT_PATH", str(inputs / "time-to-event_analysis"))
    monkeypatch.setattr(check_inputs, "CODE_PATH", str(inputs / "code_data"))
    monkeypatch.setattr(check_inputs, "FEATURE_PATH", str(inputs / "clinical_and_genomic_features"))
    monkeypatch.setattr(check_inputs, "NOTES_PATH", str(notes))
    monkeypatch.setattr(check_inputs, "MED_CLASSES_FILE", str(inputs / "med_classes.csv"))
    monkeypatch.setattr(check_inputs, "PROCESSED_DATA_PATH", str(tmp_path / "mets"))
    for _label, path in check_inputs.required_inputs():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).touch()
    pl.DataFrame({
        "DFCI_MRN": [1, 2, 3],
        "eligible_sequencing": [True, True, False],
        "sequencing_date": [datetime(2020, 1, 5, 9), datetime(2021, 3, 1), datetime(2019, 7, 7)],
    }).write_parquet(inputs / "time-to-event_analysis" / "cohort_df.parquet")
    # Patient 2 has no somatic results; the file stores report dates as text, as a v1 CSV does.
    pl.DataFrame({"DFCI_MRN": [1], "REPORT_DT": [report_date], "TP53_SNV": [1]}).write_csv(
        inputs / "clinical_and_genomic_features" / "complete_somatic_data_df__sequencing.csv.gz",
        compression="gzip")
    return inputs


def test_complete_reused_inputs_pass_with_the_anchoring_report(tmp_path, monkeypatch, capsys):
    _reused_inputs(tmp_path, monkeypatch, "2020-01-05T14:30:00.000000")
    check_inputs.main()
    out = capsys.readouterr().out
    assert "'with_anchor_date_report': 1" in out and "'without_somatic_results': 1" in out
    assert "All reused inputs are in place." in out


def test_a_missing_reused_input_stops_the_stage_and_is_named(tmp_path, monkeypatch, capsys):
    inputs = _reused_inputs(tmp_path, monkeypatch, "2020-01-05")
    (inputs / "clinical_and_genomic_features" / "met_burden_df__sequencing.csv.gz").unlink()
    with pytest.raises(SystemExit, match="1 input\\(s\\) cannot be read"):
        check_inputs.main()
    assert "MISSING  met_burden_df (sequencing)" in capsys.readouterr().out


def test_somatic_features_from_another_report_date_stop_the_stage(tmp_path, monkeypatch):
    _reused_inputs(tmp_path, monkeypatch, "2019-12-20T00:00:00.000000")
    with pytest.raises(SystemExit, match="not dated on their sequencing anchor"):
        check_inputs.main()


def test_only_the_30_day_lab_window_is_read_or_built():
    import run_pipeline
    from figures.prep import khorana_vte, published_scores

    assert not [path for _label, path in check_inputs.required_inputs() if "__lab" in path]
    assert {task[1] for task in published_scores._tasks(0)} == {30}
    assert {task[1] for task in khorana_vte._tasks(0)} == {30}
    stage = next(stage for stage in run_pipeline.STAGES if stage.name == "published_scores")
    assert not [command for command in stage.steps if "--lab-window-days" in command]


def test_data_availability_report_creates_the_v2_folder(tmp_path, monkeypatch):
    from pipelines.preprocessing import report_data_availability as report

    cohort = tmp_path / "v1" / "time-to-event_analysis"
    cohort.mkdir(parents=True)
    pl.DataFrame({"DFCI_MRN": [1, 2]}).write_parquet(cohort / "cohort_df.parquet")
    surv = tmp_path / "v2" / "time-to-event_analysis"
    monkeypatch.setattr(report, "COHORT_PATH", str(cohort))
    monkeypatch.setattr(report, "FEATURE_PATH", str(tmp_path / "v1" / "features"))
    monkeypatch.setattr(report, "SURV_PATH", str(surv))
    monkeypatch.setattr(report, "modality_mrn_sets", lambda mrns: {})
    monkeypatch.setattr(report, "MODALITY_ORDER", [])
    monkeypatch.setattr(report, "availability_matrix", lambda mrns, sets: pl.DataFrame({"DFCI_MRN": sorted(mrns)}))
    monkeypatch.setattr(report, "combination_counts", lambda matrix: pl.DataFrame({"n": [2]}))
    monkeypatch.setattr(report, "pairwise_overlap", lambda sets: pl.DataFrame({"n": [0]}))
    report.main()
    assert (surv / "data_availability_marginals.csv").exists()
