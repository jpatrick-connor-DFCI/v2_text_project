"""The staged driver: every step points at something that exists, and unsafe ranges are refused."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_pipeline as rp  # noqa: E402


def test_every_step_targets_an_existing_module_or_script():
    for stage in rp.STAGES:
        assert stage.steps, stage.name
        for cmd in stage.steps:
            if cmd[0] in (sys.executable, rp.GPU_PYTHON) and cmd[1] == "-m":
                target = REPO_ROOT / (cmd[2].replace(".", "/") + ".py")
                assert target.is_file(), f"{stage.name}: {cmd[2]}"
                assert 'if __name__ == "__main__"' in target.read_text(), f"{cmd[2]} has no entry point"
            else:
                assert (REPO_ROOT / cmd[1]).is_file(), f"{stage.name}: {cmd[1]}"
        if stage.names:
            assert len(stage.names) == len(stage.steps)


def test_stages_run_in_pipeline_order_whatever_order_they_are_named_in():
    picked = rp.select_stages(["figures", "cohort", "datasets"], None, None, False)
    assert [s.name for s in picked] == ["cohort", "datasets", "figures"]
    ranged = rp.select_stages([], "cohort", "manifests", False)
    assert [s.name for s in ranged] == ["datasets", "manifests"]   # rebuilds of reused inputs left out
    assert [s.name for s in rp.select_stages([], "cohort", "datasets", True)] == [
        "cohort", "code_lookups", "covariates", "published_scores", "embeddings", "datasets"]


def test_datasets_checks_the_reused_inputs_first():
    datasets = next(s for s in rp.STAGES if s.name == "datasets")
    assert datasets.steps[0][2] == "pipelines.preprocessing.check_inputs"


def test_models_come_after_their_inputs():
    order = rp.STAGE_NAMES
    for earlier, later in [("cohort", "covariates"), ("code_lookups", "datasets"), ("covariates", "datasets"),
                           ("datasets", "manifests"), ("manifests", "cox"), ("cox", "transformer_prepare"),
                           ("transformer_prepare", "transformer_train"),
                           ("transformer_train", "transformer_analysis"),
                           ("transformer_analysis", "figure_data"), ("trajectories", "figure_data"),
                           ("figure_data", "figures")]:
        assert order.index(earlier) < order.index(later), (earlier, later)


def test_dry_run_prints_commands_and_runs_nothing(capsys):
    assert rp.main(["--dry-run", "--from", "datasets", "--to", "manifests"]) == 0
    out = capsys.readouterr().out
    assert "generate_embedding_prediction_datasets --anchor sequencing" in out
    assert "build_slurm_manifests --skip-completed" in out
    assert rp.main(["--dry-run", "figure_data", "--only", "figure5"]) == 0
    out = capsys.readouterr().out
    assert "figures.prep.figure5" in out and "figures.prep.figure2" not in out


def test_a_range_cannot_run_past_a_slurm_submission():
    with pytest.raises(SystemExit):
        rp.main(["--from", "cox", "--to", "transformer_prepare"])
    with pytest.raises(SystemExit):
        rp.main(["--from", "manifests", "--to", "trajectories"])
    with pytest.raises(SystemExit):
        rp.main(["figure_data", "--only", "not_a_module", "--dry-run"])
    with pytest.raises(SystemExit):
        rp.main(["no_such_stage"])


def test_slurm_stages_only_launch_slurm_scripts():
    """Only training goes through Slurm, and those stages only submit jobs: every Python step,
    including the note-transformer preparation and analysis, runs in a local (notebook) stage."""
    assert {s.name for s in rp.STAGES if s.kind == "slurm"} == {"cox", "transformer_train"}
    for name in ("transformer_prepare", "transformer_analysis"):
        stage = next(s for s in rp.STAGES if s.name == name)
        assert stage.kind == "local" and all(step[0] == rp.GPU_PYTHON for step in stage.steps)
    for stage in rp.STAGES:
        if stage.kind == "slurm":
            assert all(step[0] == "bash" and step[1].startswith("slurm/launch_") for step in stage.steps), stage.name
    manifests = next(s for s in rp.STAGES if s.name == "manifests")
    assert any("pipelines.note_transformer.full_cohort_plan" in step and "manifest" in step for step in manifests.steps)
