"""run_pipeline.ipynb runs the non-Slurm stages of run_pipeline.py and nothing else."""

import ast
import json
import re
from pathlib import Path

import run_pipeline

NOTEBOOK = Path(run_pipeline.REPO_ROOT) / "run_pipeline.ipynb"


def _sources(cell_type: str) -> list[str]:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == cell_type]


def test_notebook_runs_every_non_slurm_stage_once_in_pipeline_order():
    calls = re.findall(r'^\s*run\("(\w+)"', "\n".join(_sources("code")), flags=re.M)
    assert calls == [s.name for s in run_pipeline.STAGES if s.kind != "slurm"]


def test_notebook_sends_every_slurm_stage_to_the_terminal():
    text = "\n".join(_sources("markdown"))
    for stage in run_pipeline.STAGES:
        if stage.kind == "slurm":
            assert f"python run_pipeline.py {stage.name}" in text


def test_notebook_cells_are_valid_python():
    for source in _sources("code"):
        ast.parse(source)
