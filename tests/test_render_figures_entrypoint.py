"""Exercise the shell renderer without requiring an R installation or figure data."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("selected", [[], ["plot_figure_1.R", "plot_figure_2.R"]])
def test_render_once_with_cindex_despite_inherited_auc(tmp_path, selected):
    repo = Path(__file__).resolve().parents[1]
    log = tmp_path / "calls.jsonl"
    rscript = tmp_path / "Rscript"
    rscript.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['V2_TEST_RENDER_LOG'], 'a') as output:\n"
        "    output.write(json.dumps([sys.argv[1], os.environ['MANUSCRIPT_METRIC'], "
        "os.environ['MANUSCRIPT_METRICS']]) + '\\n')\n"
    )
    rscript.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        MANUSCRIPT_METRIC="auc",
        MANUSCRIPT_METRICS="auc cindex",
        V2_TEST_RENDER_LOG=str(log),
    )

    result = subprocess.run(
        ["bash", str(repo / "R/render_all_figures.sh"), *selected],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    expected = selected or sorted(p.name for p in (repo / "R").glob("plot_figure_*.R"))
    assert "plot_figure_5.R" in expected or selected
    assert calls == [[f"R/{script}", "cindex", "cindex"] for script in expected]
    assert str(repo / "R/render_all_figures.sh") in result.stdout


def test_parallel_renders_clean_once_and_propagate_failures(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    stub = tmp_path / "Rscript"
    stub.write_text(
        '#!/bin/bash\n'
        'echo "${V2_RENDER_CLEANED:-0}" > "$LOG_DIR/$(basename "$1")"\n'
        '[[ "$1" != R/plot_figure_2.R ]]\n'
    )
    stub.chmod(0o755)
    names = [f"plot_figure_{i}.R" for i in range(1, 5)]
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
               FIGURE_RENDER_JOBS="2", LOG_DIR=str(tmp_path))
    result = subprocess.run(["bash", str(repo / "R/render_all_figures.sh"), *names],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "plot_figure_2.R [cindex]" in result.stdout
    assert [(tmp_path / name).read_text().strip() for name in names] == ["0", "1", "1", "1"]
