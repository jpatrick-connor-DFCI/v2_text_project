"""Exercise CPU array sizing and worker row selection without a scheduler."""
import os
from pathlib import Path
import subprocess

import pytest


SLURM = Path(__file__).resolve().parents[1] / "slurm"


@pytest.mark.parametrize("launcher,worker,mode,default", [
    ("full_cohort", "cox", "full_cohort", 20),
    ("feature_comp", "cox", "feature_comp", 10),
    ("note_transformer_prepare", "note_transformer_prepare", "events", 50),
])
@pytest.mark.parametrize("override", [None, 7])
def test_cpu_batches_cover_every_event_once(tmp_path, launcher, worker, mode, default, override):
    size = override or default
    rows = [f"{'death_met' if i < size - 1 else 'icd3_post'}\tE{i}" for i in range(2 * size + 1)]
    manifest = tmp_path / "tasks.tsv"
    manifest.write_text("\n\n".join(rows))
    sbatch = tmp_path / "sbatch"
    sbatch.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$PROJECT_ROOT/submission"\necho 1234\n')
    sbatch.chmod(0o755)
    runner = tmp_path / "runner"
    runner.write_text("""#!/bin/bash
[[ "$1" == "-c" ]] && exit 0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --scheme) scheme=$2; shift 2 ;;
    --events) shift; break ;;
    *) shift ;;
  esac
done
for arg in "$@"; do
  [[ "$arg" == --* ]] && break
  for event in ${arg//,/ }; do printf '%s\\t%s\\n' "$scheme" "$event"; done
done >> "$PROJECT_ROOT/observed"
""")
    runner.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
               PROJECT_ROOT=str(tmp_path), MANIFEST=str(manifest), PYTHON_BIN=str(runner),
               SKIP_STORE="1", MAX_CONCURRENT="", MODE=mode)
    env.pop("ROWS_PER_TASK", None)
    if override:
        env["ROWS_PER_TASK"] = str(override)
    subprocess.run(["bash", SLURM / f"launch_{launcher}.sh"], env=env, check=True)
    args = (tmp_path / "submission").read_text().splitlines()
    assert "--array=0-2" in args
    export = next(a for a in args if a.startswith("--export="))
    assert f"ROWS_PER_TASK={size}" in export.split(",")
    env["MANIFEST"] = export.split("MANIFEST=")[1].split(",")[0]
    manifest.write_text("")
    for task in range(3):
        env["SLURM_ARRAY_TASK_ID"] = str(task)
        subprocess.run(["bash", SLURM / f"array_{worker}.sh"], env=env, check=True)
        assert (tmp_path / "observed").read_text().splitlines() == rows[:(task + 1) * size]
