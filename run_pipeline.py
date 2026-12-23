"""Staged driver for the whole project: raw data -> datasets -> models -> figures.

    python run_pipeline.py --list                  # stages, in order, with their commands
    python run_pipeline.py cohort covariates       # run the named stages, in pipeline order
    python run_pipeline.py --from datasets --to manifests
    python run_pipeline.py figure_data --only figure5 within_cancer
    python run_pipeline.py --dry-run all

Every step is an ordinary command (``python -m <module>``, ``Rscript`` or a Slurm launcher), run
from the repo root with ``PYTHONPATH`` set, so each can also be run by hand. A stage stops at its
first failing step. Only model training goes through Slurm (the pooled Cox arrays and the
note-transformer GPU array); those stages only *submit* jobs: wait for the queue to drain (and
re-run the launcher, which skips finished endpoints) before starting the next stage. The
note-transformer preparation and analysis run locally with the ``clinical_notes_gpu`` Python
(``V2_GPU_PYTHON``), which has torch; they need no GPU.

Outputs go to ``config.DATA_PATH`` and ``config.FIGURE_ROOT``. The cohort, diagnosis codes,
phecode lookups, covariates, published-score tables and note embeddings are read from the
``clinical_text_embedding_project`` data directory, which is never written to; the optional stages
rebuild them in a folder of your own (``V2_INPUT_DATA_PATH``).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
ANCHOR_LIST = ("treatment", "sequencing")


GPU_PYTHON = os.environ.get("V2_GPU_PYTHON",
                            "/data/gusev/USERS/jpconnor/conda/envs/clinical_notes_gpu/bin/python")


def py(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def gpu_py(module: str, *args: str) -> list[str]:
    """A module run with the GPU environment's Python (torch), on whatever node this is."""
    return [GPU_PYTHON, "-m", module, *args]


@dataclass
class Stage:
    name: str
    summary: str
    steps: list[list[str]]
    kind: str = "local"          # local | slurm | optional
    names: list[str] = field(default_factory=list)   # per-step labels, for --only


def _figure_data_stage() -> Stage:
    modules = ["figure0", "figure1", "figure2", "figure3", "within_cancer",
               "within_cancer_joint", "figure3_combined", "within_cancer_km", "published_scores",
               "khorana_vte", "figure4", "figure5"]
    return Stage("figure_data", "panel tables for every figure -> <data>/figure_data/",
                 [py(f"figures.prep.{m}") for m in modules], names=modules)


STAGES: list[Stage] = [
    # The first five stages rebuild inputs that are otherwise reused from the v1 data folder.
    Stage("cohort", "OPTIONAL: rebuild the cohort and time-stamped diagnosis codes from the raw PROFILE tables", [
        py("pipelines.preprocessing.build_cohort"),
        py("pipelines.preprocessing.extract_ICD_times"),
    ], kind="optional"),
    Stage("code_lookups", "OPTIONAL: rebuild the ICD-10 -> phecode mapping and phecode descriptions (R; needs the Phecode package)", [
        ["Rscript", "pipelines/preprocessing/generate_icd10_to_phecode_mapping.R"],
        ["Rscript", "pipelines/preprocessing/generate_phecode_descriptions.R"],
    ], kind="optional"),
    Stage("covariates", "OPTIONAL: rebuild stage, treatment, somatic, PRS and metastatic burden for both time zeros",
          [py("pipelines.preprocessing.generate_all_non_text_covariates", "--anchor", *ANCHOR_LIST)], kind="optional"),
    Stage("published_scores", "OPTIONAL: rebuild the published prognostic scores and note-documented performance status", [
        py("pipelines.preprocessing.audit_published_score_inputs", "--anchor", "treatment"),
        py("pipelines.preprocessing.extract_note_scores", "--anchor", *ANCHOR_LIST),
        *[py("pipelines.preprocessing.build_published_scores", "--anchor", a) for a in ANCHOR_LIST],
    ], kind="optional"),
    Stage("embeddings", "OPTIONAL: rebuild the note embeddings instead of reusing the legacy store", [
        py("pipelines.preprocessing.text_preprocessing_and_tokenization"),
        py("pipelines.preprocessing.generate_clinical_embeddings"),      # GPU
        py("pipelines.preprocessing.knit_embeddings"),
    ], kind="optional"),
    Stage("datasets", "check the reused inputs, then build the endpoint datasets (at-risk rule applied here)", [
        py("pipelines.preprocessing.check_inputs"),
        py("pipelines.preprocessing.report_data_availability"),
        *[py("pipelines.preprocessing.generate_embedding_prediction_datasets", "--anchor", a) for a in ANCHOR_LIST],
    ]),
    Stage("manifests", "Slurm task lists for the Cox arrays and the note-transformer endpoint list", [
        py("pipelines.training.build_slurm_manifests", "--skip-completed"),
        py("pipelines.note_transformer.full_cohort_plan", "manifest"),
    ]),
    Stage("cox", "SUBMIT the pooled Cox arrays: text/base (treatment) and the six modalities (sequencing)", [
        ["bash", "slurm/launch_full_cohort.sh"],
        ["bash", "slurm/launch_feature_comp.sh"],
    ], kind="slurm"),
    Stage("cox_sequencing_extras",
          "text/base models from sequencing date for the within-cancer overall-survival supplement, published-score and VTE analyses", [
              py("pipelines.training.run_full_cohort_event", "--scheme", "death_met", "--event", "death",
                 "--anchor", "sequencing"),
              py("pipelines.training.run_full_cohort_event", "--scheme", "vte", "--events", "vte", "vte_phecode",
                 "--anchor", "sequencing"),
          ]),
    Stage("trajectories", "landmark mortality-risk trajectories, months 0-60 (Figure 4)",
          [py("pipelines.trajectories.generate_mortality_trajectories")]),
    Stage("transformer_prepare", "note-transformer inputs: the shared note store, then one bundle per endpoint",
          [gpu_py("pipelines.note_transformer.prepare_all", "--anchor", "treatment")]),
    Stage("transformer_train", "SUBMIT the note-transformer GPU array (search + held-out test per endpoint)",
          [["bash", "slurm/launch_note_transformer_array.sh"]], kind="slurm"),
    Stage("transformer_analysis", "transformer-vs-pooled tables and attention/occlusion tables (Figure 5)", [
        gpu_py("pipelines.note_transformer.compare_pooled", "--anchor", "treatment", "--tag", "full_cohort",
               "--n-boot", "500"),
        gpu_py("pipelines.note_transformer.analyze_attention", "--anchor", "treatment", "--tag", "full_cohort",
               "--device", "auto", "--n-patients", "300"),
    ]),
    _figure_data_stage(),
    Stage("figures", "Figure 1 schematic, then every R figure (PNG + PDF) -> <figures>/manuscript_figures/", [
        [sys.executable, "figures/render_workflow.py"],
        ["bash", "R/render_all_figures.sh"],
    ]),
]
STAGE_NAMES = [s.name for s in STAGES]


def select_stages(requested: list[str], start: str | None, stop: str | None, include_optional: bool) -> list[Stage]:
    """Stages to run, always in pipeline order whatever order they were named in."""
    if "all" in requested or (not requested and (start or stop)):
        lo = STAGE_NAMES.index(start) if start else 0
        hi = STAGE_NAMES.index(stop) if stop else len(STAGES) - 1
        if lo > hi:
            raise SystemExit(f"--from {start} comes after --to {stop}")
        return [s for s in STAGES[lo:hi + 1] if s.kind != "optional" or include_optional]
    return [s for s in STAGES if s.name in requested]


def steps_of(stage: Stage, only: list[str] | None) -> list[list[str]]:
    if not only:
        return stage.steps
    if not stage.names:
        raise SystemExit(f"--only applies to stages with named steps, not {stage.name}")
    unknown = sorted(set(only) - set(stage.names))
    if unknown:
        raise SystemExit(f"unknown {stage.name} step(s): {', '.join(unknown)}; choose from {', '.join(stage.names)}")
    return [step for name, step in zip(stage.names, stage.steps) if name in only]


def show(cmd: list[str]) -> str:
    return " ".join("python" if part == sys.executable else part for part in cmd)


def list_stages() -> None:
    for i, stage in enumerate(STAGES, start=1):
        tag = {"slurm": " [slurm]", "optional": " [optional]"}.get(stage.kind, "")
        print(f"{i:>2}. {stage.name}{tag}: {stage.summary}")
        for cmd in stage.steps:
            print(f"      {show(cmd)}")


def run_stage(stage: Stage, steps: list[list[str]], dry_run: bool, keep_going: bool) -> bool:
    print(f"\n{'=' * 78}\n=== {stage.name}: {stage.summary}\n{'=' * 78}", flush=True)
    env = {**os.environ, "PYTHONPATH": REPO_ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "PYTHONUNBUFFERED": "1"}
    ok = True
    if stage.name == "figure_data" and not keep_going:
        pooled = py("figures.prep.figure3")
        strata = py("figures.prep.within_cancer_joint")
        if pooled in steps and strata in steps:
            steps = [cmd + ["--include-within"] if cmd == pooled else cmd for cmd in steps if cmd != strata]
    for cmd in steps:
        print(f"\n$ {show(cmd)}", flush=True)
        if dry_run:
            continue
        start = time.perf_counter()
        code = subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode
        print(f"[exit {code}] {(time.perf_counter() - start) / 60:.1f} min", flush=True)
        if code != 0:
            ok = False
            if not keep_going:
                return False
    if stage.kind == "slurm" and not dry_run and ok:
        print("\nSubmitted. Wait for the jobs to finish (squeue) before running the next stage; "
              "re-running this stage resubmits only unfinished work.")
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stages", nargs="*", metavar="STAGE", help=f"{', '.join(STAGE_NAMES)} or all")
    p.add_argument("--list", action="store_true", help="print every stage with its commands and exit")
    p.add_argument("--from", dest="start", choices=STAGE_NAMES, help="first stage of a range")
    p.add_argument("--to", dest="stop", choices=STAGE_NAMES, help="last stage of a range")
    p.add_argument("--only", nargs="+", metavar="STEP", help="within figure_data: only these prep modules")
    p.add_argument("--include-optional", action="store_true", help="include optional stages in a range / all")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    p.add_argument("--keep-going", action="store_true", help="run a stage's remaining steps after a failure")
    args = p.parse_args(argv)
    if args.list:
        list_stages()
        return 0
    unknown = sorted(set(args.stages) - set(STAGE_NAMES) - {"all"})
    if unknown:
        p.error(f"unknown stage(s): {', '.join(unknown)}")
    stages = select_stages(args.stages, args.start, args.stop, args.include_optional)
    if not stages:
        p.error("name at least one stage, a --from/--to range, or all (see --list)")
    if args.only and len(stages) != 1:
        p.error("--only needs exactly one stage")
    slurm = [s.name for s in stages if s.kind == "slurm"]
    if len(stages) > 1 and slurm and not args.dry_run:
        first_slurm = min(i for i, s in enumerate(stages) if s.kind == "slurm")
        if first_slurm < len(stages) - 1:
            p.error(f"{', '.join(slurm)} only submit Slurm jobs, so later stages would start before their inputs "
                    "exist. Run up to the Slurm stage, wait for the queue, then continue with --from.")
    for stage in stages:
        if not run_stage(stage, steps_of(stage, args.only), args.dry_run, args.keep_going):
            print(f"\n[stopped] {stage.name} failed", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
