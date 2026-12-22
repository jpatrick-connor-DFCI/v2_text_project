"""Write the Slurm task manifests (one ``scheme<TAB>event`` row per endpoint).

    python -m pipelines.training.build_slurm_manifests [--skip-completed]

Two manifests, each for the time zero its models use:

* ``full_cohort_tasks.tsv``   text and base models, treatment anchor  (launch_full_cohort.sh)
* ``feature_comp_tasks.tsv``  the six modality models, sequencing anchor (launch_feature_comp.sh)

``full_cohort_endpoints.tsv`` lists every eligible full-cohort endpoint whether or not it has been
fitted; the note-transformer sweep is planned from it (``full_cohort_plan manifest``), so
``--skip-completed`` never removes an endpoint from that sweep.

Endpoints need enough events and non-events among their at-risk patients for stratified CV.
"""

import argparse
import os
from pathlib import Path

from anchors import DEFAULT_ANCHOR, MULTIMODAL_ANCHOR
from schemes import SCHEMES, feature_held_out_dir, get_output_dir, load_embedding_prediction_df
from pipelines.training.cox_runner import output_paths, outputs_exist, add_grid_arguments
from pipelines.training.run_feature_comp_task import ALL_MODALITIES
from pipelines.training.slurm_array_utils import (
    MIN_EVENTS_FOR_CV,
    MIN_NON_EVENTS_FOR_CV,
    _get_common_feature_mrns, load_cancer_type_df,
    filter_event_rows, event_mask,
    get_events_from_df,
)
import polars as pl

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "slurm" / "slurm_manifests"
# The endpoint atlas plus the VTE endpoints of the Khorana comparison (text models only).
FEATURE_COMP_SCHEMES = ["death_met", "icd3_post", "icd4_post", "phecode_post"]


def _event_has_enough_cases(pred_df: pl.DataFrame, event: str, min_events: int) -> bool:
    event_df = filter_event_rows(pred_df, event)
    if event_df.is_empty():
        return False
    n_events = int(event_df[event].sum())
    return n_events >= min_events and event_df.height - n_events >= MIN_NON_EVENTS_FOR_CV


def _completion_args(scheme, anchor, **grid):
    parser = argparse.ArgumentParser(add_help=False)
    add_grid_arguments(parser)
    parser.set_defaults(scheme=scheme, anchor=anchor, **grid)
    return parser.parse_args([])


def full_cohort_complete(scheme: str, event: str, anchor: str = DEFAULT_ANCHOR, **grid) -> bool:
    grid_dir = os.path.join(get_output_dir(scheme, "full_cohort", anchor), event)
    risk_dir = os.path.join(get_output_dir(scheme, "full_cohort_risk_scores", anchor), event)
    args = _completion_args(scheme, anchor, **grid)
    return all(outputs_exist(output_paths(grid_dir, risk_dir, model), args, event) for model in ("text", "base"))


def feature_comp_complete(scheme: str, event: str, anchor: str = MULTIMODAL_ANCHOR, **grid) -> bool:
    grid_dir = os.path.join(get_output_dir(scheme, "feature_comps", anchor), event)
    risk_dir = feature_held_out_dir(scheme, event, anchor)
    args = _completion_args(scheme, anchor, modality="all", **grid)
    return all(outputs_exist(output_paths(grid_dir, risk_dir, modality), args, event) for modality in ALL_MODALITIES)


def _rows(schemes, anchor, min_events, skip_completed, is_complete, restrict_to=None, **grid):
    rows, eligible, n_done, n_small = [], [], 0, 0
    types = None
    for scheme in schemes:
        pred_df = load_embedding_prediction_df(scheme, anchor, outcomes_only=True)
        # Match the inner join in the runner, including the primary brain exclusion.
        if types is None:
            labels, type_cols = load_cancer_type_df(anchor)
            types = labels.select(["DFCI_MRN"] + [c for c in type_cols if c == "CANCER_TYPE_BRAIN"])
        pred_df = pred_df.join(types, on="DFCI_MRN", maintain_order="left")
        if restrict_to is not None:
            pred_df = pred_df.filter(pl.col("DFCI_MRN").is_in(list(restrict_to)))
        events = get_events_from_df(pred_df)
        small = set()
        if min_events > 0:
            for i in range(0, len(events), 128):
                chunk = events[i:i + 128]
                checks = []
                for event in chunk:
                    valid = event_mask(pred_df, event)
                    cases = pl.col(event).filter(valid).sum()
                    checks.append(((cases < min_events) |
                                   (valid.sum().cast(pl.Int64) - cases < MIN_NON_EVENTS_FOR_CV)).alias(event))
                flags = pred_df.select(checks).row(0, named=True)
                small.update(e for e in chunk if flags[e])
        for event in events:
            if event in small:
                n_small += 1
                continue
            eligible.append(f"{scheme}\t{event}")
            if skip_completed and is_complete(scheme, event, anchor, **grid):
                n_done += 1
            else:
                rows.append(f"{scheme}\t{event}")
    return rows, eligible, n_done, n_small


def _write(path: str, rows: list[str], note: str = "") -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(f"{row}\n" for row in rows)
    print(f"[wrote] {path}: {len(rows)} rows{note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--schemes", nargs="+", default=sorted(SCHEMES), choices=sorted(SCHEMES))
    parser.add_argument("--skip-completed", action="store_true",
                        help="leave out endpoints whose result files all exist")
    parser.add_argument("--min-events", type=int, default=MIN_EVENTS_FOR_CV,
                        help=f"minimum events among at-risk patients (default {MIN_EVENTS_FOR_CV}; 0 disables)")
    parser.add_argument("--only", choices=["full_cohort", "feature_comp"], default=None)
    add_grid_arguments(parser)
    parser.set_defaults(selection_metric=os.getenv("SELECTION_METRIC", "mean_auc(t)"),
                        max_iter=int(os.getenv("COXNET_MAX_ITER", "1000")))
    args = parser.parse_args()
    grid = {k: getattr(args, k) for k in ("selection_metric", "max_iter", "alphas", "l1_ratios", "n_splits")}
    if args.overwrite or os.getenv("OVERWRITE") == "1":
        args.skip_completed = False
    os.makedirs(args.output_dir, exist_ok=True)

    if args.only != "feature_comp":
        rows, eligible, n_done, n_small = _rows(
            args.schemes, DEFAULT_ANCHOR, args.min_events, args.skip_completed, full_cohort_complete, **grid)
        _write(os.path.join(args.output_dir, "full_cohort_tasks.tsv"), rows,
               f" ({n_done} already complete, {n_small} with too few cases)")
        _write(os.path.join(args.output_dir, "full_cohort_endpoints.tsv"), eligible)
    if args.only != "full_cohort":
        schemes = [s for s in args.schemes if s in FEATURE_COMP_SCHEMES]
        # Case counts are taken in the cohort the modality models are actually fit on.
        rows, _eligible, n_done, n_small = _rows(
            schemes, MULTIMODAL_ANCHOR, args.min_events, args.skip_completed, feature_comp_complete,
            restrict_to=_get_common_feature_mrns(MULTIMODAL_ANCHOR), **grid)
        _write(os.path.join(args.output_dir, "feature_comp_tasks.tsv"), rows,
               f" ({n_done} already complete, {n_small} with too few cases)")


if __name__ == "__main__":
    main()
