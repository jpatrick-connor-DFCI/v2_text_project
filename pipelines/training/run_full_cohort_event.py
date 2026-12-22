"""Fit the text and base Cox models for one endpoint on the full cohort.

One run produces, for each model, the hold-out test metrics, the cross-validation table and a
nested out-of-fold risk score for every patient (see ``cox_runner`` for the file layout):

    python -m pipelines.training.run_full_cohort_event --scheme death_met --event death
"""

import argparse
import os

import polars as pl

from anchors import ANCHORS, DEFAULT_ANCHOR, age_col
from schemes import SCHEMES, get_output_dir

from pipelines.training.cox_runner import (
    add_grid_arguments,
    fit_base,
    fit_penalized,
    output_paths,
    outputs_exist,
    write_skip_report,
)
from pipelines.training.slurm_array_utils import (
    _get_n_jobs,
    build_full_prediction_df,
    filter_event_rows,
    validate_cox_inputs,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scheme", required=True, choices=sorted(SCHEMES.keys()))
    events = parser.add_mutually_exclusive_group(required=True)
    events.add_argument("--event")
    events.add_argument("--events", nargs="+", metavar="EVENT",
                        help="several endpoints in one process, sharing one load of the feature frame")
    parser.add_argument("--anchor", default=DEFAULT_ANCHOR, choices=sorted(ANCHORS.keys()))
    add_grid_arguments(parser)
    return parser.parse_args()


def prepare_event_frame(full_prediction_df: pl.DataFrame, event: str, anchor: str,
                        type_cols: list[str], embed_cols: list[str], label: str):
    """Rows and columns the Cox models for ``event`` are fit on.

    Shared with the note transformer's input builder, which must reproduce exactly this frame
    (and therefore the same hold-out split).
    """
    base_vars = ["GENDER", age_col(anchor)]
    feature_cols = base_vars + type_cols + embed_cols
    event_df = filter_event_rows(full_prediction_df.select(
        ["DFCI_MRN", event, f"tt_{event}", *feature_cols]), event)
    if event_df.is_empty():
        raise ValueError(f"No at-risk rows with tt_{event} > 0")
    event_df, dropped = validate_cox_inputs(event_df, event, f"tt_{event}", feature_cols,
                                             label=label, filter_invalid=True)
    base_vars = [c for c in base_vars if c not in dropped]
    type_cols = [c for c in type_cols if c not in dropped]
    embed_cols = [c for c in embed_cols if c not in dropped]
    return event_df, base_vars, type_cols, embed_cols


def run_event(args, event: str, full_prediction_df, type_cols, embed_cols) -> None:
    label = f"{args.scheme}:{event}"
    grid_dir = os.path.join(get_output_dir(args.scheme, "full_cohort", args.anchor), event)
    risk_dir = os.path.join(get_output_dir(args.scheme, "full_cohort_risk_scores", args.anchor), event)
    text_paths = output_paths(grid_dir, risk_dir, "text")
    base_paths = output_paths(grid_dir, risk_dir, "base")
    run_text = args.overwrite or not outputs_exist(text_paths, args, event)
    run_base = args.overwrite or not outputs_exist(base_paths, args, event)
    if not run_text and not run_base:
        print(f"[skip] Existing outputs found for {label}")
        return

    try:
        event_df, base_vars, type_cols, embed_cols = prepare_event_frame(
            full_prediction_df, event, args.anchor, type_cols, embed_cols, label)
    except ValueError as exc:
        print(f"[skip-data] {label} — {exc}")
        write_skip_report(args.scheme, event, "full_cohort", str(exc))
        raise RuntimeError(str(exc)) from exc

    anchor_age = age_col(args.anchor)
    n_jobs = _get_n_jobs(args.n_jobs)
    age_features = [anchor_age] if anchor_age in base_vars else []
    if run_text:
        fit_penalized(event_df, model="text", label=label, paths=text_paths,
                      base_cols=base_vars + type_cols, continuous_vars=age_features + embed_cols,
                      penalized_cols=embed_cols, event=event, args=args, n_jobs=n_jobs)
    else:
        print(f"[skip] {label} text model already exists")
    if run_base:
        fit_base(event_df, label=label, paths=base_paths, base_cols=base_vars + type_cols,
                 continuous_vars=age_features, event=event, args=args, n_jobs=n_jobs)
    else:
        print(f"[skip] {label} base model already exists")
    print(f"[done] {label} -> {grid_dir}")


def main() -> None:
    args = _parse_args()
    requested = args.events if args.events else [args.event]
    full_prediction_df, type_cols, embed_cols, events = build_full_prediction_df(args.scheme, args.anchor)
    unknown = [e for e in requested if e not in events]
    if unknown and not args.events:
        raise ValueError(f"Event '{args.event}' not found for scheme '{args.scheme}'. Found {len(events)} events.")
    failed = list(unknown)
    for event in unknown:
        print(f"[skip-data] {args.scheme}:{event} — not found for this scheme")
    for i, event in enumerate([e for e in requested if e in events], start=1):
        if args.events:
            print(f"[event {i}/{len(requested) - len(unknown)}] {args.scheme}:{event}", flush=True)
        try:
            run_event(args, event, full_prediction_df, type_cols, embed_cols)
        except Exception as exc:  # noqa: BLE001 - one endpoint must not stop the batch
            if not args.events:
                raise
            print(f"[error] {args.scheme}:{event} failed: {exc}")
            failed.append(event)
    if failed:
        raise RuntimeError(f"failed or unknown events: {', '.join(failed)}")


if __name__ == "__main__":
    main()
