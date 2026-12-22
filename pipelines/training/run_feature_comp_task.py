"""Fit one data modality (or all of them) for one endpoint: the multimodal comparison.

Every modality model is fit on the same patients (those with every modality available) and
predicts from the **sequencing date** by default: the somatic profile exists from that date,
and every other modality, text included, is rebuilt from data on or before it. One run
writes the hold-out metrics, the CV table and nested out-of-fold risk scores per modality:

    python -m pipelines.training.run_feature_comp_task --scheme death_met --event death --modality all
"""

import argparse
import copy
import os

import polars as pl

from anchors import ANCHORS, MULTIMODAL_ANCHOR, age_col
from schemes import SCHEMES, feature_held_out_dir, get_output_dir
from shared.icd10 import MET_SITE_GROUPS

from pipelines.training.cox_runner import (
    add_grid_arguments,
    fit_penalized,
    output_paths,
    outputs_exist,
    write_skip_report,
)
from pipelines.training.slurm_array_utils import (
    _get_n_jobs,
    event_mask,
    get_events_from_df,
    load_feature_modalities_df,
    validate_cox_inputs,
)

ALL_MODALITIES = ["stage", "treatment", "somatic", "prs", "text", "metburden"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scheme", required=True, choices=sorted(SCHEMES.keys()))
    event_group = parser.add_mutually_exclusive_group(required=True)
    event_group.add_argument("--event")
    event_group.add_argument("--events", nargs="+", metavar="EVENT",
                             help="several endpoints in one process, sharing one load of the feature frame")
    parser.add_argument("--modality", required=True, choices=ALL_MODALITIES + ["all"])
    parser.add_argument("--anchor", default=MULTIMODAL_ANCHOR, choices=sorted(ANCHORS.keys()))
    add_grid_arguments(parser)
    return parser.parse_args()


def _run_one_modality(
    args: argparse.Namespace,
    modality: str,
    full_prediction_df: pl.DataFrame,
    type_cols_base: list[str],
    modality_cfg: dict,
    mask: pl.Series,
) -> None:
    """Nested CV for one modality of one endpoint (hold-out metrics + out-of-fold scores)."""
    if modality not in modality_cfg:
        raise ValueError(f"Unsupported modality '{modality}'.")

    out_dir = os.path.join(get_output_dir(args.scheme, "feature_comps", args.anchor), args.event)
    risk_dir = feature_held_out_dir(args.scheme, args.event, args.anchor)
    paths = output_paths(out_dir, risk_dir, modality)
    if (not args.overwrite) and outputs_exist(paths, args, args.event):
        print(f"[skip] Existing outputs found for {args.scheme}:{args.event}:{modality}")
        return

    cfg = copy.deepcopy(modality_cfg[modality])
    base_vars = ["GENDER", age_col(args.anchor)]
    required = list(dict.fromkeys(["DFCI_MRN", args.event, f"tt_{args.event}", *base_vars,
                                  *type_cols_base, *cfg["continuous_vars"], *cfg["penalized_cols"]]))
    available = set(full_prediction_df.columns)
    indicators = [c + "_missing" for c in required if c + "_missing" in available]
    event_pred_df = full_prediction_df.select(list(dict.fromkeys(required + indicators))).filter(mask)
    if event_pred_df.is_empty():
        reason = f"No rows with tt_{args.event} > 0"
        print(f"[skip-data] {args.scheme}:{args.event}:{modality} — {reason}")
        write_skip_report(args.scheme, args.event, f"feature_comps_{modality}", reason)
        raise RuntimeError(reason)

    type_cols = type_cols_base
    if modality == "metburden" and args.event.endswith("M") and args.event[:-1] in MET_SITE_GROUPS:
        # LEAKAGE GUARD: MET_SITE_{site} and the `{site}M` outcome describe the
        # same anatomy from different sources (pre-index ICD vs. post-index
        # clinical extraction) — see build_met_burden_df's LEAKAGE WARNING.
        # Drop only the concordant site's indicator; N_MET_SITES (which
        # aggregates all eight sites) is kept since the concordant site
        # contributes at most 1 to it.
        concordant_col = f"MET_SITE_{args.event[:-1]}"
        cfg["penalized_cols"] = [c for c in cfg["penalized_cols"] if c != concordant_col]
        # The aggregate count also contained the concordant anatomy.  Replace
        # it with a count of other metastatic sites so no version of the
        # outcome site's baseline proxy remains in the design matrix.
        event_pred_df = event_pred_df.with_columns(
            (pl.col("N_MET_SITES") - pl.col(concordant_col))
            .clip(lower_bound=0)
            .alias("N_OTHER_MET_SITES")
        )
        cfg["continuous_vars"] = [
            "N_OTHER_MET_SITES" if c == "N_MET_SITES" else c
            for c in cfg["continuous_vars"]
        ]
    all_feature_cols = base_vars + type_cols + cfg["continuous_vars"] + cfg["penalized_cols"]
    # deduplicate while preserving order
    seen = set()
    all_feature_cols = [c for c in all_feature_cols if not (c in seen or seen.add(c))]
    label = f"{args.scheme}:{args.event}:{modality}"
    try:
        event_pred_df, dropped_cols = validate_cox_inputs(
            event_pred_df, args.event, f"tt_{args.event}", all_feature_cols, label=label,
            filter_invalid=True, allow_imputation=True,
        )
    except ValueError as e:
        reason = str(e)
        print(f"[skip-data] {label} — {reason}")
        write_skip_report(args.scheme, args.event, f"feature_comps_{modality}", reason)
        raise RuntimeError(reason) from e
    type_cols = [c for c in type_cols if c not in dropped_cols]
    cfg["continuous_vars"] = [c for c in cfg["continuous_vars"] if c not in dropped_cols]
    cfg["penalized_cols"] = [c for c in cfg["penalized_cols"] if c not in dropped_cols]
    base_vars = [c for c in base_vars if c not in dropped_cols]
    fit_penalized(event_pred_df, model=modality, label=label, paths=paths,
                  base_cols=base_vars + type_cols, continuous_vars=cfg["continuous_vars"],
                  penalized_cols=cfg["penalized_cols"], event=args.event, args=args,
                  pca_config=cfg["pca_config"], n_jobs=_get_n_jobs(args.n_jobs))
    print(f"[done] {label} -> {out_dir}")


def _run_all_modalities_for_event(
    args: argparse.Namespace,
    full_prediction_df: pl.DataFrame,
    type_cols: list[str],
    modality_cfg: dict,
) -> list[str]:
    """Run the requested modality (or every modality) for ``args.event``.

    Returns the list of modality names that failed; the caller decides whether a failure
    is fatal. Extracted from main() unchanged so that the per-event batching loop and the
    original single-event path share exactly one code path.
    """
    mask = full_prediction_df.select(event_mask(full_prediction_df, args.event)).to_series()
    if args.modality == "all":
        failures = []
        for modality in ALL_MODALITIES:
            try:
                _run_one_modality(args, modality, full_prediction_df, type_cols, modality_cfg, mask)
            except Exception as e:
                print(f"[error] {args.scheme}:{args.event}:{modality} failed: {e}")
                failures.append(modality)
        return failures
    _run_one_modality(args, args.modality, full_prediction_df, type_cols, modality_cfg, mask)
    return []


def main() -> None:
    args = _parse_args()
    # --events is the batched form; --event is the original single-endpoint form. Both
    # normalize to a list here so there is one downstream code path. argparse guarantees
    # exactly one of the two is set.
    requested_events = args.events if args.events else [args.event]

    # Loaded ONCE for every event in the batch: load_feature_modalities_df reads the
    # embedding frame, cancer-type file and modality feature files and computes the
    # common-MRN intersection, none of which depend on the event.
    full_prediction_df, type_cols, _, modality_cfg, _ = load_feature_modalities_df(
        args.scheme, modality=args.modality, anchor=args.anchor
    )
    events = get_events_from_df(full_prediction_df)

    missing = [e for e in requested_events if e not in events]
    if missing:
        # Single-event form keeps its original message and fails fast. Batched form skips
        # the unknown endpoints and still runs the rest, then reports them at the end.
        if not args.events:
            raise ValueError(
                f"Event '{args.event}' not found for scheme '{args.scheme}'. "
                f"Found {len(events)} events."
            )
        for event in missing:
            print(f"[skip-data] {args.scheme}:{event} — not found for this scheme")

    runnable = [e for e in requested_events if e in events]
    if not runnable:
        raise ValueError(
            f"None of the requested events exist for scheme '{args.scheme}'. "
            f"Found {len(events)} events."
        )

    if not args.events:
        # Original single-event behaviour, byte-for-byte: failures propagate as before.
        failures = _run_all_modalities_for_event(args, full_prediction_df, type_cols, modality_cfg)
        if failures:
            raise RuntimeError(f"Failed modalities: {', '.join(failures)}")
        return

    # Batched form: isolate each event so one bad endpoint does not lose the whole
    # process's remaining work (the array script's rows-per-task is sized on the
    # assumption that a task keeps going).
    failed_events: list[str] = []
    for i, event in enumerate(runnable, start=1):
        # Per-event shallow copy: _run_one_modality reads args.event throughout, and
        # mutating the shared namespace in place would leak state between iterations.
        event_args = copy.copy(args)
        event_args.event = event
        print(f"[event {i}/{len(runnable)}] {args.scheme}:{event}")
        try:
            failures = _run_all_modalities_for_event(
                event_args, full_prediction_df, type_cols, modality_cfg
            )
            if failures:
                failed_events.append(event)
        except Exception as e:
            print(f"[error] {args.scheme}:{event} failed: {e}")
            failed_events.append(event)

    if failed_events or missing:
        parts = []
        if failed_events:
            parts.append(f"failed events: {', '.join(failed_events)}")
        if missing:
            parts.append(f"unknown events: {', '.join(missing)}")
        raise RuntimeError("; ".join(parts))


if __name__ == "__main__":
    main()
