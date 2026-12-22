"""Shared pieces of the per-endpoint Cox runners: output layout, skip reports, fit-and-write.

On-disk contract (read by figures/prep and the note transformer):

    <scheme results>/<grid_run>/<event>/<model>_test.csv              hold-out metrics (one row)
    <scheme results>/<grid_run>/<event>/<model>_val.csv               inner-CV table of the hold-out fold
    <scheme results>/<grid_run>/<event>/<model>_ipcw_reference.csv.gz hold-out training set and its CV folds
    <scheme results>/<risk_run>/<event>/<model>_risk_scores.csv       out-of-fold score per patient
    <scheme results>/<risk_run>/<event>/<model>_outer_folds.csv       per-outer-fold selection and metrics

``outer_fold == 0`` in the risk-score file is the hold-out partition of ``<model>_test.csv``.
"""

from __future__ import annotations

import json
import os
import time

import polars as pl

from config import SURV_PATH
from .completion import model_run, outputs_exist as outputs_exist
from survival.cox_models.engine import NestedResult, run_nested_base_CoxPH, run_nested_CoxPH

from pipelines.training.slurm_array_utils import adaptive_low_alphas_for, write_ipcw_reference_csv

SKIP_REPORT_DIR = os.path.join(SURV_PATH, "results", "skipped_events")


def write_skip_report(scheme: str, event: str, run_type: str, reason: str) -> None:
    os.makedirs(SKIP_REPORT_DIR, exist_ok=True)
    report_fp = os.path.join(SKIP_REPORT_DIR, f"{scheme}_{run_type}_skipped.jsonl")
    with open(report_fp, "a") as handle:
        handle.write(json.dumps({"scheme": scheme, "event": event, "run_type": run_type,
                                 "reason": reason}) + "\n")


def output_paths(grid_dir: str, risk_dir: str, model: str) -> dict[str, str]:
    return {
        "test": os.path.join(grid_dir, f"{model}_test.csv"),
        "val": os.path.join(grid_dir, f"{model}_val.csv"),
        "ipcw": os.path.join(grid_dir, f"{model}_ipcw_reference.csv.gz"),
        "risk": os.path.join(risk_dir, f"{model}_risk_scores.csv"),
        "folds": os.path.join(risk_dir, f"{model}_outer_folds.csv"),
    }


def _atomic_csv(df: pl.DataFrame, path: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    df.write_csv(tmp)
    os.replace(tmp, path)


def write_result(result: NestedResult, paths: dict[str, str], model: str) -> None:
    """Write one model's files. The caller publishes the completion record after these writes."""
    for fp in paths.values():
        os.makedirs(os.path.dirname(fp), exist_ok=True)
    _atomic_csv(result.test_df, paths["test"])
    _atomic_csv(result.val_df, paths["val"])
    tmp = f"{paths['ipcw']}.tmp.{os.getpid()}"
    write_ipcw_reference_csv(result.ipcw_df, tmp)
    os.replace(tmp, paths["ipcw"])
    _atomic_csv(result.fold_df, paths["folds"])
    _atomic_csv(result.risk_scores.rename({"risk_score": f"{model}_risk_score"}), paths["risk"])


def fit_penalized(df: pl.DataFrame, *, model: str, label: str, paths: dict[str, str],
                  base_cols: list[str], continuous_vars: list[str], penalized_cols: list[str],
                  event: str, args, pca_config=None, n_jobs: int | None = None) -> NestedResult | None:
    started = time.time()
    with model_run(paths, args, event, model, df, base_cols, continuous_vars, penalized_cols, pca_config) as fit:
        if not fit:
            return None
        result = run_nested_CoxPH(
            df, base_cols, continuous_vars, penalized_cols, args.l1_ratios, args.alphas,
            pca_config=pca_config, event_col=event, tstop_col=f"tt_{event}",
            max_iter=args.max_iter, n_splits=args.n_splits, n_jobs=n_jobs,
            selection_metric=args.selection_metric,
            adaptive_low_alphas=adaptive_low_alphas_for(args.alphas), label=label,
        )
        write_result(result, paths, model)
    print(f"[time] {label} {model} model: {(time.time() - started) / 60:.2f}m "
          f"({result.risk_scores.height} patients scored)", flush=True)
    return result


def fit_base(df: pl.DataFrame, *, label: str, paths: dict[str, str], base_cols: list[str],
             continuous_vars: list[str], event: str, args, n_jobs: int | None = None) -> NestedResult | None:
    started = time.time()
    with model_run(paths, args, event, "base", df, base_cols, continuous_vars, []) as fit:
        if not fit:
            return None
        result = run_nested_base_CoxPH(
            df, base_cols, continuous_vars, event_col=event, tstop_col=f"tt_{event}",
            max_iter=args.max_iter, n_splits=args.n_splits, n_jobs=n_jobs,
        )
        write_result(result, paths, "base")
    print(f"[time] {label} base model: {(time.time() - started) / 60:.2f}m", flush=True)
    return result


def add_grid_arguments(parser) -> None:
    from pipelines.training.slurm_array_utils import DEFAULT_ALPHAS, DEFAULT_L1_RATIOS, parse_float_list

    parser.add_argument("--n-jobs", type=int, default=None,
                        help="worker processes (default: SLURM_CPUS_PER_TASK, else all cores)")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--alphas", type=parse_float_list, default=DEFAULT_ALPHAS)
    parser.add_argument("--l1-ratios", type=parse_float_list, default=DEFAULT_L1_RATIOS)
    parser.add_argument("--selection-metric", default="mean_auc(t)",
                        choices=["mean_auc(t)", "mean_c_index"],
                        help="inner-CV criterion that picks (l1_ratio, alpha)")
    parser.add_argument("--overwrite", action="store_true")
