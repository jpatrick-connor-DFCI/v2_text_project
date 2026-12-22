"""Grid search with a hold-out test: outer fold 0 of the nested engine, on its own."""

from __future__ import annotations

import polars as pl

from .engine import run_nested_CoxPH


def run_grid_CoxPH_parallel(
    df: pl.DataFrame,
    base_cols: list[str],
    continuous_vars: list[str],
    penalized_cols: list[str],
    l1_ratios: list[float],
    alphas_to_test: list[float],
    pca_config: dict[str, tuple[list[str], int]] | None = None,
    event_col: str = "event",
    tstop_col: str = "tstop",
    max_iter: int = 1000,
    n_splits: int = 5,
    time_evals: tuple[int, int] = (5, 95),
    n_jobs: int | None = None,
    id_col: str = "DFCI_MRN",
    return_audit: bool = False,
    adaptive_low_alphas: list[float] | None = None,
    selection_metric: str = "mean_auc(t)",
    verbose: bool = True,
):
    """Cross-validate the (l1_ratio, alpha) grid on 80% of ``df`` and test the winner on the
    canonical 20% hold-out.

    Returns ``(test_df, val_df, model)`` (plus the IPCW reference frame when ``return_audit``).
    ``model`` is a dict with the hold-out model's ``coef``, ``colnames``, ``l1_ratio`` and
    ``alpha``; its coefficients apply to features preprocessed as in ``engine._prepare_split``.
    """
    result = run_nested_CoxPH(
        df, base_cols, continuous_vars, penalized_cols, l1_ratios, alphas_to_test,
        pca_config=pca_config, event_col=event_col, tstop_col=tstop_col, id_col=id_col,
        n_splits=n_splits, max_iter=max_iter, n_jobs=n_jobs, selection_metric=selection_metric,
        adaptive_low_alphas=adaptive_low_alphas, holdout_only=True, time_evals=time_evals,
        return_model=True, verbose=verbose,
    )
    out = (result.test_df, result.val_df, result.model)
    return (*out, result.ipcw_df) if return_audit else out
