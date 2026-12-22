"""Baseline (unpenalized) CoxPH model: scaling helper + CV/held-out-test fit."""

import polars as pl
from sklearn.preprocessing import StandardScaler


def scale_model_data(X_train: pl.DataFrame, X_test: pl.DataFrame, continuous_vars: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Standardize continuous variables in training and test sets.

    Args:
        X_train (pl.DataFrame): Training feature DataFrame.
        X_test (pl.DataFrame): Test feature DataFrame.
        continuous_vars (list[str]): List of column names to standardize.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame]: Scaled X_train and X_test.
    """
    if not continuous_vars:
        return X_train, X_test
    train_continuous = X_train.select(continuous_vars).to_numpy()
    test_continuous = X_test.select(continuous_vars).to_numpy()
    scaler = StandardScaler().fit(train_continuous)
    train_scaled = scaler.transform(train_continuous)
    test_scaled = scaler.transform(test_continuous)
    X_train_scaled = X_train.with_columns(
        [pl.Series(c, train_scaled[:, i]) for i, c in enumerate(continuous_vars)]
    )
    X_test_scaled = X_test.with_columns(
        [pl.Series(c, test_scaled[:, i]) for i, c in enumerate(continuous_vars)]
    )
    return X_train_scaled, X_test_scaled


def run_base_CoxPH(df: pl.DataFrame, base_cols: list[str], continuous_vars: list[str],
                   event_col: str = 'event', tstop_col: str = 'tstop',
                   max_iter: int = 1000, n_splits: int = 5,
                   time_evals: tuple[int, int] = (5, 95),
                   id_col: str = 'DFCI_MRN',
                   return_audit: bool = False,
                   n_jobs: int | None = None):
    """Baseline (unpenalized) Cox model: 5-fold CV on 80% and a test on the canonical 20% hold-out.

    Returns a two-row frame (``eval_data`` = ``cv_data`` / ``test_data``), plus the IPCW
    reference frame when ``return_audit``.
    """
    from .engine import run_nested_base_CoxPH

    result = run_nested_base_CoxPH(
        df, base_cols, continuous_vars, event_col=event_col, tstop_col=tstop_col, id_col=id_col,
        n_splits=n_splits, max_iter=max_iter, n_jobs=n_jobs, holdout_only=True, time_evals=time_evals,
    )
    shared = ["mean_c_index", "mean_auc(t)", "mean_ibs", "auc_eval_times"]
    result_df = pl.concat([
        result.val_df.select(shared).with_columns(pl.lit("cv_data").alias("eval_data")),
        result.test_df.select(shared).with_columns(pl.lit("test_data").alias("eval_data")),
    ]).select(["eval_data"] + shared)
    return (result_df, result.ipcw_df) if return_audit else result_df
