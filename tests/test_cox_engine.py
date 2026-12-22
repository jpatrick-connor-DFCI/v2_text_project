"""The nested Cox engine: splits, warm-started paths, fallbacks and the end-to-end contract."""
import json
import sys
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import pytest
from sklearn.model_selection import train_test_split
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from survival.cox_models import engine  # noqa: E402
from survival.cox_models import (  # noqa: E402
    fit_alpha_path, outer_splits, run_base_CoxPH, run_grid_CoxPH_parallel,
    run_nested_base_CoxPH, run_nested_CoxPH,
)
from survival.cox_models._common import _make_surv_array  # noqa: E402

ALPHAS = np.logspace(-3, 0, 6).tolist()
L1 = [0.5, 1.0]


def _cohort(n=600, p=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.zeros(p)
    beta[:5] = [0.8, -0.6, 0.5, 0.4, -0.4]
    age = rng.normal(60, 10, n)
    sex = rng.integers(0, 2, n).astype(float)
    hazard = np.exp(X @ beta + 0.03 * (age - 60) + 0.3 * sex)
    t = rng.exponential(400 / hazard)
    c = rng.exponential(600, n)
    cols = {f"F{i}": X[:, i] for i in range(p)}
    df = pl.DataFrame({"DFCI_MRN": np.arange(1000, 1000 + n), "event": (t <= c).astype(int),
                       "tstop": np.ceil(np.minimum(t, c)) + 1, "AGE": age, "GENDER": sex, **cols})
    return df, list(cols)


def _nested(df, feats, **kwargs):
    kwargs.setdefault("n_jobs", 1)
    kwargs.setdefault("verbose", False)
    return run_nested_CoxPH(df, ["GENDER", "AGE"], ["AGE"] + feats, feats, L1, ALPHAS, **kwargs)


def _centred(n=400, p=25, seed=1):
    df, feats = _cohort(n, p, seed)
    X = df.select(feats).to_numpy()
    X = X - X.mean(axis=0)
    y = _make_surv_array(df["event"].to_numpy(), df["tstop"].to_numpy())
    return X, y


# ---------------------------------------------------------------- splits

def test_outer_fold_zero_is_the_canonical_holdout_and_folds_partition_the_cohort():
    event = np.random.default_rng(0).integers(0, 2, 503)
    splits = outer_splits(event, 5)
    _, canonical_test = train_test_split(np.arange(503), test_size=0.2, stratify=event, random_state=1234)
    assert np.array_equal(splits[0][1], np.sort(canonical_test))
    assert np.array_equal(np.sort(np.concatenate([test for _, test in splits])), np.arange(503))
    for train, test in splits:
        assert not set(train) & set(test)
        assert len(train) + len(test) == 503
    assert len(outer_splits(event, 5, holdout_only=True)) == 1


# ---------------------------------------------------------------- warm-started path

def test_path_matches_one_fit_per_alpha():
    X, y = _centred()
    alphas = np.logspace(0, -3, 7)
    penalty = np.ones(X.shape[1])
    coef, errors = fit_alpha_path(X, y, alphas, 0.5, penalty, max_iter=5000)
    assert not errors and np.isfinite(coef).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, alpha in enumerate(alphas):
            single = CoxnetSurvivalAnalysis(alphas=[alpha], l1_ratio=0.5, max_iter=5000).fit(X, y).coef_[:, 0]
            assert np.abs(coef[:, i] - single).max() < 2e-3


def test_path_resumes_where_the_solver_stops_early():
    # A long run of alphas that all give the zero model makes scikit-survival end the path
    # before it reaches the informative ones. Every requested alpha must still be solved.
    X, y = _centred()
    alphas = np.r_[np.logspace(3, 1, 12), np.logspace(-1, -3, 5)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct = CoxnetSurvivalAnalysis(alphas=alphas, l1_ratio=0.5, max_iter=10**5).fit(X, y)
        assert len(direct.alphas_) < len(alphas)          # the behaviour being guarded against
        coef, errors = fit_alpha_path(X, y, alphas, 0.5, np.ones(X.shape[1]), max_iter=5000)
        assert not errors and np.isfinite(coef).all()
        assert np.abs(coef[:, :12]).max() == 0.0
        last = CoxnetSurvivalAnalysis(alphas=[alphas[-1]], l1_ratio=0.5, max_iter=5000).fit(X, y).coef_[:, 0]
    assert np.abs(coef[:, -1] - last).max() < 2e-3


def test_path_keeps_the_alphas_that_fit_when_small_ones_overflow():
    X, y = _centred()
    alphas = np.logspace(0, -4, 9)
    real = engine._coxnet

    def overflowing(chunk, *args, **kwargs):
        if min(chunk) < 1e-2:
            raise ArithmeticError("Numerical error, because weights are too large. Consider increasing alpha.")
        return real(chunk, *args, **kwargs)

    with mock.patch.object(engine, "_coxnet", overflowing), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coef, errors = fit_alpha_path(X, y, alphas, 1.0, np.ones(X.shape[1]))
    solved = np.isfinite(coef).all(axis=0)
    assert solved.tolist() == (alphas >= 1e-2).tolist()
    assert errors and "overflow" in errors[0]


def test_path_rejects_an_unsorted_grid():
    X, y = _centred()
    with pytest.raises(ValueError):
        fit_alpha_path(X, y, np.array([0.01, 0.1]), 0.5, np.ones(X.shape[1]))


# ---------------------------------------------------------------- end to end

@pytest.fixture(scope="module")
def fitted():
    df, feats = _cohort()
    return df, feats, _nested(df, feats)


def test_every_patient_is_scored_once_out_of_fold(fitted):
    df, _feats, result = fitted
    risk = result.risk_scores
    assert sorted(risk["DFCI_MRN"].to_list()) == sorted(df["DFCI_MRN"].to_list())
    assert risk["risk_score"].is_finite().all()
    assert sorted(risk["outer_fold"].unique().to_list()) == [0, 1, 2, 3, 4]
    assert result.fold_df.height == 5


def test_holdout_metrics_are_those_of_outer_fold_zero(fitted):
    df, _feats, result = fitted
    fold0 = result.risk_scores.filter(pl.col("outer_fold") == 0).join(df, on="DFCI_MRN")
    c_index = concordance_index_censored(
        fold0["event"].to_numpy().astype(bool), fold0["tstop"].to_numpy(), fold0["risk_score"].to_numpy())[0]
    row = result.test_df.row(0, named=True)
    assert row["mean_c_index"] == pytest.approx(c_index, abs=1e-12)
    assert row["n_test"] == fold0.height
    assert 0.6 < row["mean_c_index"] < 1.0 and 0.6 < row["mean_auc(t)"] < 1.0
    assert len(json.loads(row["auc_eval_times"])) == len(json.loads(row["auc_curve"])) == 50
    # The IPCW reference of the hold-out is its training set: everyone outside fold 0.
    reference = result.ipcw_df.filter(pl.col("eval_data") == "test")
    assert reference.height == 1
    train_ids = set(json.loads(reference["reference_ids"][0]))
    assert train_ids == set(df["DFCI_MRN"].to_list()) - set(fold0["DFCI_MRN"].to_list())
    assert result.ipcw_df.filter(pl.col("eval_data") == "cv").height == 5


def test_selected_pair_is_the_cv_winner_and_reproduces_an_independent_fit(fitted):
    df, feats, result = fitted
    row = result.test_df.row(0, named=True)
    best = result.val_df.filter(pl.col("mean_auc(t)").is_finite()).sort(
        "mean_auc(t)", descending=True, maintain_order=True).row(0, named=True)
    assert (row["selected_l1_ratio"], row["selected_alpha"]) == (best["l1_ratio"], best["alpha"])
    assert row["selected_cv_mean_auc(t)"] == pytest.approx(best["mean_auc(t)"])
    assert result.val_df.height == len(L1) * len(ALPHAS)

    # Refit by hand with scikit-survival on the hold-out's training patients.
    fold0_ids = set(result.risk_scores.filter(pl.col("outer_fold") == 0)["DFCI_MRN"].to_list())
    cols = ["GENDER", "AGE"] + feats
    train = df.filter(~pl.col("DFCI_MRN").is_in(list(fold0_ids)))
    test = df.filter(pl.col("DFCI_MRN").is_in(list(fold0_ids)))
    X_tr, X_te = train.select(cols).to_numpy(), test.select(cols).to_numpy()
    mu, sd = X_tr[:, 1:].mean(axis=0), X_tr[:, 1:].std(axis=0)
    X_tr[:, 1:], X_te[:, 1:] = (X_tr[:, 1:] - mu) / sd, (X_te[:, 1:] - mu) / sd
    penalty = np.array([0.0, 0.0] + [1.0] * len(feats))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxnetSurvivalAnalysis(alphas=[row["selected_alpha"]], l1_ratio=row["selected_l1_ratio"],
                                       penalty_factor=penalty, max_iter=1000)
        model.fit(X_tr, _make_surv_array(train["event"].to_numpy(), train["tstop"].to_numpy()))
    manual = dict(zip(test["DFCI_MRN"].to_list(), model.predict(X_te)))
    ours = result.risk_scores.filter(pl.col("outer_fold") == 0)
    diff = np.array([manual[m] for m in ours["DFCI_MRN"].to_list()]) - ours["risk_score"].to_numpy()
    assert np.abs(diff - diff.mean()).max() < 1e-6      # equal up to the intercept-like offset


def test_worker_processes_give_the_same_answer_as_one_process(fitted):
    df, feats, serial = fitted
    parallel = _nested(df, feats, n_jobs=2)
    assert serial.val_df.select("mean_auc(t)", "mean_c_index").equals(
        parallel.val_df.select("mean_auc(t)", "mean_c_index"))
    a = serial.risk_scores.sort("DFCI_MRN")
    b = parallel.risk_scores.sort("DFCI_MRN")
    assert a["outer_fold"].to_list() == b["outer_fold"].to_list()
    assert np.allclose(a["risk_score"].to_numpy(), b["risk_score"].to_numpy(), atol=1e-10)


def test_final_fit_falls_back_to_the_next_cv_candidate_on_overflow():
    df, feats = _cohort(n=400, p=12, seed=3)
    real = engine._coxnet
    n_outer_train = int(round(400 * 0.8))
    rejected = []

    def flaky(chunk, l1_ratio, penalty, max_iter):
        model = real(chunk, l1_ratio, penalty, max_iter)
        fit = model.fit

        def guarded(X, y):
            # Only the single-alpha final fits (full outer-training sets) overflow, once each.
            key = hash(np.ascontiguousarray(X[:8]).tobytes())      # identifies the training set
            if len(chunk) == 1 and X.shape[0] >= n_outer_train - 2 and key not in rejected:
                rejected.append(key)
                raise ArithmeticError("Numerical error, because weights are too large.")
            return fit(X, y)

        model.fit = guarded
        return model

    with mock.patch.object(engine, "_coxnet", flaky):
        result = _nested(df, feats)
    assert rejected, "the patched overflow never fired"
    assert (result.fold_df["selected_rank"] == 2).all()
    assert result.risk_scores["risk_score"].is_finite().all()


def test_low_alpha_extension_runs_only_when_the_winner_sits_on_the_boundary():
    df, feats = _cohort(n=500, p=20, seed=4)
    high_only = [1.0, 0.5]          # far too strong: the winner is the smallest alpha given
    result = run_nested_CoxPH(df, ["GENDER", "AGE"], ["AGE"] + feats, feats, [0.5], high_only,
                              adaptive_low_alphas=[0.05, 0.01], n_jobs=1, verbose=False)
    assert sorted(result.val_df["alpha"].to_list()) == [0.01, 0.05, 0.5, 1.0]
    assert result.test_df["selected_alpha"][0] < 0.5
    untouched = run_nested_CoxPH(df, ["GENDER", "AGE"], ["AGE"] + feats, feats, [0.5], [1.0, 0.05, 0.01],
                                 adaptive_low_alphas=[1e-6], n_jobs=1, verbose=False, holdout_only=True)
    assert 1e-6 not in untouched.val_df["alpha"].to_list() or untouched.test_df["selected_alpha"][0] == 0.01


def test_group_pca_is_fit_per_outer_fold_and_scores_everyone():
    df, feats = _cohort(n=400, p=24, seed=5)
    result = run_nested_CoxPH(df, ["GENDER", "AGE"], ["AGE"], feats, [0.5], ALPHAS,
                              pca_config={"GRP": (feats, 6)}, n_jobs=1, verbose=False)
    assert result.risk_scores.height == 400
    assert result.risk_scores["risk_score"].is_finite().all()
    assert result.test_df["mean_c_index"][0] > 0.55


def test_missing_values_are_imputed_from_training_rows_only():
    df, feats = _cohort(n=400, p=10, seed=6)
    holes = np.random.default_rng(0).random(400) < 0.1
    df = df.with_columns(pl.when(pl.Series(holes)).then(None).otherwise(pl.col("F0")).alias("F0"))
    result = _nested(df, feats)
    assert result.risk_scores.height == 400 and result.risk_scores["risk_score"].is_finite().all()


def test_unusable_rows_are_dropped_before_splitting():
    df, feats = _cohort(n=300, p=8, seed=7)
    bad = df.head(3).with_columns(pl.lit(0.0).alias("tstop"), (pl.col("DFCI_MRN") + 10_000).alias("DFCI_MRN"))
    result = _nested(pl.concat([df, bad]), feats)
    assert result.risk_scores.height == 300


# ---------------------------------------------------------------- wrappers and the base model

def test_grid_wrapper_returns_the_holdout_only_view():
    df, feats = _cohort(n=400, p=10, seed=8)
    test_df, val_df, model, ipcw = run_grid_CoxPH_parallel(
        df, ["GENDER", "AGE"], ["AGE"] + feats, feats, L1, ALPHAS, n_jobs=1, return_audit=True, verbose=False)
    full = _nested(df, feats)
    assert test_df["mean_c_index"][0] == pytest.approx(full.test_df["mean_c_index"][0], abs=1e-12)
    assert val_df.select("mean_auc(t)").equals(full.val_df.select("mean_auc(t)"))
    assert model["colnames"] == ["GENDER", "AGE"] + feats and len(model["coef"]) == 2 + len(feats)
    assert ipcw.filter(pl.col("eval_data") == "test").height == 1


def test_base_model_shares_the_outer_folds_of_the_penalized_model(fitted):
    df, _feats, result = fitted
    base = run_nested_base_CoxPH(df, ["GENDER", "AGE"], ["AGE"], n_jobs=1)
    merged = base.risk_scores.join(result.risk_scores, on="DFCI_MRN", suffix="_text")
    assert merged.height == df.height
    assert (merged["outer_fold"] == merged["outer_fold_text"]).all()
    assert 0.5 < base.test_df["mean_c_index"][0] < result.test_df["mean_c_index"][0]
    two_rows = run_base_CoxPH(df, ["GENDER", "AGE"], ["AGE"])
    assert two_rows["eval_data"].to_list() == ["cv_data", "test_data"]
    assert two_rows.filter(pl.col("eval_data") == "test_data")["mean_c_index"][0] == pytest.approx(
        base.test_df["mean_c_index"][0], abs=1e-12)


def test_all_failed_cv_raises_with_the_cause():
    df, feats = _cohort(n=300, p=8, seed=9)

    def broken(*_args, **_kwargs):
        raise ArithmeticError("Numerical error, because weights are too large.")

    with mock.patch.object(engine, "_coxnet", broken), pytest.raises(RuntimeError, match="overflow"):
        _nested(df, feats)


def test_worker_count_respects_the_slurm_memory_grant(monkeypatch):
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(16 * 1024))
    few = engine.resolve_workers(32, 50, n_train=30_000, n_cols=2_400)
    assert 1 <= few < 32
    monkeypatch.delenv("SLURM_MEM_PER_NODE")
    assert engine.resolve_workers(8, 50, n_train=30_000, n_cols=2_400) == 8
    assert engine.resolve_workers(8, 3, n_train=1_000, n_cols=10) == 3
