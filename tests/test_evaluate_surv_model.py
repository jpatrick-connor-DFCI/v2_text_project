"""evaluate_surv_model scores AUC(t) on the linear predictor, so a Breslow overflow cannot break it.

The test AUC used to be computed on each patient's cumulative hazard H0(t) * exp(lp). One extreme
training linear predictor overflows exp() in the Breslow baseline, making H0 zero (every CHF ties:
AUC exactly 0.5) or NaN (every metric NaN). These tests pin that healthy models score exactly as
before, and that the overflow cases now give the AUC the linear predictor implies.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis  # noqa: E402
from sksurv.linear_model.coxph import BreslowEstimator  # noqa: E402
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, integrated_brier_score  # noqa: E402

from survival.cox_models._common import _make_surv_array, _mean_auc_ignoring_nan, evaluate_surv_model  # noqa: E402


def _data(n=600, p=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    lp = X @ np.linspace(0.8, -0.4, p)
    t_event = rng.exponential(400 * np.exp(-lp))
    t_cens = rng.uniform(50, 1500, size=n)
    y = _make_surv_array((t_event <= t_cens).astype(int), np.minimum(t_event, t_cens))
    return X, y


def _split(X, y, n_train=450):
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def _eval_times(y_train):
    lower, upper = np.percentile(y_train["Survival_in_days"], [5, 95])
    return np.linspace(lower, upper, 50)


def _old_evaluate(model, X_eval, y_train, y_eval, eval_times):
    """The previous implementation: AUC on the cumulative-hazard matrix, sksurv's own mean."""
    chf = np.vstack([f(eval_times) for f in model.predict_cumulative_hazard_function(X_eval, return_array=False)])
    curve, mean_auc = cumulative_dynamic_auc(y_train, y_eval, chf, eval_times)
    ibs = integrated_brier_score(y_train, y_eval, np.exp(-chf), eval_times)
    return mean_auc, ibs, model.score(X_eval, y_eval), curve


class _OverflowModel:
    """A fitted Cox model whose Breslow baseline saw one overflowing training linear predictor."""

    def __init__(self, coef, X_train, y_train, extreme_index, extreme_lp):
        self.coef_ = np.asarray(coef, dtype=float)
        lp_train = X_train @ self.coef_
        lp_train[extreme_index] = extreme_lp
        with np.errstate(over="ignore", invalid="ignore"):
            self._breslow = BreslowEstimator().fit(lp_train, y_train["Status"], y_train["Survival_in_days"])

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_

    def score(self, X, y):
        return concordance_index_censored(y["Status"], y["Survival_in_days"], self.predict(X))[0]

    def predict_cumulative_hazard_function(self, X, return_array=False):
        with np.errstate(over="ignore", invalid="ignore"):
            return self._breslow.get_cumulative_hazard_function(self.predict(X))


class EvaluateSurvModelTests(unittest.TestCase):
    def test_healthy_coxph_matches_previous_scoring(self):
        X, y = _data()
        X_tr, y_tr, X_te, y_te = _split(X, y)
        times = _eval_times(y_tr)
        model = CoxPHSurvivalAnalysis().fit(X_tr, y_tr)
        old = _old_evaluate(model, X_te, y_tr, y_te, times)
        new = evaluate_surv_model(model, X_te, y_tr, y_te, times, return_auc_curve=True)
        np.testing.assert_allclose(new[3], old[3], rtol=0, atol=1e-12)
        self.assertAlmostEqual(new[0], old[0], places=12)
        self.assertAlmostEqual(new[1], old[1], places=12)
        self.assertEqual(new[2], old[2])

    def test_healthy_coxnet_matches_previous_scoring(self):
        X, y = _data(seed=3)
        X_tr, y_tr, X_te, y_te = _split(X, y)
        times = _eval_times(y_tr)
        model = CoxnetSurvivalAnalysis(alphas=[0.01], l1_ratio=0.5, fit_baseline_model=True).fit(X_tr, y_tr)
        old = _old_evaluate(model, X_te, y_tr, y_te, times)
        new = evaluate_surv_model(model, X_te, y_tr, y_te, times, return_auc_curve=True)
        np.testing.assert_allclose(new[3], old[3], rtol=0, atol=1e-12)
        self.assertAlmostEqual(new[0], old[0], places=12)
        self.assertAlmostEqual(new[1], old[1], places=12)
        self.assertEqual(new[2], old[2])

    def _overflow_case(self, extreme_index_fn):
        X, y = _data(seed=5)
        X_tr, y_tr, X_te, y_te = _split(X, y)
        times = _eval_times(y_tr)
        coef = CoxPHSurvivalAnalysis().fit(X_tr, y_tr).coef_
        model = _OverflowModel(coef, X_tr, y_tr, extreme_index_fn(y_tr), extreme_lp=800.0)
        lp_curve, _ = cumulative_dynamic_auc(y_tr, y_te, model.predict(X_te), times)
        expected_auc = _mean_auc_ignoring_nan(lp_curve, y_te, times)
        return model, X_te, y_tr, y_te, times, lp_curve, expected_auc

    def test_zero_baseline_no_longer_ties_auc_at_one_half(self):
        # The overflowing patient outlives every event: H0 is 0 everywhere and every CHF ties.
        case = self._overflow_case(lambda y_tr: int(np.argmax(y_tr["Survival_in_days"])))
        model, X_te, y_tr, y_te, times, lp_curve, expected_auc = case
        old = _old_evaluate(model, X_te, y_tr, y_te, times)
        self.assertAlmostEqual(old[0], 0.5, places=12)               # the bug this fixes
        mean_auc, ibs, c_index, curve = evaluate_surv_model(model, X_te, y_tr, y_te, times, return_auc_curve=True)
        np.testing.assert_allclose(curve, lp_curve, rtol=0, atol=1e-12)
        self.assertAlmostEqual(mean_auc, expected_auc, places=12)
        self.assertGreater(mean_auc, 0.6)
        self.assertAlmostEqual(c_index, model.score(X_te, y_te), places=12)
        self.assertTrue(np.isfinite(ibs))                            # all-zero CHF is still a valid S(t) = 1

    def test_nan_baseline_keeps_auc_and_c_index(self):
        # The overflowing patient leaves the risk set early: inf - inf makes H0 NaN, which used to
        # raise inside cumulative_dynamic_auc and NaN every metric.
        case = self._overflow_case(lambda y_tr: int(np.argmin(y_tr["Survival_in_days"])))
        model, X_te, y_tr, y_te, times, lp_curve, expected_auc = case
        with self.assertRaises(ValueError):
            _old_evaluate(model, X_te, y_tr, y_te, times)
        mean_auc, ibs, c_index = evaluate_surv_model(model, X_te, y_tr, y_te, times)
        self.assertAlmostEqual(mean_auc, expected_auc, places=12)
        self.assertAlmostEqual(c_index, model.score(X_te, y_te), places=12)
        self.assertTrue(np.isnan(ibs))

    def test_one_nan_auc_point_no_longer_makes_the_mean_nan(self):
        # Times before the first test event give a NaN AUC(t); sksurv's mean is then NaN, the CV
        # average (_mean_auc_ignoring_nan) renormalizes over the remaining points.
        X, y = _data(seed=8)
        X_tr, y_tr, X_te, y_te = _split(X, y)
        y_te = y_te.copy()
        y_te["Status"][np.argsort(y_te["Survival_in_days"])[:5]] = False   # earliest test times censored
        test_min = y_te["Survival_in_days"].min()
        first_case = y_te["Survival_in_days"][y_te["Status"]].min()
        times = np.r_[(test_min + first_case) / 2, _eval_times(y_tr)[1:]]   # no case yet at times[0]
        model = CoxPHSurvivalAnalysis().fit(X_tr, y_tr)
        lp_curve, library_mean = cumulative_dynamic_auc(y_tr, y_te, model.predict(X_te), times)
        self.assertTrue(np.isnan(lp_curve[0]))
        self.assertTrue(np.isnan(library_mean))
        mean_auc, _, _ = evaluate_surv_model(model, X_te, y_tr, y_te, times)
        self.assertTrue(np.isfinite(mean_auc))
        self.assertAlmostEqual(mean_auc, _mean_auc_ignoring_nan(lp_curve, y_te, times), places=12)


if __name__ == "__main__":
    unittest.main()
