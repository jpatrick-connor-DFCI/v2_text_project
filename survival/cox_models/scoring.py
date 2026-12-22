"""Reuse censoring and survival estimates for a fixed inner validation split."""

import logging

import numpy as np
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import CensoringDistributionEstimator, SurvivalFunctionEstimator

logger = logging.getLogger(__name__)


class SplitScorer:
    def __init__(self, train, validation, times):
        self.time = validation["Survival_in_days"]
        self.event = validation["Status"]
        self.inside = (times >= self.time.min()) & (times < self.time.max())
        self.memo = {}
        self.ready = False
        if not self.inside.any():
            return
        try:
            weights = CensoringDistributionEstimator().fit(train).predict_ipcw(validation)
            self.controls = self.time[:, None] > times[None, self.inside]
            self.cases = weights[:, None] * (~self.controls & self.event[:, None])
            if times.size > 1:
                survival = SurvivalFunctionEstimator().fit(validation).predict_proba(times)
                self.mass = -np.diff(np.r_[1., survival])
                self.total = 1. - survival[-1]
            self.ready = True
        except ValueError as exc:
            # Same unsupported follow-up behavior as engine._score. C remains usable.
            logger.debug("AUC unavailable on this split: %s", exc)

    def mean_auc(self, lp):
        if not self.ready:
            return np.nan
        order = np.argsort(-lp)
        # Match sksurv's adjacent-score tolerance, keeping the last ROC point per tie.
        ends = np.r_[np.abs(np.diff(lp[order])) > 1e-8, True]
        tp = np.cumsum(self.cases[order], axis=0)[ends]
        fp = np.cumsum(self.controls[order], axis=0)[ends]
        curve = np.full(self.inside.size, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            y = np.ascontiguousarray(np.vstack([np.zeros(tp.shape[1]), tp / tp[-1]]).T)
            x = np.ascontiguousarray(np.vstack([np.zeros(fp.shape[1]), fp / fp[-1]]).T)
            curve[self.inside] = np.sum(np.diff(x) * (y[:, :-1] + y[:, 1:]) / 2., axis=1)
        if curve.size == 1:
            return curve[0]
        finite = np.isfinite(curve)
        denom = self.total if finite.all() else self.mass[finite].sum()
        return (curve[finite] * self.mass[finite]).sum() / denom if denom > 0 else np.nan

    def score(self, lp):
        if not np.isfinite(lp).all():
            return np.nan, np.nan
        key = lp.tobytes()
        if key not in self.memo:
            try:
                c = concordance_index_censored(self.event, self.time, lp)[0]
            except ValueError:
                c = np.nan
            self.memo[key] = c, self.mean_auc(lp)
        return self.memo[key]
