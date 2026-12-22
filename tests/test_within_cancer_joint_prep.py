"""Check the per-cancer joint Cox refits for the Figure 3 supplement."""

import gzip

import numpy as np
import polars as pl

from figures.prep import figure3, parallel
from figures.prep import within_cancer_joint as prep
from shared.palette import SELECTED_CANCER_TYPES


def _event_frame(n, seed, cancer_offset=0):
    rng = np.random.default_rng(seed)
    text = rng.normal(size=n)
    stage = rng.normal(size=n)
    time = rng.exponential(np.exp(-(text + 0.3 * stage)))
    event = (rng.uniform(size=n) < 0.7).astype(int)
    return pl.DataFrame({
        "DFCI_MRN": np.arange(cancer_offset, cancer_offset + n),
        "text_risk_score": text, "stage_risk_score": stage,
        "death": event, "tt_death": time + 1e-3,
    })


def test_fit_joint_cox_matches_main_columns_and_guards_small_slices():
    frame = _event_frame(200, 0)
    rows = figure3._fit_joint_cox(frame, ["text_risk_score", "stage_risk_score"],
                                  scheme="death_met", event="death")
    betas = pl.DataFrame(rows)
    assert betas.columns == figure3.JOINT_BETA_COLUMNS
    assert set(betas["fit_variant"]) == {"unpenalized", "ridge_0.01"}
    text = betas.filter((pl.col("modality") == "text") & (pl.col("fit_variant") == "unpenalized"))
    assert text["beta"].item() > 0 and text["p_value"].item() < 0.05
    assert figure3._fit_joint_cox(frame.head(10), ["text_risk_score", "stage_risk_score"],
                                  scheme="death_met", event="death") == []
    constant = frame.with_columns(pl.lit(1.0).alias("stage_risk_score"))
    assert figure3._fit_joint_cox(constant, ["text_risk_score", "stage_risk_score"],
                                  scheme="death_met", event="death") == []


def test_refits_each_selected_cancer_separately(monkeypatch):
    breast = _event_frame(200, 1)
    lung = _event_frame(10, 2, cancer_offset=1000)
    other = _event_frame(200, 3, cancer_offset=2000)
    merged = pl.concat([breast, lung, other])
    monkeypatch.setattr(prep, "_joint_event_frames", lambda scheme: iter(
        [("death", merged, ["text_risk_score", "stage_risk_score"])]))
    cancer = pl.DataFrame({
        "DFCI_MRN": [str(i) for i in merged["DFCI_MRN"]],
        "cancer_type": ["BREAST"] * 200 + ["LUNG"] * 10 + ["PROSTATE"] * 200,
    })
    betas, fits = prep.within_cancer_joint_betas("death_met", cancer)
    assert betas.columns == prep.WITHIN_CANCER_JOINT_BETA_COLUMNS
    assert set(betas["cancer_type"]) == {"BREAST"}
    assert betas.filter(pl.col("fit_variant") == "unpenalized")["n"].to_list() == [200, 200]
    # Standardized within the stratum: identical to fitting Breast on its own.
    alone = pl.DataFrame(figure3._fit_joint_cox(
        breast, ["text_risk_score", "stage_risk_score"], scheme="death_met", event="death"))
    assert np.allclose(betas["beta"].to_numpy(), alone["beta"].to_numpy())
    status = dict(zip(fits["cancer_type"], fits["status"]))
    assert fits["cancer_type"].to_list() == list(SELECTED_CANCER_TYPES)
    assert status["BREAST"] == "fitted" and status["LUNG"] == "not_fitted"
    assert status["CUP"] == "no_patients"
    assert "PROSTATE" not in status


def test_cancer_labels_are_normalized_and_restricted(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "FEATURE_PATH", str(tmp_path))
    labels = pl.DataFrame({"DFCI_MRN": ["1", "2", "3"], "CANCER_TYPE": ["Breast", " lung ", "OTHER"]})
    with gzip.open(tmp_path / "cancer_type_df.csv.gz", "wt") as handle:
        handle.write(labels.write_csv())
    result = prep._selected_cancer_labels()
    assert result.to_dicts() == [{"DFCI_MRN": "1", "cancer_type": "BREAST"},
                                 {"DFCI_MRN": "2", "cancer_type": "LUNG"}]


def test_parallel_fits_match_serial(monkeypatch):
    frames = [("death", _event_frame(200, 4), ["text_risk_score", "stage_risk_score"]),
              ("progression", _event_frame(150, 5).rename({"death": "progression", "tt_death": "tt_progression"}),
               ["text_risk_score", "stage_risk_score"])]
    monkeypatch.setattr(figure3, "_joint_event_frames", lambda scheme: iter(frames))
    monkeypatch.setattr(prep, "_joint_event_frames", lambda scheme: iter(frames))
    cancer = pl.DataFrame({"DFCI_MRN": [str(i) for i in range(200)],
                           "cancer_type": ["BREAST"] * 120 + ["LUNG"] * 80})
    serial_joint = figure3._joint_betas("death_met")
    serial_cancer = prep.within_cancer_joint_betas("death_met", cancer)
    with parallel.process_pool(2) as pool:
        assert pool is not None
        assert figure3._joint_betas("death_met", pool).equals(serial_joint)
        for expected, actual in zip(serial_cancer, prep.within_cancer_joint_betas("death_met", cancer, pool)):
            assert actual.equals(expected)
    assert set(serial_joint["event"]) == {"death", "progression"}


def test_combined_pass_keeps_pooled_and_within_cancer_failures_apart(monkeypatch):
    """One analysis failing for a scheme must not lose the other, nor any other scheme."""
    frames = [("death", _event_frame(200, 4), ["text_risk_score", "stage_risk_score"])]
    monkeypatch.setattr(figure3, "SCHEMES", ["death_met", "icd3_post", "phecode_post"])
    monkeypatch.setattr(figure3, "_joint_event_frames", lambda scheme: iter(frames))
    monkeypatch.setattr(prep, "_joint_event_frames", lambda scheme: iter(frames))
    monkeypatch.setattr(parallel, "resolve_workers", lambda n_jobs=None: 1)
    monkeypatch.setattr(prep, "resolve_workers", lambda n_jobs=None: 1)
    cancer = pl.DataFrame({"DFCI_MRN": [str(i) for i in range(200)],
                           "cancer_type": ["BREAST"] * 120 + ["LUNG"] * 80})
    monkeypatch.setattr(prep, "_selected_cancer_labels", lambda: cancer)
    expected_pooled = figure3._joint_betas("death_met")
    expected_strata = prep.within_cancer_joint_betas("death_met", cancer)[0]

    strata, collect = prep.within_cancer_joint_betas, prep._collect_pooled

    def failing_strata(scheme, cancer, pool=None, *, pooled=None):
        if scheme == "icd3_post":
            if pooled is not None:       # as when a later event's join fails mid-scheme
                pooled.clear()
            raise ValueError("within-cancer join failed")
        return strata(scheme, cancer, pool, pooled=pooled)

    def failing_pooled(fits):
        fits = list(fits)
        rows = collect(fits)
        if fits and not rows.is_empty() and rows["scheme"][0] == "phecode_post":
            raise RuntimeError("pooled fit failed")
        return rows

    monkeypatch.setattr(prep, "within_cancer_joint_betas", failing_strata)
    monkeypatch.setattr(prep, "_collect_pooled", failing_pooled)
    pooled, betas, fits = prep.prepare_combined_joint()
    # icd3_post lost only its within-cancer rows; phecode_post lost only its pooled rows.
    assert pooled["scheme"].unique(maintain_order=True).to_list() == ["death_met", "icd3_post"]
    assert betas["scheme"].unique(maintain_order=True).to_list() == ["death_met", "phecode_post"]
    assert set(fits["scheme"]) == {"death_met", "phecode_post"}
    assert pooled.filter(pl.col("scheme") == "death_met").equals(expected_pooled)
    assert pooled.filter(pl.col("scheme") == "icd3_post").drop("scheme").equals(expected_pooled.drop("scheme"))
    assert betas.filter(pl.col("scheme") == "death_met").equals(expected_strata)

