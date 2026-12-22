"""Pooled Cox vs transformer comparison: collection, paired bootstrap, and the command-line tables."""

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import schemes  # noqa: E402
from pipelines.note_transformer import compare_pooled as cp  # noqa: E402
from pipelines.note_transformer import prepare_os_inputs as prep  # noqa: E402
from pipelines.note_transformer.run_os_transformer import build_comparison  # noqa: E402

ENDPOINTS = [("death_met", "death"), ("death_met", "lungM")] + [("icd3_post", c) for c in
                                                              ("C34", "C50", "I26", "J18", "K92", "N17", "R18", "E87")]
TAG = "full_cohort"


def write_sweep(surv_path: str, signal_t: float, signal_p: float, n: int = 400, seed: int = 0):
    """Fake run outputs whose transformer/pooled scores carry ``signal_t`` / ``signal_p`` of the truth."""
    rng = np.random.default_rng(seed)
    for k, (scheme, event) in enumerate(ENDPOINTS):
        frailty = rng.normal(size=n)
        time = rng.exponential(300 * np.exp(-frailty))
        ev = (rng.random(n) < 0.6).astype(int)
        mrn = np.arange(10_000 * (k + 1), 10_000 * (k + 1) + n)
        root = os.path.join(surv_path, "results", schemes.SCHEMES[scheme]["results_dir"],
                            "note_transformer" if event == "death" else f"note_transformer_{event}")
        test_dir = os.path.join(root, TAG, "test")
        risk_dir = os.path.join(surv_path, "results", schemes.SCHEMES[scheme]["results_dir"],
                                "full_cohort_risk_scores", event)
        os.makedirs(test_dir, exist_ok=True)
        os.makedirs(risk_dir, exist_ok=True)
        rows = []
        for landmark in (0.0, 90.0):
            keep = time > landmark
            rows.append(pl.DataFrame({
                "patient_id": mrn[keep].astype(str), "landmark": landmark,
                "log_risk_event": signal_t * frailty[keep] + rng.normal(size=keep.sum()),
                "time_from_landmark": time[keep] - landmark, "event": ev[keep]}))
        preds = os.path.join(test_dir, "test_predictions.csv")
        pl.concat(rows).write_csv(preds)
        folds = rng.integers(0, 5, n)
        for prefix, sig in (("text", signal_p), ("base", 0.2)):
            pl.DataFrame({"DFCI_MRN": mrn, "outer_fold": folds,
                          f"{prefix}_risk_score": sig * frailty + rng.normal(size=n)}).write_csv(
                os.path.join(risk_dir, f"{prefix}_risk_scores.csv"))
        # Cox hold-out files: train+val reference (other MRNs) and the saved test metrics.
        trainval = list(range(10_000 * (k + 1) + n, 10_000 * (k + 1) + 5 * n))
        # Same population as the test patients; the last few are censored beyond the test follow-up,
        # as the real train+val reference covers the test range (sksurv requires it for IPCW).
        ref_time = rng.exponential(300 * np.exp(-rng.normal(size=len(trainval))))
        ref_event = (rng.random(len(trainval)) < 0.6).astype(int)
        ref_time[-5:], ref_event[-5:] = time.max() * 2 + 1, 0
        ref = pl.DataFrame({"eval_data": ["test"], "fold": [None], "reference_ids": [json.dumps(trainval)],
                            "reference_events": [json.dumps(ref_event.tolist())],
                            "reference_times": [json.dumps(ref_time.tolist())]})
        with gzip.open(os.path.join(risk_dir, "text_ipcw_reference.csv.gz"), "wt") as handle:
            handle.write(ref.write_csv())
        pl.DataFrame({"mean_c_index": [0.55 + 0.1 * signal_p], "mean_auc(t)": [0.56 + 0.1 * signal_p]}).write_csv(
            os.path.join(risk_dir, "text_test.csv"))
        pl.DataFrame({"mean_c_index": [0.55], "mean_auc(t)": [0.56]}).write_csv(os.path.join(risk_dir, "base_test.csv"))
        build_comparison(preds, "treatment", os.path.join(test_dir, "comparison.csv"), risk_dir=risk_dir,
                         cox_test_dir=risk_dir, scheme=scheme, event=event,
                         all_patient_ids=[str(m) for m in mrn] + [str(m) for m in trainval])


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    surv = str(tmp_path / "data" / "time-to-event_analysis") + "/"
    monkeypatch.setattr(schemes, "SURV_PATH", surv)
    monkeypatch.setattr(prep, "SURV_PATH", surv)
    write_sweep(surv, signal_t=1.5, signal_p=0.5)
    return surv


def test_wide_table_and_summaries_favour_the_stronger_model(sweep):
    long = cp.collect_comparisons(ENDPOINTS + [("icd3_post", "MISSING")], "treatment", TAG)
    wide = cp.wide_table(long)
    assert wide.select("event").unique().height == len(ENDPOINTS)
    assert set(wide["landmark"].unique().to_list()) == {0.0, 90.0}
    assert (wide["delta_vs_pooled"] > 0).all()
    assert wide.filter(pl.col("event") == "C34")["chapter"][0] == "II Neoplasms"
    assert wide.filter(pl.col("event") == "lungM")["group"][0] == "metastasis"
    summary = cp.summarize_deltas(wide, ["group"], min_test_events=10)
    icd = summary.filter(pl.col("group") == "icd3")
    assert icd["n_endpoints"][0] == 16 and icd["share_transformer_better"][0] == 1.0
    assert icd["wilcoxon_p"][0] < 0.01
    status = cp.endpoint_status(ENDPOINTS + [("icd3_post", "MISSING")], "treatment", TAG)
    assert status.filter(pl.col("event") == "MISSING")["status"][0] == "not_prepared"


def test_holdout_table_reads_the_aligned_scope(sweep):
    hold = cp.collect_holdout(ENDPOINTS, "treatment", TAG)
    assert hold.height == len(ENDPOINTS)
    assert hold["transformer_reason"].is_null().all()
    assert hold["c_transformer"].is_not_null().all() and hold["auc_transformer"].is_not_null().all()
    np.testing.assert_allclose(hold["c_pooled"].to_numpy(), 0.6)
    assert (hold["n_patients"] == 400).all()
    np.testing.assert_allclose(hold["delta_c_vs_pooled"].to_numpy(), hold["c_transformer"].to_numpy() - 0.6)
    summary = cp.summarize_deltas(hold, ["group"], 10, "delta_c_vs_pooled", "c_transformer", "c_pooled")
    assert set(summary["group"]) == {"death", "metastasis", "icd3"}


def test_bootstrap_point_estimates_match_comparison_csv(sweep):
    long = cp.collect_comparisons(ENDPOINTS[:1], "treatment", TAG)
    boot = cp.bootstrap_endpoints(ENDPOINTS[:1], "treatment", TAG, n_boot=50, seed=1)
    for landmark in (0.0, 90.0):
        row = boot.filter(pl.col("landmark") == landmark).row(0, named=True)
        ref = long.filter((pl.col("landmark") == landmark)).select("model", "c_index")
        ref = dict(zip(ref["model"], ref["c_index"]))
        assert row["c_transformer"] == pytest.approx(ref["transformer"])
        assert row["c_cox_text_oof"] == pytest.approx(ref["cox_text_oof"])
        assert row["delta_vs_pooled_lo"] < row["delta_vs_pooled"] < row["delta_vs_pooled_hi"]
        assert row["delta_vs_pooled_lo"] > 0 and 1 / 50 <= row["p_vs_pooled"] <= 0.1


def test_bootstrap_of_equal_models_is_centred_on_zero():
    rng = np.random.default_rng(3)
    n = 300
    score = rng.normal(size=n)
    frame = pl.DataFrame({"patient_id": [str(i) for i in range(n)], "log_risk_event": score,
                          "time_from_landmark": rng.exponential(100, n), "event": (rng.random(n) < 0.5).astype(int),
                          "text_score": score, "text_fold": rng.integers(0, 3, n).astype(float)})
    frame = frame.with_columns(pl.col("text_fold").cast(pl.Int64).cast(pl.String).alias("_stratum"))
    res = cp.paired_bootstrap(frame, "_stratum", n_boot=40, seed=0)
    assert res["delta_vs_pooled"] == 0 and res["delta_vs_pooled_lo"] == 0 == res["delta_vs_pooled_hi"]
    assert res["p_vs_pooled"] == 1.0


def test_write_tables_feeds_the_figure5_scatter(sweep, tmp_path):
    """The command-line tables, and the Figure 5a panel table built from them."""
    from figures.prep import figure5 as f5
    from pipelines.note_transformer import transformer_figures as tf

    out_dir = tmp_path / "comparison"
    tables = cp.write_tables(ENDPOINTS + [("icd3_post", "MISSING")], "treatment", TAG, str(out_dir), n_boot=30)
    for name in ("sweep_status.csv", "holdout_aligned.csv", "holdout_summary.csv", "endpoint_landmark_c_index.csv",
                 "bootstrap_death_met.csv", "summary_by_group_landmark.csv", "icd3_chapter_summary.csv"):
        assert (out_dir / name).exists(), name
    assert tables["sweep_status"].filter(pl.col("status") == "tested").height == len(ENDPOINTS)

    scatter = f5.transformer_vs_pooled(pl.read_csv(out_dir / "holdout_aligned.csv", infer_schema_length=None))
    assert scatter.columns == list(f5.SCATTER_SCHEMA)
    assert scatter.height == len(ENDPOINTS)
    assert set(scatter["group"]) == {"death", "mets", "icd3_post"}
    np.testing.assert_allclose(scatter["pooled_cindex"].to_numpy(), 0.6)
    np.testing.assert_allclose(scatter["delta_cindex"].to_numpy(),
                               scatter["transformer_cindex"].to_numpy() - scatter["pooled_cindex"].to_numpy())
    # Endpoints with too few held-out events are left out of the panel.
    assert f5.transformer_vs_pooled(pl.read_csv(out_dir / "holdout_aligned.csv", infer_schema_length=None),
                                    min_test_events=10_000).height == 0
    assert f5.transformer_vs_pooled(pl.DataFrame()).columns == list(f5.SCATTER_SCHEMA)

    # A second run with nothing tested removes the tables instead of leaving the old sweep's.
    cp.write_tables([("icd3_post", "MISSING")], "treatment", TAG, str(out_dir), n_boot=0)
    assert not (out_dir / "holdout_aligned.csv").exists()
    assert (out_dir / "sweep_status.csv").exists()

    # The diagnostic matplotlib figures still draw from the same tables.
    import matplotlib
    matplotlib.use("Agg")
    cp.write_tables(ENDPOINTS, "treatment", TAG, str(out_dir), n_boot=0)
    fig = tf.fig_holdout_scatter(tf.load_comparison(str(out_dir))["holdout"])
    assert fig is not None
    assert all(os.path.getsize(path) > 0 for path in tf.save_fig(fig, "holdout_aligned_scatter", str(tmp_path / "figs")))
