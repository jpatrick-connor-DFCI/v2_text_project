"""Metastasis endpoints: any pre-anchor metastasis excludes a patient from every site, and
primary brain cancers are excluded from brain metastasis."""
from datetime import datetime

import polars as pl

from pipelines.preprocessing import generate_embedding_prediction_datasets as gen


def _met_tables(tmp_path, records):
    for site in gen.MET_SITES:
        # a site with no cohort records still gets one row (patient 99 is outside the cohort),
        # because a header-only CSV reads back as text columns
        rows = [r for r in records if r[2] == f"{site}M"] or [(99, "2020-01-01", f"{site}M")]
        pl.DataFrame({"dfci_mrn": [float(r[0]) for r in rows], "date": [r[1] for r in rows],
                      "type": [r[2] for r in rows], "event": [1] * len(rows)},
                     schema={"dfci_mrn": pl.Float64, "date": pl.String, "type": pl.String, "event": pl.Int64},
                     ).write_csv(tmp_path / f"clinical_to_{site}_met.csv")


def test_any_prior_met_excludes_every_site_and_brain_primaries_leave_brain_mets(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "PROCESSED_DATA_PATH", str(tmp_path))
    # 1: bone met before the anchor, liver met after.  2: liver met after.
    # 3: primary brain cancer with a brain met after.  4: brain met after.  5: nothing.
    _met_tables(tmp_path, [
        (1, "2019-12-01", "boneM"), (1, "2020-06-01", "liverM"),
        (2, "2020-03-01", "liverM"),
        (3, "2020-02-01", "brainM"), (4, "2020-04-01", "brainM"),
    ])
    cohort = pl.DataFrame({"DFCI_MRN": [1, 2, 3, 4, 5], "first_treatment_date": [datetime(2020, 1, 1)] * 5,
                           "tt_death": [1000.0] * 5})
    out, events, summary = gen._add_metastatic_events(cohort, anchor="treatment", primary_brain_mrns={3})
    out = out.sort("DFCI_MRN")

    assert set(events) == {"boneM", "liverM", "brainM"}
    # patient 1 is out of every metastasis endpoint, including liver, where their met came later
    for event in events:
        assert out.filter(pl.col("DFCI_MRN") == 1)[event].item() is None
        assert out.filter(pl.col("DFCI_MRN") == 1)[f"tt_{event}"].item() is None
    assert out["liverM"].to_list() == [None, 1.0, 0.0, 0.0, 0.0]
    assert out["brainM"].to_list() == [None, 0.0, None, 1.0, 0.0]
    assert out["tt_death"].to_list() == [1000.0] * 5            # overall survival is untouched

    rows = {r["event"]: r for r in summary.iter_rows(named=True)}
    assert rows["liverM"]["n_excluded_prior"] == 1 and rows["liverM"]["n_excluded_primary_brain"] == 0
    assert rows["brainM"]["n_excluded_primary_brain"] == 1
    assert rows["brainM"]["n_at_risk"] == 3 and rows["brainM"]["n_events"] == 1


def test_primary_brain_rule_matches_the_cox_filter(tmp_path, monkeypatch):
    path = tmp_path / "cancer_type_df.csv.gz"
    pl.DataFrame({"DFCI_MRN": [1, 2, 3, 4], "CANCER_TYPE_BRAIN": [1.0, 0.0, None, float("nan")]}).write_csv(
        path, compression="gzip")
    monkeypatch.setattr(gen, "FEATURE_PATH", str(tmp_path))
    assert gen._primary_brain_mrns("treatment") == {1}
