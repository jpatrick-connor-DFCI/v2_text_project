"""Small reference calculations for the high-throughput pipeline paths."""
import io
from pathlib import Path
import warnings

import numpy as np
import polars as pl
import pytest
import zstandard as zstd
from sklearn.metrics import silhouette_score

from figures.prep.figure4 import _silhouette_1d
from pipelines.preprocessing.generate_embedding_prediction_datasets import _map_events_to_columns
from pipelines.training import completion, cox_runner, build_slurm_manifests as manifests
from shared.embedding_store import mapped_embeddings
from survival.cox_models.engine import _score, _make_surv_array
from survival.cox_models.scoring import SplitScorer
from survival.decay import DecayPool
from survival.preprocessing import generate_survival_embedding_df, map_incident_time_to_event


@pytest.mark.parametrize("events", [[0, 1, 0, 1, 1], [0]*5, [0, 0, 0, 0, 1]])
@pytest.mark.parametrize("grid", [[2.], [0., 1., 2., 3., 4.], [3., 8.], [10.]])
def test_split_scoring_matches_library(events, grid):
    validation = _make_surv_array(events, [1, 2, 2, 3, 5])
    times = np.array(grid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for limit in [3, 10]:
            train = _make_surv_array([1, 0, 1, 0], [1, 2, 3, limit])
            scorer = SplitScorer(train, validation, times)
            for lp in [np.arange(5.), np.zeros(5), np.array([1., 2., 2.+1e-9, 4., 1.]), np.full(5, np.nan)]:
                expected = _score(train, validation, lp, times)[:2]
                np.testing.assert_allclose(scorer.score(lp), expected, atol=1e-14, equal_nan=True)


def test_first_occurrence_scatter_preserves_order_prior_and_censoring():
    patients = pl.DataFrame({"DFCI_MRN": [5, 3, 1, 2, 4, 8], "tt_death": [5, 3, 4, 1, 8, None]})
    rows = pl.DataFrame({"DFCI_MRN": [1, 5, 3, 3, 4, 1, 8, 99, 2, 4, 4],
                         "code": ["a"]*8 + ["b"]*3, "days": [4, 6, 2, 0, -1, 3, 1, 1, 1, None, 7]})
    codes = ["b", "a", "missing"]
    wide, audit = _map_events_to_columns(patients, rows, codes, "code", "days", "test")
    assert audit["event"].to_list() == codes
    for i, code in enumerate(codes):
        time, status, excluded = map_incident_time_to_event(
            rows.filter(pl.col("code") == code), patients, "DFCI_MRN", code, "days")
        assert wide[code].equals(status)
        assert wide["tt_" + code].equals(time)
        assert audit["n_excluded_prior"][i] == excluded


def test_incremental_pool_matches_full_recalculation():
    types = ["Clinician", "Pathology", "Imaging"]
    patients = pl.DataFrame({"DFCI_MRN": [2, 1]})
    notes = pl.DataFrame({"DFCI_MRN": [1, 2, 1, 1, 1, 2, 2],
                          "NOTE_DATETIME": ["2014-01-01"]*3 + ["2015-01-01"]*4,
                          "NOTE_TYPE": [types[i] for i in [0, 1, 2, 2, 0, 1, 2]],
                          "EMBEDDING_INDEX": [5, 4, 0, 3, 6, 1, 2],
                          "day": [90., -1., -1., 89.99, -1., 270., 0.]})
    vectors = np.arange(14, dtype=np.float16).reshape(-1, 2)
    vectors[0, 0] = np.nan
    pool = DecayPool(patients["DFCI_MRN"], notes, vectors, types, 0.1, "day")
    for day in [0, 90, 270, 1800, 10000]:
        pool.advance(day)
        result = pool.frame(pl.Series([True, True]))
        expected = generate_survival_embedding_df(
            notes, patients, vectors, note_types=types, pool_fx=dict.fromkeys(types, "time_decay_mean"),
            decay_param=0.1, note_timing_col="day", max_note_window=day, continuous_window=False)
        np.testing.assert_allclose(result.select(expected.columns).to_numpy(), expected.to_numpy(),
                                   atol=1e-12, equal_nan=True)


def test_streaming_cache_reopens_and_invalidates(tmp_path):
    src = tmp_path / "s.npy.zst"
    for n in [10, 11]:
        buf = io.BytesIO()
        vectors = np.arange(4*n, dtype=np.float16).reshape(n, 4)
        np.save(buf, vectors)
        src.write_bytes(zstd.compress(buf.getvalue()))
        a = mapped_embeddings(src, tmp_path)
        assert not a.flags.writeable
        np.testing.assert_array_equal(a, vectors)
        assert np.array_equal(mapped_embeddings(src, tmp_path), a)


def test_death_reuse_and_stale_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(completion, "SURV_PATH", tmp_path)
    monkeypatch.setattr(completion, "FEATURE_PATH", tmp_path)
    frame = pl.DataFrame(dict(DFCI_MRN=[2, 1], death=[1, 0], tt_death=[5, 6], x=[1, 3]))
    for scheme, fit in [("death_met", True), ("icd3_post", False), ("phecode_post", True)]:
        args = manifests._completion_args(scheme, "treatment")
        paths = cox_runner.output_paths(tmp_path / scheme, tmp_path / scheme, "text")
        df = frame.reverse() if scheme == "phecode_post" else frame
        with completion.model_run(paths, args, "death", "text", df, [], [], ["x"]) as needed:
            assert needed == fit
            if needed:
                for file in paths.values():
                    Path(file).write_text("result")
        assert completion.outputs_exist(paths, args, "death")
        args.alphas = [0.1]
        assert not completion.outputs_exist(paths, args, "death")
        args = manifests._completion_args(scheme, "treatment")
    Path(paths["risk"]).write_text("stale")
    assert not completion.outputs_exist(paths, args, "death")


def test_contended_death_fit_does_not_wait_for_the_other_task(tmp_path, monkeypatch):
    """A second task with the same death design must fit at once, not idle on the lock."""
    import fcntl
    monkeypatch.setattr(completion, "SURV_PATH", tmp_path)
    monkeypatch.setattr(completion, "FEATURE_PATH", tmp_path)
    frame = pl.DataFrame(dict(DFCI_MRN=[2, 1], death=[1, 0], tt_death=[5, 6], x=[1, 3]))
    args = manifests._completion_args("death_met", "treatment")
    first = cox_runner.output_paths(tmp_path / "death_met", tmp_path / "death_met", "text")
    with completion.model_run(first, args, "death", "text", frame, [], [], ["x"]) as needed:
        assert needed
        for file in first.values():
            Path(file).write_text("result")
    (lock_path,) = (tmp_path / "results" / "death_reuse").glob("*.lock")
    cache = lock_path.with_suffix("")
    published = cache.read_text()

    args = manifests._completion_args("icd3_post", "treatment")
    second = cox_runner.output_paths(tmp_path / "icd3_post", tmp_path / "icd3_post", "text")
    with open(lock_path, "a") as other_task:          # another array task mid-fit
        fcntl.flock(other_task, fcntl.LOCK_EX)
        with completion.model_run(second, args, "death", "text", frame, [], [], ["x"]) as needed:
            assert needed                              # fits here instead of reusing or waiting
            for file in second.values():
                Path(file).write_text("result")
    assert completion.outputs_exist(second, args, "death")
    assert cache.read_text() == published              # the lock holder alone publishes the cache


def test_scratch_shortfall_warns_and_still_returns_a_directory(tmp_path, monkeypatch, caplog):
    from survival.cox_models import engine
    monkeypatch.setenv("COX_STORE_DIR", str(tmp_path))
    with caplog.at_level("WARNING", logger=engine.logger.name):
        store = engine._store_dir(1 << 62)             # more than any candidate can hold
    assert Path(store).is_dir() and "exceeds the free space" in caplog.text
    Path(store).rmdir()
    caplog.clear()
    store = engine._store_dir(1)
    assert Path(store).parent == tmp_path and not caplog.text


def test_silhouettes_with_duplicates_and_singletons():
    rng = np.random.default_rng(71)
    for x in [rng.normal(size=31), np.zeros(31), rng.integers(0, 3, size=31)]:
        labels = np.repeat([0, 1, 2], [1, 14, 16])
        assert _silhouette_1d(x, labels) == pytest.approx(silhouette_score(x[:, None], labels), abs=1e-12)


def test_columnar_copy_is_optional_and_invalidates_with_csv(tmp_path):
    from shared.feature_tables import write_features, read_features
    path = tmp_path / "stage.csv.gz"
    frame = pl.DataFrame({"DFCI_MRN": [6, 1, 4], "x": [None, 1., 2.]})
    write_features(frame, path)
    assert read_features(path).equals(pl.read_csv(path))
    assert read_features(path, columns=["DFCI_MRN"]).equals(frame.select("DFCI_MRN"))
    frame.reverse().write_csv(path, compression="gzip")
    assert read_features(path).equals(frame.reverse())


def test_manifest_counts_use_same_brain_exclusion_and_known_types(monkeypatch):
    pred = pl.DataFrame({"DFCI_MRN": np.arange(50), "tt_brainM": np.ones(50),
                         "brainM": np.arange(50) < 3, "tt_death": np.ones(50),
                         "death": np.arange(50) < 4}).with_columns(pl.col("brainM", "death").cast(pl.Float64))
    types = pred.select("DFCI_MRN").slice(1).with_columns((pl.col("DFCI_MRN") == 1).alias("CANCER_TYPE_BRAIN"))
    monkeypatch.setattr(manifests, "load_embedding_prediction_df", lambda *args, **kw: pred)
    monkeypatch.setattr(manifests, "load_cancer_type_df", lambda anchor: (types, ["CANCER_TYPE_BRAIN"]))
    monkeypatch.setattr(manifests, "MIN_NON_EVENTS_FOR_CV", 2)
    rows, eligible, done, small = manifests._rows(["death_met"], "treatment", 2, False, None)
    assert rows == eligible == ["death_met\tdeath"]
    assert (done, small) == (0, 1)


def test_knit_batches_keep_dates_and_vectors_aligned(tmp_path, monkeypatch):
    from datetime import date
    from pipelines.preprocessing import knit_embeddings as knit
    for key in ["EMBEDS_PATH", "META_PATH", "PROC_PATH"]:
        monkeypatch.setattr(knit, key, tmp_path)
    monkeypatch.setattr(knit, "COHORT_FILE", tmp_path / "cohort.parquet")
    pl.DataFrame({"DFCI_MRN": [2, 1], "first_treatment_date": [date(2018, 1, 1)]*2}).write_parquet(knit.COHORT_FILE)
    for i in [1, 0]:
        pl.DataFrame({"DFCI_MRN": [1, 2, 1], "EVENT_DATE": ["2017-11-01", None, "2017-12-01"]}).write_parquet(
            tmp_path / f"clinical_notes_tokenized_batch_{i}_metadata.parquet")
        buf = io.BytesIO()
        np.save(buf, np.arange(6, dtype=np.float32).reshape(3, 2) + 10*i)
        (tmp_path / f"clinical_notes_embeddings_batch_{i}.npy.zst").write_bytes(zstd.compress(buf.getvalue()))
    knit.main()
    meta = pl.read_parquet(tmp_path / "full_clinical_notes_embeddings_metadata.parquet")
    assert meta["EMBEDDING_INDEX"].to_list() == [0, 1, 2, 3]
    assert meta["WITHIN_SUB_BATCH_INDEX"].to_list() == [0, 2, 0, 2]
    path = tmp_path / "full_clinical_notes_embeddings_as_array.npy.zst"
    result = np.load(io.BytesIO(zstd.decompress(path.read_bytes())))
    np.testing.assert_array_equal(result[:, 0], [0, 4, 10, 14])
