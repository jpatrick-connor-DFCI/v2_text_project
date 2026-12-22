"""Shared note store: store-backed bundles, subset loading, digest cache, multi-event prep, bins."""

import json
import os
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pipelines.note_transformer import full_cohort_plan as plan  # noqa: E402
from pipelines.note_transformer import prepare_os_inputs as prep  # noqa: E402
from pipelines.note_transformer import run_os_transformer as runner  # noqa: E402
from pipelines.note_transformer.note_survival_transformer import dataset as ds  # noqa: E402
from tests.test_note_transformer_prepare import N_PATIENTS, NO_CANCER_TYPE_MRN, load_bundle, store  # noqa: E402,F401


def build(store_info, *extra):
    store_dir = str(store_info["tmp"] / "note_store")
    assert prep.main(["--build-notes-store", "--store-schemes", "death_met", "--notes-store", store_dir, *extra]) == 0
    return store_dir


def store_bundle(store_info, store_dir, *extra):
    inputs = str(store_info["tmp"] / "inputs_store")
    assert prep.main(["--inputs-dir", inputs, "--notes-store", store_dir, *extra]) == 0
    return inputs


def load_store_bundle(inputs, store_dir):
    return ds.load_data(
        os.path.join(store_dir, "notes.npy"), os.path.join(store_dir, "notes.parquet"),
        outcomes_path=os.path.join(inputs, "outcomes.csv"), splits_path=os.path.join(inputs, "splits.csv"),
        patients_path=os.path.join(inputs, "patients.csv"), embedding_model_id=prep.EMBEDDING_MODEL_ID,
        notes_subset=True)


# --------------------------------------------------------------------------- store + bundles


def test_store_backed_bundle_matches_standalone_bundle(store):
    store_dir = build(store)
    assert sorted(f for f in os.listdir(store_dir) if not f.endswith(ds.DIGEST_SIDECAR_SUFFIX)) == sorted(prep.STORE_FILES)
    inputs = store_bundle(store, store_dir)
    assert sorted(os.listdir(inputs)) == ["outcomes.csv", "patients.csv", "prepare_manifest.json", "splits.csv"]
    assert prep.main(["--inputs-dir", store["inputs"]]) == 0  # standalone bundle, same endpoint
    a, b = load_bundle(store["inputs"]), load_store_bundle(inputs, store_dir)
    assert a.patient_ids == b.patient_ids and len(a.patient_ids) == N_PATIENTS - 1
    assert a.splits.sort_values("patient_id").reset_index(drop=True).equals(
        b.splits.sort_values("patient_id").reset_index(drop=True))
    assert len(a.notes) == len(b.notes)  # store notes filtered to exactly the cohort's notes
    for pid in a.patient_ids:
        for landmark in (0, 90, 365):
            va, da = a.history(pid, landmark, 128)
            vb, db = b.history(pid, landmark, 128)
            np.testing.assert_array_equal(va, vb)
            # notes.csv round-trips days through text (last-ulp loss); the store's parquet is exact
            np.testing.assert_allclose(da, db, rtol=0, atol=1e-12)
    m_a, m_b = (json.load(open(os.path.join(d, prep.MANIFEST_NAME))) for d in (store["inputs"], inputs))
    for key in ("patients", "events", "notes", "patients_with_notes", "per_split"):
        assert m_a["counts"][key] == m_b["counts"][key], key
    assert m_b["split_check"] == m_a["split_check"]
    assert m_b["endpoint"] == "death_met:death"
    assert "tt_death>0" in m_b["cohort_rule"]
    assert m_b["signature"]["notes_store"]["dir"] == os.path.abspath(store_dir)


def test_store_and_bundle_reruns_skip_and_a_rebuilt_store_invalidates_bundles(store, capsys):
    store_dir = build(store)
    inputs = store_bundle(store, store_dir)
    capsys.readouterr()
    build(store)
    store_bundle(store, store_dir)
    out = capsys.readouterr().out
    assert out.count("[skip]") == 2
    build(store, "--overwrite")  # same content, but the bundle records the store it was built from
    data, _ = runner.load_inputs(inputs, "treatment")  # identical digests: still accepted
    assert len(data.patient_ids) == N_PATIENTS - 1
    with open(os.path.join(store_dir, prep.STORE_MANIFEST_NAME)) as handle:
        m = json.load(handle)
    m["sha256"]["notes.npy"] = "0" * 64
    with open(os.path.join(store_dir, prep.STORE_MANIFEST_NAME), "w") as handle:
        json.dump(m, handle)
    with pytest.raises(ValueError, match="note store changed"):
        runner.load_inputs(inputs, "treatment")
    with pytest.raises(SystemExit, match="cannot be reused"):
        store_bundle(store, store_dir)


def test_cohort_outside_the_store_is_rejected(store):
    store_dir = build(store)
    # cohort=all includes the patient without a cancer type, who is in no text cohort / the store
    with pytest.raises(ValueError, match="not covered by the note store"):
        prep.main(["--inputs-dir", str(store["tmp"] / "all_store"), "--notes-store", store_dir, "--cohort", "all"])
    assert not (store["tmp"] / "all_store").exists()
    assert NO_CANCER_TYPE_MRN


def test_multi_event_prepare_continues_past_a_failing_event(store, monkeypatch, capsys):
    store_dir = build(store)
    monkeypatch.setattr(prep, "notes_store_dir", lambda anchor: store_dir)
    calls = []
    real = prep.build_full_prediction_df
    monkeypatch.setattr(prep, "build_full_prediction_df", lambda *a: calls.append(a) or real(*a))
    rc = prep.main(["--notes-store", "auto", "--events", "nosuch,death"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "[error] death_met:nosuch failed" in out and "failed: nosuch" in out
    assert len(calls) == 1  # prediction df loaded once for both events
    ok = prep.default_inputs_dir("treatment", "text", None, "death_met", "death", store=True)
    assert os.path.exists(os.path.join(ok, prep.MANIFEST_NAME))
    assert ok.endswith(os.path.join("note_transformer", "inputs_store"))


def test_store_backed_search_and_test_end_to_end_with_parallel_workers(store, monkeypatch):
    store_dir = build(store)
    inputs = store_bundle(store, store_dir)
    root = store["tmp"] / "run"
    monkeypatch.setattr(runner, "transformer_root", lambda *args: str(store["tmp"]))
    monkeypatch.setattr(plan, "transformer_root", runner.transformer_root)
    monkeypatch.setattr(plan, "default_inputs_dir", lambda *args, **kwargs: inputs)
    args = ["--inputs-dir", inputs, "--stage", "all", "--num-trials", "2", "--parallel-trials", "2",
            "--n-epochs", "1", "--device", "cpu", "--num-threads", "2", "--resume"]
    args += ["--tag", "run"]
    assert runner.main(args) == 0
    assert (root / "test/complete.json").is_file()
    monkeypatch.setattr(runner, "load_inputs", lambda *args: pytest.fail("unnecessary input load"))
    assert runner.main(args) == 0
    comparison = root / "test/comparison.csv"
    expected = comparison.read_bytes()
    comparison.unlink()
    manifest = store["tmp"] / "tasks.tsv"
    manifest.write_text("death_met\tdeath\n")
    bins = store["tmp"] / "bins.tsv"
    flags = ["bins", "--manifest", str(manifest), "--out", str(bins), "--tag", "run",
             "--device", "cpu", "--num-threads", "2", "--n-epochs", "1", "--death-met-trials", "2"]
    assert plan.main(flags) == 0
    assert comparison.read_bytes() == expected
    assert bins.read_bytes() == b""
    assert plan.main(flags + ["--trials-override", "3"]) == 0
    assert bins.stat().st_size
    (root / "test/test_predictions.csv").touch()
    assert plan.main(flags) == 0
    assert bins.stat().st_size


# --------------------------------------------------------------------------- loader details


def test_digest_sidecar_is_used_and_invalidated_by_mtime(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    first = ds.cached_file_digest(str(path))
    assert first == ds.file_digest(str(path))
    sidecar = json.load(open(str(path) + ds.DIGEST_SIDECAR_SUFFIX))
    sidecar["sha256"] = "cached"
    json.dump(sidecar, open(str(path) + ds.DIGEST_SIDECAR_SUFFIX, "w"))
    assert ds.cached_file_digest(str(path)) == "cached"  # cache hit
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert ds.cached_file_digest(str(path)) == first  # stale sidecar recomputed


def test_notes_subset_rejects_out_of_range_and_duplicate_rows(store):
    store_dir = build(store)
    inputs = store_bundle(store, store_dir)
    meta = pl.read_parquet(os.path.join(store_dir, "notes.parquet"))
    for rows, msg in (([10**6] + meta["embedding_row"].to_list()[1:], "out of range"),
                      ([0] + meta["embedding_row"].to_list()[:-1], "unique")):
        bad = str(store["tmp"] / "bad.parquet")
        meta.with_columns(pl.Series("embedding_row", rows)).write_parquet(bad)
        with pytest.raises(ValueError, match=msg):
            ds.load_data(os.path.join(store_dir, "notes.npy"), bad,
                         outcomes_path=os.path.join(inputs, "outcomes.csv"), notes_subset=True)


def test_standalone_fingerprint_unchanged_by_subset_support(store):
    prep.main(["--inputs-dir", store["inputs"]])
    data = load_bundle(store["inputs"])
    paths = {"embeddings": "notes.npy", "notes": "notes.csv", "outcomes": "outcomes.csv",
             "splits": "splits.csv", "patients": "patients.csv"}
    expected = ds.digest({"schema": 1, "files": {k: ds.file_digest(os.path.join(store["inputs"], v))
                                                 for k, v in paths.items()},
                          "embedding_model_id": prep.EMBEDDING_MODEL_ID})
    assert data.fingerprint == expected
    assert not any(f.endswith(ds.DIGEST_SIDECAR_SUFFIX) for f in os.listdir(store["inputs"]))


# --------------------------------------------------------------------------- planning


def test_select_endpoints_keeps_death_mets_and_icd3_only():
    rows = [["death_met", "death"], ["death_met", "vte"], ["death_met", "lungM"], ["icd3", "C34"],
            ["icd4", "C34.1"], ["phecode", "411"], ["icd3", "C34"]]
    assert plan.select_endpoints(rows) == [("death_met", "death"), ("death_met", "lungM"), ("icd3_post", "C34")]
    extra = [["icd3", "death"], ["icd3", "vte"], ["icd3", "IMO"]]
    assert plan.select_endpoints(rows + extra)[-1] == ("icd3_post", "C34")
    assert plan.select_endpoints(rows + extra, include_non_codes=True)[-3:] == [
        ("icd3_post", "death"), ("icd3_post", "vte"), ("icd3_post", "IMO")]


def test_pack_bins_respects_cap_and_isolates_oversize_items():
    items = [{"scheme": "s", "event": str(i), "est_min": m} for i, m in enumerate([700, 300, 200, 200, 100, 50, 30])]
    bins = plan.pack_bins(items, 420)
    loads = [sum(i["est_min"] for i in b) for b in bins]
    assert any(len(b) == 1 and b[0]["est_min"] == 700 for b in bins)
    assert all(load <= 420 for b, load in zip(bins, loads) if b[0]["est_min"] <= 420)
    assert sorted(i["event"] for b in bins for i in b) == sorted(str(i) for i in range(7))
    for b in bins:
        assert [i["est_min"] for i in b] == sorted((i["est_min"] for i in b), reverse=True)


def test_cost_model_matches_the_measured_runs():
    a = plan._parse_args(["bins"])
    assert a.parallel_speedup == a.parallel_trials
    # icd3_post:Z85 profiling run (sped-up trainer): ~6.5k train events, ~11.5 s per shared epoch;
    # 10 trials = 3 rounds x 22 epochs plus startup and test -> roughly 20-35 min.
    assert 20 < plan.estimate_minutes(6_500, 10, a) < 35
    # the estimate grows with events and trials (overall survival, 20 trials: about an hour)
    assert 45 < plan.estimate_minutes(11_200, 20, a) < 90


def test_bins_command_writes_tasks_from_prepared_manifests(tmp_path, monkeypatch, capsys):
    events = {("death_met", "death"): 11_200, ("icd3_post", "C34"): 900, ("icd3_post", "C50"): 400}
    for (scheme, event), n in events.items():
        d = tmp_path / scheme / event
        d.mkdir(parents=True)
        (d / prep.MANIFEST_NAME).write_text(json.dumps({"counts": {"per_split": {
            "train": {"events": n}, "val": {"events": n // 4}}}}))
    monkeypatch.setattr(plan, "default_inputs_dir", lambda anchor, cohort, mp, scheme, event, store: str(tmp_path / scheme / event))
    monkeypatch.setattr(plan, "transformer_root", lambda anchor, scheme, event: f"/root/{scheme}/{event}")
    manifest = tmp_path / "tasks.tsv"
    manifest.write_text("death_met\tdeath\nicd3_post\tC34\nicd3_post\tC50\nicd3_post\tUNPREPARED\n")
    out = tmp_path / "bins.tsv"
    # A 40-min cap puts death (~53 min) over it; the two small codes share a task.
    assert plan.main(["bins", "--manifest", str(manifest), "--out", str(out), "--cap-min", "40"]) == 0
    rows = [line.split("\t") for line in out.read_text().splitlines()]
    assert {(r[1], r[2]) for r in rows} == set(events)
    trials = {r[2]: int(r[3]) for r in rows}
    assert trials == {"death": 20, "C34": 10, "C50": 10}
    death_task = next(r[0] for r in rows if r[2] == "death")
    assert sum(r[0] == death_task for r in rows) == 1  # over the cap: alone in its task
    assert "UNPREPARED" in capsys.readouterr().out


# --------------------------------------------------------------------------- restart checks


def _prepared(tmp_path, monkeypatch, events):
    for (scheme, event), n in events.items():
        d = tmp_path / scheme / event
        d.mkdir(parents=True)
        (d / prep.MANIFEST_NAME).write_text(json.dumps({"counts": {"per_split": {
            "train": {"events": n}, "val": {"events": n // 4}}}}))
    monkeypatch.setattr(plan, "default_inputs_dir",
                        lambda anchor, cohort, mp, scheme, event, store: str(tmp_path / scheme / event))
    monkeypatch.setattr(plan, "transformer_root", lambda anchor, scheme, event: f"/root/{scheme}/{event}")
    manifest = tmp_path / "tasks.tsv"
    manifest.write_text("".join(f"{scheme}\t{event}\n" for scheme, event in events))
    return manifest


def test_failed_comparison_rebuild_is_reported_and_the_rest_is_still_planned(tmp_path, monkeypatch, capsys):
    manifest = _prepared(tmp_path, monkeypatch, {("icd3_post", "C34"): 900, ("icd3_post", "C50"): 400,
                                                 ("icd3_post", "C61"): 300})
    states = {"C34": "compare", "C50": "pending", "C61": "compare"}
    monkeypatch.setattr(plan.completion, "status", lambda root, spec, scheme, event, anchor: states[event])
    rebuilt = []

    def rebuild(root, inputs_dir, scheme, event, anchor):
        if event == "C34":
            raise FileNotFoundError("text_ipcw_reference.csv.gz")
        rebuilt.append(event)

    monkeypatch.setattr(runner, "rebuild_comparison", rebuild)
    out = tmp_path / "bins.tsv"
    assert plan.main(["bins", "--manifest", str(manifest), "--out", str(out)]) == 0
    # Only the untrained endpoint is GPU work; the broken rebuild stops nothing else.
    assert [line.split("\t")[2] for line in out.read_text().splitlines()] == ["C50"]
    assert rebuilt == ["C61"]
    printed = capsys.readouterr().out
    assert "icd3_post:C34 (comparison rebuild failed: FileNotFoundError" in printed


def test_dry_run_does_not_count_comparison_rebuilds_as_gpu_work(tmp_path, monkeypatch, capsys):
    manifest = _prepared(tmp_path, monkeypatch, {("icd3_post", "C34"): 900, ("icd3_post", "C50"): 400})
    monkeypatch.setattr(plan.completion, "status",
                        lambda root, spec, scheme, event, anchor: "compare" if event == "C34" else "pending")
    monkeypatch.setattr(runner, "rebuild_comparison", lambda *args: pytest.fail("a dry run changes nothing"))
    out = tmp_path / "bins.tsv"
    assert plan.main(["bins", "--manifest", str(manifest), "--out", str(out), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "[bins] 1 endpoints in 1 array tasks" in printed
    assert "1 finished endpoint(s) need only their comparison table rebuilt" in printed
    assert not out.exists()


def test_auto_device_matches_the_resolved_one_and_an_explicit_device_must_agree(tmp_path):
    completion = plan.completion
    recorded = completion.request(tmp_path, "run", 10, None, "cuda", 8)      # what the GPU job wrote
    assert completion.same_request(recorded, completion.request(tmp_path, "run", 10, None, "auto", 8))
    assert completion.same_request(recorded, completion.request(tmp_path, "run", 10, None, "cuda", 8))
    assert not completion.same_request(recorded, completion.request(tmp_path, "run", 10, None, "cpu", 8))
    assert not completion.same_request(recorded, completion.request(tmp_path, "run", 11, None, "auto", 8))
    assert not completion.same_request(None, recorded) and not completion.same_request({}, recorded)


def test_gpu_task_counts_finished_endpoints_and_never_defers_them(tmp_path):
    """Finished rows are 'already done'; a rebuild-only row runs even past the deadline."""
    bins = tmp_path / "bins.tsv"
    bins.write_text("".join(f"0\ticd3_post\t{event}\t10\t600\t{tmp_path}/in\t{tmp_path}/root\n"
                            for event in ("TRAIN", "DONE", "REBUILD", "LATE")))
    fake = tmp_path / "python"
    fake.write_text("""#!/bin/bash
[[ "$1" == "-c" ]] && exit 0
event=$(echo "$*" | sed -E 's/.*--event ([A-Z]+).*/\\1/')
if [[ "$2" == "pipelines.note_transformer.completion" ]]; then
  case "$event" in DONE) echo complete ;; REBUILD) echo compare ;; *) echo pending ;; esac
  exit 0
fi
echo "$event" >> "$PROJECT_ROOT/ran"
""")
    fake.chmod(0o755)
    env = dict(os.environ, PROJECT_ROOT=str(tmp_path), BINS=str(bins), PYTHON_BIN=str(fake), DEVICE="cpu",
               SLURM_ARRAY_TASK_ID="0", TIME_LIMIT_MIN="20", SAFETY_MIN="15", PATH=os.environ["PATH"])
    script = os.path.join(REPO_ROOT, "slurm", "array_note_transformer_run.sh")
    log = subprocess.run(["bash", script], env=env, check=True, capture_output=True, text=True).stdout
    # TRAIN starts (the first pending endpoint always does); LATE's 600 min no longer fits.
    assert (tmp_path / "ran").read_text().split() == ["TRAIN", "REBUILD"]
    assert "[skip] icd3_post:DONE already complete" in log
    assert "2 finished, 1 already done, 0 failed, 1 deferred" in log
    assert "deferred (re-run the launcher to pick them up): icd3_post:LATE" in log


def test_completion_command_reports_an_untrained_endpoint_as_pending(tmp_path, capsys):
    assert plan.completion.main(["--root", str(tmp_path / "run"), "--inputs-dir", str(tmp_path),
                                 "--scheme", "death_met", "--event", "death", "--anchor", "treatment",
                                 "--tag", "run", "--num-trials", "2", "--num-threads", "2"]) == 0
    assert capsys.readouterr().out.strip() == "pending"

