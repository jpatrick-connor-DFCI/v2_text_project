"""The local note-transformer preparation: store first, then one process per scheme group."""
import pytest

from pipelines.note_transformer import prepare_all


def test_scheme_groups_keep_manifest_order():
    rows = [("death_met", "death"), ("death_met", "brainM"), ("icd3_post", "I26"), ("death_met", "lungM")]
    assert prepare_all.scheme_groups(rows) == [
        ("death_met", ["death", "brainM"]), ("icd3_post", ["I26"]), ("death_met", ["lungM"])]
    with pytest.raises(SystemExit):
        prepare_all.scheme_groups([("death_met",)])


def test_store_then_groups_and_failures_are_reported(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "tasks.tsv"
    manifest.write_text("death_met\tdeath\ndeath_met\tbrainM\nicd3_post\tI26\n")
    calls = []
    monkeypatch.setattr(prepare_all, "_run", lambda cmd: calls.append(cmd) or (1 if "icd3_post" in cmd else 0))
    assert prepare_all.main(["--manifest", str(manifest)]) == 1
    assert "--build-notes-store" in calls[0]
    assert calls[1][calls[1].index("--events") + 1] == "death,brainM"
    assert "--notes-store" in calls[1] and "icd3_post" in calls[2]
    assert "icd3_post" in capsys.readouterr().out.splitlines()[-1]


def test_a_failed_store_stops_before_any_bundle(tmp_path, monkeypatch):
    manifest = tmp_path / "tasks.tsv"
    manifest.write_text("death_met\tdeath\n")
    calls = []
    monkeypatch.setattr(prepare_all, "_run", lambda cmd: calls.append(cmd) or 1)
    with pytest.raises(SystemExit):
        prepare_all.main(["--manifest", str(manifest)])
    assert len(calls) == 1


def test_missing_endpoint_list_points_to_the_manifests_stage(tmp_path):
    with pytest.raises(SystemExit, match="manifests"):
        prepare_all.main(["--manifest", str(tmp_path / "missing.tsv"), "--skip-store"])
