"""Validate sweep outputs before allocating GPUs or repeating inference.

As a command it prints one endpoint's state (`complete`, `compare` or `pending`) without
importing torch, so the GPU array task can count finished endpoints before its deadline guard:

    python -m pipelines.note_transformer.completion --root <run root> --inputs-dir <bundle> \
        --scheme S --event E --anchor A --tag T --num-trials N --device cuda --num-threads 8
"""
import argparse
import os
from pathlib import Path

from shared.artifacts import identity, atomic_json, read_json
from schemes import full_cohort_event_dir, full_cohort_risk_dir

CONFIGS = Path(__file__).parent / "configs"


def request(inputs, tag, trials, epochs, device, threads, *, config=CONFIGS / "os_config.json",
            space=CONFIGS / "os_search_space.json", seed=42, landmarks=None):
    return dict(version=1, inputs=str(Path(inputs).resolve()), tag=tag, trials=trials, epochs=epochs,
                device=device, threads=threads, config=read_json(config), space=read_json(space),
                seed=seed, landmarks=landmarks, cache=os.getenv("NT_NOTE_CACHE", "auto"),
                cache_dtype=os.getenv("NT_NOTE_CACHE_DTYPE", "float16"))


def _sources(inputs, root):
    inputs = Path(inputs)
    manifest = read_json(inputs / "prepare_manifest.json")
    files = [inputs / name for name in manifest["expected_files"]]
    store = manifest["signature"].get("notes_store")
    if store:
        directory = Path(store["dir"])
        files.extend(directory / name for name in ("store_manifest.json", "notes.npy", "notes.parquet"))
        if (directory / "history.npy").exists():
            files.extend([directory / "history.npy", directory / "patients.parquet"])
    files.extend(root / "search" / name for name in
                 ("search_manifest.json", "search_summary.json", "best_model.pt"))
    files.extend(root / "test" / name for name in ("test_metrics.json", "test_predictions.csv"))
    return [identity(p) for p in files]


def _comparators(scheme, event, anchor):
    risk = Path(full_cohort_risk_dir(scheme, event, anchor))
    test = Path(full_cohort_event_dir(scheme, event, anchor))
    files = [risk / f"{m}_risk_scores.csv" for m in ("text", "base")]
    files += [test / name for name in ("text_test.csv", "base_test.csv", "text_ipcw_reference.csv.gz")]
    return [identity(p) if p.is_file() else None for p in files]


def record_inference(root, spec):
    root = Path(root)
    summary = read_json(root / "search/search_summary.json")
    if not summary:
        return
    metrics = read_json(root / "test/test_metrics.json")
    search = read_json(root / "search/search_manifest.json")
    if (not metrics.get("data_fingerprint") or metrics["data_fingerprint"] != search["data_fingerprint"]
            or summary["search_fingerprint"] != search["search_fingerprint"]):
        raise ValueError("Inconsistent search and test provenance")
    atomic_json(root / "test/inference.json", dict(request=spec, sources=_sources(spec["inputs"], root),
                search=search["search_fingerprint"], data=metrics["data_fingerprint"]))


def record_comparison(root, scheme, event, anchor):
    root = Path(root)
    marker = root / "test/inference.json"
    if marker.exists():
        atomic_json(root / "test/complete.json", dict(inference=identity(marker),
                    comparison=identity(root / "test/comparison.csv"),
                    comparators=_comparators(scheme, event, anchor), endpoint=[scheme, event, anchor]))


def same_request(recorded, spec) -> bool:
    """Whether a recorded request is the one being asked for.

    The runner records the device it resolved (`cuda` or `cpu`). The planner runs on a login
    node and may only know `auto`, which then matches whichever device the job resolved; an
    explicit device still has to match. The cache settings come from the environment, which
    the launcher exports unchanged to the job (`--export=ALL`), so they are compared as given.
    """
    if not recorded:
        return False
    if spec.get("device") == "auto":
        recorded = {**recorded, "device": "auto"}
    return recorded == spec


def status(root, spec, scheme, event, anchor):
    root = Path(root)
    marker = root / "test/inference.json"
    info = read_json(marker)
    if not same_request(info.get("request"), spec):
        return "pending"
    try:
        signature = read_json(Path(spec["inputs"]) / "prepare_manifest.json")["signature"]
        if (signature.get("scheme", "death_met"), signature.get("event", "death"),
                signature["anchor"]) != (scheme, event, anchor):
            return "pending"
        if info["sources"] != _sources(spec["inputs"], root):
            return "pending"
    except (KeyError, OSError):
        return "pending"
    done = read_json(root / "test/complete.json")
    try:
        if (done.get("endpoint") == [scheme, event, anchor] and done["inference"] == identity(marker)
                and done["comparison"] == identity(root / "test/comparison.csv")
                and done["comparators"] == _comparators(scheme, event, anchor)):
            return "complete"
    except (KeyError, OSError):
        pass
    return "compare"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True, help="the run's output root (<transformer root>/<tag>)")
    p.add_argument("--inputs-dir", required=True)
    p.add_argument("--scheme", required=True)
    p.add_argument("--event", required=True)
    p.add_argument("--anchor", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--num-trials", type=int, required=True)
    p.add_argument("--n-epochs", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-threads", type=int, required=True)
    a = p.parse_args(argv)
    spec = request(a.inputs_dir, a.tag, a.num_trials, a.n_epochs, a.device, a.num_threads)
    print(status(a.root, spec, a.scheme, a.event, a.anchor))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
