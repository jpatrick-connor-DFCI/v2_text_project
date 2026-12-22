"""Resume only matching Cox jobs. Share identical death fits across scheme directories."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil

from config import FEATURE_PATH, SURV_PATH
from schemes import embedding_file, feature_file
from shared.artifacts import identity, atomic_json, read_json
from survival.checkpoint import dataframe_fingerprint
from .slurm_array_utils import adaptive_low_alphas_for


def settings(args, event, model, comparison):
    return dict(version=2, anchor=args.anchor, event=event, model=model, comparison=comparison,
                alphas=args.alphas, low=adaptive_low_alphas_for(args.alphas), l1=args.l1_ratios,
                metric=args.selection_metric, splits=args.n_splits, iterations=args.max_iter, seed=1234)


def sources(args, comparison):
    names = ["cancer_type_df.csv.gz"]
    if comparison:
        names += ["cancer_stage_df.csv.gz", "complete_somatic_data_df.csv.gz",
                  "complete_germline_data_df.csv.gz", "categorical_treatment_data_by_line.csv.gz",
                  "met_burden_df.csv.gz"]
    paths = [Path(SURV_PATH) / embedding_file(args.scheme, args.anchor)]
    paths.extend(Path(FEATURE_PATH) / feature_file(name, args.anchor) for name in names)
    return [identity(p) if p.exists() else None for p in paths]


def marker(paths):
    return paths["test"] + ".done.json"


def valid_files(paths, record):
    try:
        return record.get("outputs") == {key: identity(p) for key, p in paths.items()}
    except OSError:
        return False


def outputs_exist(paths, args, event):
    record = read_json(marker(paths))
    if not record:
        return False
    comparison = hasattr(args, "modality")
    model = Path(paths["test"]).name.removesuffix("_test.csv")
    return (record.get("settings") == settings(args, event, model, comparison)
            and record.get("sources") == sources(args, comparison) and valid_files(paths, record))


@contextmanager
def model_run(paths, args, event, model, df, base, continuous, penalized, pca=None):
    """Yield False on a cache hit. Publish the marker last, after all five atomic files."""
    comparison = hasattr(args, "modality")
    spec = settings(args, event, model, comparison)
    before = sources(args, comparison)
    directory = Path(paths["test"]).parent
    directory.mkdir(parents=True, exist_ok=True)
    lock = cache = None
    key = None
    if event == "death" and not args.overwrite:
        cols = ["DFCI_MRN", event, "tt_death", *base, *continuous, *penalized]
        payload = [spec, base, continuous, penalized, pca, dataframe_fingerprint(df, cols)]
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        cache = Path(SURV_PATH) / "results" / "death_reuse" / key
        cache.parent.mkdir(parents=True, exist_ok=True)
        lock = open(str(cache) + ".lock", "a")
    try:
        if lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # Another task is fitting this design and holds the lock until it has published.
                # Waiting would spend this task's own wall time idle, so fit here without the
                # shared cache; both tasks then write the same results to their own directories.
                print(f"[reuse] {model} death is being fitted elsewhere; fitting independently",
                      flush=True)
                lock.close()
                lock = cache = None
        cached = read_json(cache) if cache else {}
        source = cached.get("paths", {})
        record = read_json(marker(source)) if source.keys() == paths.keys() else {}
        reuse = bool(record and record.get("key") == key and valid_files(source, record))
        Path(marker(paths)).unlink(missing_ok=True)
        if reuse:
            for name, dest in paths.items():
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                if source[name] == dest:
                    continue
                tmp = f"{dest}.tmp.{os.getpid()}"
                shutil.copyfile(source[name], tmp)
                os.replace(tmp, dest)
            print(f"[reuse] identical ordered design and settings for {model} death", flush=True)
        yield not reuse
        if sources(args, comparison) != before:
            raise RuntimeError("Cox inputs changed during fitting")
        atomic_json(marker(paths), dict(settings=spec, sources=before, key=key,
                                       outputs={k: identity(v) for k, v in paths.items()}))
        if cache:
            atomic_json(cache, {"paths": paths})
    finally:
        if lock:
            lock.close()
