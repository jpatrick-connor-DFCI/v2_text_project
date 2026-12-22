"""Prepare the note-level inputs for the note-survival transformer.

The endpoint defaults to overall survival (``--scheme death_met --event death``); any
``<scheme>:<event>`` with a ``tt_<event>`` column works, e.g. ``death_met:brainM`` or ``vte:vte``.

Maps the repo's note store and the scheme's survival cohort onto the transformer
package's five-file contract (see ``pipelines/note_transformer/docs/DATA_FORMAT.md``):

    notes.npy, notes.csv, outcomes.csv, splits.csv, [patients.csv], prepare_manifest.json

Cohorts
-------
text  Replays the Cox text-model cohort (embedding prediction df joined to the cancer-type
      df, ``tt_<event> > 0``, finite features) in Cox row order, so the 20% test split can be
      reproduced exactly (``train_test_split(test_size=0.2, stratify=event, random_state=1234)``)
      and verified against ``full_cohort/<event>/text_ipcw_reference.csv.gz``.
all   Every ``<scheme>_surv_df`` patient with a valid ``tt_<event>``; uses its own split.

Note availability
-----------------
``days_from_index`` is fractional elapsed days computed from the raw ``NOTE_DATETIME`` and the
anchor date (``FIRST_TREATMENT_START_DT`` or ``SEQUENCING_DT``) in microseconds, never from the
integer ``NOTE_TIME_REL_*`` columns (those truncate post-landmark hours into the landmark day).
The anchor columns are date-only, so same-day notes with any time of day land at a positive
fractional offset; no within-day availability claim is made.

Usage (from the repo root):

    python -m pipelines.note_transformer.prepare_os_inputs --anchor treatment
    python -m pipelines.note_transformer.prepare_os_inputs --max-patients 300   # smoke set
    python -m pipelines.note_transformer.prepare_os_inputs --scheme death_met --event brainM

Shared note store (many endpoints)
----------------------------------
A standalone bundle copies its cohort's note vectors (~21 GB for overall survival). For the
full-cohort sweep (death/mets + every ICD-3 event) the vectors are written once per anchor:

    python -m pipelines.note_transformer.prepare_os_inputs --build-notes-store
    python -m pipelines.note_transformer.prepare_os_inputs --notes-store auto \
        --scheme icd3_post --events C34,C50,...

``--build-notes-store`` writes ``<results>/note_transformer_store/anchor_<anchor>/`` (notes.npy,
notes.parquet, patients.parquet, store_manifest.json) for the union of the ``--store-schemes``
text cohorts. ``--notes-store`` bundles then hold only outcomes/splits/patients and the manifest,
and live in ``inputs_store/`` next to (never replacing) a standalone ``inputs/`` bundle.

"""

import argparse
import json
import traceback
import os
import shutil
import sys
import time

import numpy as np
import polars as pl
from shared.embedding_store import mapped_embeddings
from sklearn.model_selection import train_test_split

from anchors import ANCHORS, DEFAULT_ANCHOR, age_col
from config import NOTES_PATH, SURV_PATH
from schemes import SCHEMES, embedding_file, full_cohort_event_dir, scheme_results_dir
from pipelines.training.slurm_array_utils import (
    build_full_prediction_df,
    filter_event_rows,
    load_cancer_type_df,
    _feature_file,
)

DEFAULT_SCHEME = "death_met"
DEFAULT_EVENT = "death"
# Back-compat aliases for the default (overall survival) endpoint.
SCHEME = DEFAULT_SCHEME
EVENT = DEFAULT_EVENT
TT_COL = f"tt_{DEFAULT_EVENT}"
SCHEMA_VERSION = 1
COX_TEST_FRAC = 0.2
COX_TEST_SEED = 1234
NOTE_TYPES = ["Clinician", "Imaging", "Pathology"]
EMBEDDING_MODEL_ID = "Simonlee711/Clinical_ModernBERT"
MICROSECONDS_PER_DAY = 86_400_000_000.0
TIMESTAMP_POLICY = "fractional_days_from_raw_timestamps_v1"
ANCHOR_RAW_COL = {"treatment": "FIRST_TREATMENT_START_DT", "sequencing": "SEQUENCING_DT"}
NOTES_META_FILE = "full_clinical_notes_embeddings_metadata.parquet"
NOTES_ARRAY_FILE = "full_clinical_notes_embeddings_as_array.npy.zst"
MANIFEST_NAME = "prepare_manifest.json"
BASE_FILES = ["notes.npy", "notes.csv", "outcomes.csv", "splits.csv", MANIFEST_NAME]
STORE_BASE_FILES = ["outcomes.csv", "splits.csv", MANIFEST_NAME]
STORE_MANIFEST_NAME = "store_manifest.json"
STORE_FILES = ["history.npy", "notes.npy", "notes.parquet", "patients.parquet", STORE_MANIFEST_NAME]
STORE_SCHEMA_VERSION = 2
DEFAULT_STORE_SCHEMES = ("death_met", "icd3_post")


# --------------------------------------------------------------------------- paths


def _suffixed_surv_file(anchor: str, scheme: str = DEFAULT_SCHEME) -> str:
    return os.path.basename(embedding_file(scheme, anchor)).replace(
        "_embedding_prediction_df", "_surv_df"
    )


def surv_path(anchor: str, scheme: str = DEFAULT_SCHEME) -> str:
    return os.path.join(SURV_PATH, _suffixed_surv_file(anchor, scheme))


def notes_meta_path() -> str:
    return os.path.join(NOTES_PATH, NOTES_META_FILE)


def notes_array_path() -> str:
    return os.path.join(NOTES_PATH, NOTES_ARRAY_FILE)


def ipcw_reference_path(anchor: str, scheme: str = DEFAULT_SCHEME, event: str = DEFAULT_EVENT) -> str:
    return os.path.join(full_cohort_event_dir(scheme, event, anchor), "text_ipcw_reference.csv.gz")


def transformer_root(anchor: str, scheme: str = DEFAULT_SCHEME, event: str = DEFAULT_EVENT) -> str:
    """``<scheme results>/note_transformer`` for overall survival, ``note_transformer_<event>`` otherwise."""
    name = "note_transformer" if event == DEFAULT_EVENT else f"note_transformer_{event}"
    return os.path.join(scheme_results_dir(scheme, anchor), name)


def default_inputs_dir(
    anchor: str,
    cohort: str,
    max_patients: int | None,
    scheme: str = DEFAULT_SCHEME,
    event: str = DEFAULT_EVENT,
    store: bool = False,
) -> str:
    name = "inputs" if cohort == "text" else "inputs_all"
    if max_patients:
        name = f"inputs_smoke{max_patients}" if cohort == "text" else f"inputs_all_smoke{max_patients}"
    if store:  # store-backed bundles never share a directory with standalone ones
        name = name.replace("inputs", "inputs_store", 1)
    return os.path.join(transformer_root(anchor, scheme, event), name)


def notes_store_dir(anchor: str) -> str:
    """Shared note store for ``anchor``: one copy of the note vectors for every endpoint."""
    return os.path.join(SURV_PATH, "results", "note_transformer_store", f"anchor_{anchor}")


# --------------------------------------------------------------------------- cohorts


def _standardize(df: pl.DataFrame, event: str, static_cols: list[str]) -> pl.DataFrame:
    """Cohort frame with generic ``event`` / ``time`` columns, whatever the endpoint."""
    return df.select(
        "DFCI_MRN",
        pl.col(event).alias("event"),
        pl.col(f"tt_{event}").alias("time"),
        *static_cols,
    )


def build_cox_text_cohort(
    anchor: str, scheme: str = DEFAULT_SCHEME, event: str = DEFAULT_EVENT, prediction=None
) -> tuple[pl.DataFrame, list[str]]:
    """Replay the Cox text-model cohort in Cox row order.

    Mirrors ``pipelines/training/run_full_cohort_event.py``: build the prediction df,
    keep valid ``tt_<event>`` rows, drop constant columns, then require all features finite.
    Returns ``(cohort, static_columns)`` with ``DFCI_MRN, event, time`` plus the static
    covariates that survived the constant-column filter. ``prediction`` is an optional cached
    ``build_full_prediction_df(scheme, anchor)`` result (multi-event preparation).
    """
    full_df, type_cols, embed_cols, _ = prediction or build_full_prediction_df(scheme, anchor)
    from pipelines.training.run_full_cohort_event import prepare_event_frame
    df, base_vars, type_cols, _ = prepare_event_frame(
        full_df, event, anchor, type_cols, embed_cols, f"{scheme}:{event}")
    static_cols = base_vars + type_cols
    return _standardize(df, event, static_cols), static_cols


def build_all_cohort(
    anchor: str, scheme: str = DEFAULT_SCHEME, event: str = DEFAULT_EVENT, prediction=None
) -> tuple[pl.DataFrame, list[str]]:
    """Every ``<scheme>_surv_df`` patient with a valid ``tt_<event>``; cancer types left-joined.

    Cancer types are joined before the event filter so event-specific exclusions that need
    them (brainM drops primary brain cancers) apply here as in the Cox cohort.
    """
    surv = pl.read_parquet(surv_path(anchor, scheme))
    cancer_type_df, type_cols = load_cancer_type_df(anchor)
    df = surv.join(
        cancer_type_df.select(["DFCI_MRN"] + type_cols), on="DFCI_MRN", how="left", maintain_order="left"
    )
    df = filter_event_rows(df, event)
    static_cols = [c for c in ["GENDER", age_col(anchor), *type_cols] if c in df.columns]
    return _standardize(df, event, static_cols), static_cols


def subsample_cohort(cohort: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    """Deterministic event-stratified subsample for smoke runs (cohort order preserved)."""
    if n >= cohort.height:
        return cohort
    idx = np.arange(cohort.height)
    keep, _ = train_test_split(
        idx, train_size=n, stratify=cohort["event"].cast(pl.Int64).to_numpy(), random_state=seed
    )
    return cohort[np.sort(keep)]


def split_patients(cohort: pl.DataFrame, val_frac: float, seed: int) -> dict[str, np.ndarray]:
    """Cox test split first (fixed 20%, seed 1234), then val carved from train+val."""
    idx = np.arange(cohort.height)
    event = cohort["event"].cast(pl.Int64).to_numpy()
    idx_trainval, idx_test = train_test_split(
        idx, test_size=COX_TEST_FRAC, stratify=event, random_state=COX_TEST_SEED
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_frac, stratify=event[idx_trainval], random_state=seed
    )
    return {"train": idx_train, "val": idx_val, "test": idx_test}


def cox_trainval_ids(
    anchor: str, scheme: str = DEFAULT_SCHEME, event: str = DEFAULT_EVENT
) -> set[int] | None:
    """Train+val MRNs recorded by the Cox run (test row ``reference_ids``), or None if absent."""
    path = ipcw_reference_path(anchor, scheme, event)
    if not os.path.exists(path):
        return None
    ref = pl.read_csv(path, infer_schema_length=0)
    row = ref.filter(pl.col("eval_data") == "test")
    if row.height != 1:
        raise ValueError(f"{path}: expected exactly one eval_data=='test' row, found {row.height}")
    return {int(x) for x in json.loads(row["reference_ids"][0])}


def assert_split_matches_cox(
    cohort: pl.DataFrame,
    split_idx: dict[str, np.ndarray],
    anchor: str,
    allow_mismatch: bool,
    scheme: str = DEFAULT_SCHEME,
    event: str = DEFAULT_EVENT,
) -> str:
    """Return the split_check status; raise on a mismatch unless allowed."""
    ref = cox_trainval_ids(anchor, scheme, event)
    if ref is None:
        print(f"[note] {ipcw_reference_path(anchor, scheme, event)} not found; Cox split not verified.")
        return "reference_absent"
    mrns = cohort["DFCI_MRN"].to_numpy()
    ours = {int(m) for m in mrns[np.concatenate([split_idx["train"], split_idx["val"]])]}
    if ours == ref:
        return "matched_cox_ipcw_reference"
    msg = (
        f"Train+val split does not match the Cox IPCW reference: ours={len(ours)}, "
        f"reference={len(ref)}, only_ours={len(ours - ref)}, only_reference={len(ref - ours)}. "
        "The cohort replay or the polars join order has drifted from the Cox run."
    )
    if allow_mismatch:
        print(f"[warn] {msg} (--allow-split-mismatch)")
        return "mismatch_allowed"
    raise ValueError(msg + " Pass --allow-split-mismatch to proceed without the identical-test claim.")


# --------------------------------------------------------------------------- notes


def load_note_metadata(anchor: str, mrns: list[int]) -> tuple[pl.DataFrame, dict]:
    """Note rows for the cohort with fractional ``days_from_index`` (float64)."""
    path = notes_meta_path()
    anchor_raw = ANCHOR_RAW_COL[anchor]
    needed = ["DFCI_MRN", "NOTE_TYPE", "EMBEDDING_INDEX", "NOTE_DATETIME", anchor_raw]
    schema = pl.read_parquet_schema(path)
    missing = [c for c in needed if c not in schema]
    if missing:
        raise ValueError(
            f"{path} is missing raw timestamp/index columns {missing}. Regenerate the note metadata "
            "with pipelines.preprocessing.knit_embeddings; the integer NOTE_TIME_REL_* columns are "
            "deliberately not used as a fallback because they truncate to whole days."
        )
    meta = (
        pl.scan_parquet(path)
        .select(needed)
        .with_columns(pl.col("DFCI_MRN").cast(pl.Int64, strict=False))
        .filter(pl.col("NOTE_TYPE").is_in(NOTE_TYPES) & pl.col("DFCI_MRN").is_in(mrns))
        .collect()
    )
    n_selected = meta.height
    meta = meta.filter(pl.col("NOTE_DATETIME").is_not_null() & pl.col(anchor_raw).is_not_null())
    n_dropped = n_selected - meta.height
    if n_dropped:
        print(f"[note] dropped {n_dropped:,}/{n_selected:,} cohort notes with a missing timestamp")
    meta = meta.with_columns(
        (
            (pl.col("NOTE_DATETIME").cast(pl.Datetime("us")) - pl.col(anchor_raw).cast(pl.Datetime("us")))
            .dt.total_microseconds()
            .cast(pl.Float64)
            / MICROSECONDS_PER_DAY
        ).alias("days_from_index")
    ).sort("EMBEDDING_INDEX")
    if meta["EMBEDDING_INDEX"].n_unique() != meta.height:
        raise ValueError("Duplicate EMBEDDING_INDEX values in the note metadata")
    return meta.select(["DFCI_MRN", "EMBEDDING_INDEX", "days_from_index"]), {
        "dropped_missing_timestamp": int(n_dropped)
    }


def load_zst_npy_readonly(path: str) -> np.ndarray:
    return mapped_embeddings(path, SURV_PATH)


def write_cohort_embeddings(src: np.ndarray, source_rows: np.ndarray, out_path: str, chunk_rows: int) -> None:
    """Chunked float32 copy of the selected rows into ``out_path`` (atomic via os.replace)."""
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    n = len(source_rows)
    if n == 0:
        raise ValueError("No notes selected for the cohort; nothing to write")
    if int(source_rows.max()) >= src.shape[0] or int(source_rows.min()) < 0:
        raise ValueError(
            f"EMBEDDING_INDEX out of range for the embedding array ({src.shape[0]:,} rows)"
        )
    tmp = out_path + ".partial"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, src.shape[1]))
    for start in range(0, n, chunk_rows):
        block = src[source_rows[start : start + chunk_rows]].astype(np.float32)
        if not np.isfinite(block).all():
            del out
            os.remove(tmp)
            raise ValueError("Non-finite values in the selected note embeddings")
        out[start : start + len(block)] = block
    out.flush()
    del out
    os.replace(tmp, out_path)


def note_table(notes: pl.DataFrame) -> pl.DataFrame:
    """Package note metadata; ``embedding_row`` is the row in the notes.npy written alongside."""
    return notes.select(
        pl.col("DFCI_MRN").cast(pl.Int64).cast(pl.String).alias("patient_id"),
        pl.col("EMBEDDING_INDEX").cast(pl.Int64).cast(pl.String).alias("note_id"),
        pl.col("days_from_index").cast(pl.Float64),
        pl.int_range(pl.len(), dtype=pl.Int64).alias("embedding_row"),
        pl.lit(EMBEDDING_MODEL_ID).alias("embedding_model_id"),
    )


def write_tables(
    out_dir: str,
    cohort: pl.DataFrame,
    split_idx: dict[str, np.ndarray],
    notes: pl.DataFrame | None,
    static_cols: list[str],
    static: bool,
) -> None:
    pid = pl.col("DFCI_MRN").cast(pl.Int64).cast(pl.String).alias("patient_id")
    if notes is not None:  # None: store-backed bundle, notes live in the shared store
        note_table(notes).write_csv(os.path.join(out_dir, "notes.csv"))
    cohort.select(
        pid, pl.col("time").cast(pl.Float64), pl.col("event").cast(pl.Int64)
    ).write_csv(os.path.join(out_dir, "outcomes.csv"))
    labels = np.empty(cohort.height, dtype=object)
    for name, idx in split_idx.items():
        labels[idx] = name
    cohort.select(pid).with_columns(pl.Series("split", labels.tolist(), dtype=pl.String)).write_csv(
        os.path.join(out_dir, "splits.csv")
    )
    if static:
        cohort.select(pid, *[pl.col(c).cast(pl.Float64) for c in static_cols]).write_csv(
            os.path.join(out_dir, "patients.csv")
        )


# --------------------------------------------------------------------------- signature / manifest


def _file_sig(path: str | None) -> dict | None:
    if path is None or not os.path.exists(path):
        return None
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def preparation_signature(args, anchor: str) -> dict:
    """Everything that changes the data semantics (chunk size deliberately excluded)."""
    scheme, event = args.scheme, args.event
    sources = {
        "notes_metadata": _file_sig(notes_meta_path()),
        "notes_array": _file_sig(notes_array_path()),
        "surv_df": _file_sig(surv_path(anchor, scheme)),
        "cancer_type_df": _file_sig(_feature_file("cancer_type_df.csv.gz", anchor)),
        "ipcw_reference": _file_sig(ipcw_reference_path(anchor, scheme, event)),
    }
    if args.cohort == "text":
        sources["embedding_prediction_df"] = _file_sig(os.path.join(SURV_PATH, embedding_file(scheme, anchor)))
    sig = {
        "schema_version": SCHEMA_VERSION,
        "anchor": anchor,
        "cohort": args.cohort,
        "static": bool(args.static),
        "val_frac": args.val_frac,
        "val_seed": args.seed,
        "test_frac": COX_TEST_FRAC,
        "test_seed": COX_TEST_SEED,
        "max_patients": args.max_patients,
        "allow_split_mismatch": bool(args.allow_split_mismatch),
        "timestamp_policy": TIMESTAMP_POLICY,
        "note_types": NOTE_TYPES,
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "sources": sources,
    }
    # The endpoint is recorded only when it is not the default (overall survival), so OS bundles
    # prepared before --scheme/--event existed still validate and can be resumed.
    if (scheme, event) != (DEFAULT_SCHEME, DEFAULT_EVENT):
        sig["scheme"], sig["event"] = scheme, event
    return json.loads(json.dumps(sig))


def expected_files(static: bool, store: bool = False) -> list[str]:
    return sorted((STORE_BASE_FILES if store else BASE_FILES) + (["patients.csv"] if static else []))


def _diff(old, new, prefix=""):
    diffs = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            diffs += _diff(old.get(key), new.get(key), f"{prefix}{key}.")
    elif old != new:
        diffs.append(f"{prefix[:-1]}: {old!r} -> {new!r}")
    return diffs


def validate_existing_inputs(inputs_dir: str, signature: dict) -> list[str]:
    """Return the reasons the existing bundle cannot be reused (empty list = reuse)."""
    if not os.path.isdir(inputs_dir):
        return ["inputs directory does not exist"]
    manifest_path = os.path.join(inputs_dir, MANIFEST_NAME)
    if not os.path.exists(manifest_path):
        return [f"{MANIFEST_NAME} missing"]
    try:
        with open(manifest_path) as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{MANIFEST_NAME} unreadable: {exc}"]
    problems = _diff(manifest.get("signature"), signature, "signature.")
    want = expected_files(signature["static"], "notes_store" in signature)
    have = sorted(f for f in os.listdir(inputs_dir))
    if have != want:
        problems.append(f"file set {have} != expected {want}")
    return problems


def write_manifest(
    out_dir: str,
    signature: dict,
    cohort: pl.DataFrame,
    split_idx: dict[str, np.ndarray],
    notes: pl.DataFrame,
    note_counts: dict,
    static_cols: list[str],
    split_check: str,
) -> dict:
    scheme = signature.get("scheme", DEFAULT_SCHEME)
    event = signature.get("event", DEFAULT_EVENT)
    indexed = "offset" in notes.columns
    n_notes = int(notes["notes"].sum()) if indexed else notes.height
    days = None if indexed else notes["days_from_index"]
    per_split = {}
    statuses = cohort["event"].cast(pl.Int64).to_numpy()
    for name, idx in split_idx.items():
        per_split[name] = {"patients": int(len(idx)), "events": int(statuses[idx].sum())}
    patients_with_notes = int((notes["notes"] > 0).sum()) if indexed else notes["DFCI_MRN"].n_unique()
    manifest = {
        "signature": signature,
        "expected_files": expected_files(signature["static"], "notes_store" in signature),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "counts": {
            "patients": cohort.height,
            "events": int(statuses.sum()),
            "patients_with_notes": int(patients_with_notes),
            "patients_without_notes": int(cohort.height - patients_with_notes),
            "notes": n_notes,
            "notes_exactly_at_anchor": int(notes["notes_exactly_at_anchor"].sum()) if indexed else int((days == 0).sum()),
            "notes_within_first_day_after_anchor": int(notes["notes_within_first_day_after_anchor"].sum()) if indexed else int(((days > 0) & (days < 1)).sum()),
            "notes_after_anchor": int(notes["notes_after_anchor"].sum()) if indexed else int((days > 0).sum()),
            "notes_before_anchor": int(notes["notes_before_anchor"].sum()) if indexed else int((days < 0).sum()),
            **note_counts,
            "per_split": per_split,
        },
        "static": {"enabled": signature["static"], "columns": static_cols if signature["static"] else []},
        "timestamp_policy": {
            "policy": TIMESTAMP_POLICY,
            "derivation": "(NOTE_DATETIME - anchor date) in microseconds / 86_400_000_000, float64",
            "inclusive_cutoff": "a note is available at landmark L iff days_from_index <= L",
            "caveat": "anchor dates are date-only; same-day notes with any time of day fall at a "
            "positive fractional offset and are excluded at landmark 0",
        },
        "split_check": split_check,
        "endpoint": f"{scheme}:{event}",
        "cohort_rule": (
            f"Cox text-model cohort replay (embedding prediction df + cancer types, "
            f"tt_{event}>0, finite features)"
            if signature["cohort"] == "text"
            else f"all {scheme}_surv_df patients with valid tt_{event}"
        ),
        "embedding_model_id": EMBEDDING_MODEL_ID,
    }
    with open(os.path.join(out_dir, MANIFEST_NAME), "w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest


# --------------------------------------------------------------------------- orchestration


def _swap_in(staging: str, target: str) -> None:
    """Replace ``target`` with ``staging``, restoring the old bundle if the swap fails."""
    backup = None
    if os.path.exists(target):
        backup = f"{target}.backup-{os.getpid()}"
        os.rename(target, backup)
    try:
        os.rename(staging, target)
    except OSError:
        if backup is not None:
            os.rename(backup, target)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)


# --------------------------------------------------------------------------- shared note store


def store_signature(anchor: str, store_schemes: list[str]) -> dict:
    sources = {
        "notes_metadata": _file_sig(notes_meta_path()),
        "notes_array": _file_sig(notes_array_path()),
        "cancer_type_df": _file_sig(_feature_file("cancer_type_df.csv.gz", anchor)),
        "embedding_prediction_df": {
            scheme: _file_sig(os.path.join(SURV_PATH, embedding_file(scheme, anchor))) for scheme in store_schemes
        },
    }
    return json.loads(json.dumps({
        "store_schema_version": STORE_SCHEMA_VERSION,
        "anchor": anchor,
        "store_schemes": list(store_schemes),
        "cohort_rule": "union of the schemes' embedding-prediction-df x cancer-type patients (Cox text cohorts)",
        "timestamp_policy": TIMESTAMP_POLICY,
        "note_types": NOTE_TYPES,
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "sources": sources,
    }))


def read_store_manifest(store_dir: str) -> dict:
    path = os.path.join(store_dir, STORE_MANIFEST_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Build the store first: "
            "python -m pipelines.note_transformer.prepare_os_inputs --build-notes-store"
        )
    with open(path) as handle:
        return json.load(handle)


def store_identity(store_dir: str) -> dict:
    """What a store-backed bundle records about its store; a rebuilt store invalidates the bundle."""
    manifest = read_store_manifest(store_dir)
    return {
        "dir": os.path.abspath(store_dir),
        "anchor": manifest["signature"]["anchor"],
        "notes_sha256": manifest["sha256"]["notes.npy"],
        "metadata_sha256": manifest["sha256"]["notes.parquet"],
    }


def store_problems(store_dir: str, signature: dict) -> list[str]:
    """Reasons the existing store cannot be reused (empty list = reuse)."""
    if not os.path.isdir(store_dir):
        return ["store directory does not exist"]
    try:
        manifest = read_store_manifest(store_dir)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{STORE_MANIFEST_NAME} unreadable: {exc}"]
    files = STORE_FILES
    if manifest.get("signature", {}).get("store_schema_version") == 1:
        # Existing stores still support the metadata scan fallback.
        signature = dict(signature, store_schema_version=1)
        files = [f for f in STORE_FILES if f != "history.npy"]
    problems = _diff(manifest.get("signature"), signature, "signature.")
    missing = [f for f in files if not os.path.exists(os.path.join(store_dir, f))]
    if missing:
        problems.append(f"missing files {missing}")
    return problems


def build_notes_store(anchor: str, store_schemes: list[str], store_dir: str, chunk_rows: int, overwrite: bool) -> int:
    from pipelines.note_transformer.note_survival_transformer.dataset import file_digest, write_digest_sidecar

    store_dir = os.path.abspath(store_dir)
    signature = store_signature(anchor, store_schemes)
    if os.path.exists(store_dir) and not overwrite:
        problems = store_problems(store_dir, signature)
        if not problems:
            print(f"[skip] Note store already built and up to date: {store_dir}")
            return 0
        raise SystemExit(
            f"[error] {store_dir} exists but cannot be reused:\n  - " + "\n  - ".join(problems)
            + "\nPass --overwrite to rebuild it (every store-backed bundle must then be re-prepared)."
        )
    t0 = time.time()
    staging = f"{store_dir}.staging-{os.getpid()}"
    if os.path.exists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    try:
        mrns: set[int] = set()
        types = load_cancer_type_df(anchor)[0].select("DFCI_MRN")
        for scheme in store_schemes:
            patients = pl.read_parquet(os.path.join(SURV_PATH, embedding_file(scheme, anchor)),
                                       columns=["DFCI_MRN"])
            ids = patients.join(types, on="DFCI_MRN", how="semi")["DFCI_MRN"].cast(
                pl.Int64, strict=False).drop_nulls().to_list()
            print(f"[store] {scheme}: {len(set(ids)):,} patients")
            mrns.update(ids)
        mrn_list = sorted(mrns)
        notes, note_counts = load_note_metadata(anchor, mrn_list)
        print(f"[store] {notes.height:,} notes for {notes['DFCI_MRN'].n_unique():,} of {len(mrn_list):,} patients")
        src = load_zst_npy_readonly(notes_array_path())
        npy = os.path.join(staging, "notes.npy")
        write_cohort_embeddings(src, notes["EMBEDDING_INDEX"].to_numpy(), npy, chunk_rows)  # checks finiteness
        dim = int(src.shape[1])
        del src
        meta = os.path.join(staging, "notes.parquet")
        table = note_table(notes)
        if not table.height or not table["days_from_index"].is_finite().all():
            raise ValueError("Expected nonempty, finite note histories")
        table.write_parquet(meta)
        # Keep indices into the original vectors. Match the package's lexical note-ID tie break.
        ordered = table.sort(["patient_id", "days_from_index", "note_id"])
        history = np.lib.format.open_memmap(os.path.join(staging, "history.npy"), mode="w+",
                                           shape=(len(ordered),), dtype=[("day", "<f8"), ("row", "<i8")])
        history["day"] = ordered["days_from_index"].to_numpy()
        history["row"] = ordered["embedding_row"].to_numpy()
        history.flush()
        del history
        day = pl.col("days_from_index")
        counts = ordered.with_row_index("offset").group_by("patient_id").agg(
            pl.col("offset").first(), pl.len().alias("notes"),
            (day == 0).sum().alias("notes_exactly_at_anchor"),
            ((day > 0) & (day < 1)).sum().alias("notes_within_first_day_after_anchor"),
            (day > 0).sum().alias("notes_after_anchor"), (day < 0).sum().alias("notes_before_anchor"),
        ).rename({"patient_id": "DFCI_MRN"}).with_columns(pl.col("DFCI_MRN").cast(pl.Int64))
        pl.DataFrame({"DFCI_MRN": mrn_list}, schema={"DFCI_MRN": pl.Int64}).join(
            counts, on="DFCI_MRN", how="left", validate="1:1").fill_null(0).write_parquet(
                os.path.join(staging, "patients.parquet"))
        sha = {name: file_digest(os.path.join(staging, name)) for name in STORE_FILES
               if name != STORE_MANIFEST_NAME}
        manifest = {
            "signature": signature,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "counts": {
                "patients": len(mrn_list),
                "patients_with_notes": int(notes["DFCI_MRN"].n_unique()),
                "notes": notes.height,
                "embedding_dim": dim,
                **note_counts,
            },
            "sha256": sha,
        }
        with open(os.path.join(staging, STORE_MANIFEST_NAME), "w") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        _swap_in(staging, store_dir)
        # Sidecars are written after the swap: rename keeps mtime, but write them against the
        # final paths so the (size, mtime_ns) key is read where loaders will look.
        write_digest_sidecar(os.path.join(store_dir, "notes.npy"), sha["notes.npy"], finite_checked=True)
        for name in ("notes.parquet", "patients.parquet", "history.npy"):
            write_digest_sidecar(os.path.join(store_dir, name), sha[name])
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"[done] Built note store {store_dir} in {time.time() - t0:.0f}s")
    return 0


def store_notes_for_cohort(store_dir: str, cohort: pl.DataFrame) -> pl.DataFrame:
    """The cohort's rows of the store metadata, as ``DFCI_MRN, days_from_index`` (manifest counts)."""
    index = pl.read_parquet(os.path.join(store_dir, "patients.parquet"))
    covered = index["DFCI_MRN"]
    mrns = cohort["DFCI_MRN"].cast(pl.Int64)
    missing = mrns.filter(~mrns.is_in(covered.implode()))
    if missing.len():
        raise ValueError(
            f"{missing.len():,} cohort patients are not covered by the note store {store_dir} "
            f"(e.g. {missing.head(5).to_list()}); rebuild it with --store-schemes including this scheme"
        )
    if "offset" in index.columns:
        return index.filter(pl.col("DFCI_MRN").is_in(mrns.implode()))
    keep = mrns.cast(pl.String).implode()
    return (
        pl.scan_parquet(os.path.join(store_dir, "notes.parquet"))
        .filter(pl.col("patient_id").is_in(keep))
        .select(pl.col("patient_id").cast(pl.Int64).alias("DFCI_MRN"), "days_from_index")
        .collect()
    )


# --------------------------------------------------------------------------- orchestration (CLI)


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scheme", default=DEFAULT_SCHEME, choices=sorted(SCHEMES))
    p.add_argument("--event", default=DEFAULT_EVENT, help="event column; time column is tt_<event>")
    p.add_argument("--events", default=None,
                   help="comma-separated events of --scheme, prepared in one process (prediction df "
                        "loaded once); a failed event is reported and the rest continue")
    p.add_argument("--anchor", default=DEFAULT_ANCHOR, choices=sorted(ANCHORS))
    p.add_argument("--cohort", default="text", choices=["text", "all"])
    p.add_argument("--static", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=1234, help="seed for the train/val carve")
    p.add_argument("--inputs-dir", default=None)
    p.add_argument("--max-patients", type=int, default=None, help="smoke subset (skips the Cox split check)")
    p.add_argument("--chunk-rows", type=int, default=65536)
    p.add_argument("--allow-split-mismatch", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--build-notes-store", action="store_true",
                   help="build the shared note store for --anchor and exit")
    p.add_argument("--store-schemes", default=",".join(DEFAULT_STORE_SCHEMES),
                   help="schemes whose text cohorts the store covers (with --build-notes-store)")
    p.add_argument("--notes-store", default=None,
                   help="prepare a store-backed bundle reading notes from this store ('auto' = the "
                        "anchor's default store); default inputs dir becomes inputs_store/")
    args = p.parse_args(argv)
    if args.chunk_rows < 1:
        p.error("--chunk-rows must be positive")
    if not 0.0 < args.val_frac < 1.0:
        p.error("--val-frac must be in (0, 1)")
    if args.max_patients is not None and args.max_patients < 20:
        p.error("--max-patients must be at least 20")
    args.store_schemes = [s.strip() for s in args.store_schemes.split(",") if s.strip()]
    unknown = [s for s in args.store_schemes if s not in SCHEMES]
    if unknown:
        p.error(f"unknown --store-schemes {unknown}")
    if args.events is not None:
        args.event_list = [e.strip() for e in args.events.split(",") if e.strip()]
        if not args.event_list:
            p.error("--events is empty")
        if len(args.event_list) > 1 and args.inputs_dir:
            p.error("--inputs-dir cannot be combined with several --events")
    else:
        args.event_list = [args.event]
    if args.notes_store == "auto":
        args.notes_store = notes_store_dir(args.anchor)
    return args


def _validate_bundle(out_dir: str, static: bool, cohort: str, store_dir: str | None = None) -> None:
    from pipelines.note_transformer.note_survival_transformer.dataset import load_data

    load_data(
        os.path.join(store_dir or out_dir, "notes.npy"),
        os.path.join(store_dir, "notes.parquet") if store_dir else os.path.join(out_dir, "notes.csv"),
        outcomes_path=os.path.join(out_dir, "outcomes.csv"),
        splits_path=os.path.join(out_dir, "splits.csv"),
        patients_path=os.path.join(out_dir, "patients.csv") if static else None,
        embedding_model_id=EMBEDDING_MODEL_ID,
        notes_subset=store_dir is not None,
    )


def prepare_endpoint(args, event: str, prediction_cache: dict) -> str:
    """Prepare (or skip) one endpoint's bundle. Returns the split_check status or 'skipped'."""
    args = argparse.Namespace(**{**vars(args), "event": event})
    anchor = args.anchor
    store_dir = os.path.abspath(args.notes_store) if args.notes_store else None
    inputs_dir = os.path.abspath(args.inputs_dir or default_inputs_dir(
        anchor, args.cohort, args.max_patients, args.scheme, event, store=store_dir is not None
    ))
    signature = preparation_signature(args, anchor)
    if store_dir is not None:
        identity = store_identity(store_dir)
        if identity["anchor"] != anchor:
            raise ValueError(f"note store {store_dir} was built for anchor {identity['anchor']!r}, not {anchor!r}")
        signature["notes_store"] = identity

    if os.path.exists(inputs_dir) and not args.overwrite:
        problems = validate_existing_inputs(inputs_dir, signature)
        if not problems:
            print(f"[skip] Inputs already prepared and up to date: {inputs_dir}")
            return "skipped"
        raise SystemExit(
            f"[error] {inputs_dir} exists but cannot be reused:\n  - "
            + "\n  - ".join(problems)
            + "\nPass --overwrite to rebuild it, or use a different --inputs-dir."
        )

    t0 = time.time()
    staging = f"{inputs_dir}.staging-{os.getpid()}"
    if os.path.exists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    try:
        prediction = None
        if args.cohort == "text":
            if args.scheme not in prediction_cache:
                prediction_cache[args.scheme] = build_full_prediction_df(args.scheme, anchor)
            prediction = prediction_cache[args.scheme]
        builder = build_cox_text_cohort if args.cohort == "text" else build_all_cohort
        cohort, static_cols = builder(anchor, args.scheme, event, prediction)
        print(
            f"[prepare] endpoint={args.scheme}:{event} cohort={args.cohort} anchor={anchor}: "
            f"{cohort.height:,} patients, {int(cohort['event'].sum()):,} events"
        )
        smoke = args.max_patients is not None
        if smoke:
            cohort = subsample_cohort(cohort, args.max_patients, args.seed)
            print(f"[prepare] smoke subset: {cohort.height:,} patients")
        split_idx = split_patients(cohort, args.val_frac, args.seed)
        if smoke:
            split_check = "skipped_smoke"
        elif args.cohort == "all":
            split_check = "not_applicable_all_cohort"
        else:
            split_check = assert_split_matches_cox(
                cohort, split_idx, anchor, args.allow_split_mismatch, args.scheme, event
            )

        if store_dir is not None:
            notes, note_counts = store_notes_for_cohort(store_dir, cohort), {}
            print(f"[prepare] loaded store metadata for {cohort.height:,} patients")
            write_tables(staging, cohort, split_idx, None, static_cols, args.static)
        else:
            notes, note_counts = load_note_metadata(anchor, cohort["DFCI_MRN"].cast(pl.Int64).to_list())
            print(f"[prepare] {notes.height:,} notes for {notes['DFCI_MRN'].n_unique():,} patients")
            src = load_zst_npy_readonly(notes_array_path())
            write_cohort_embeddings(
                src, notes["EMBEDDING_INDEX"].to_numpy(), os.path.join(staging, "notes.npy"), args.chunk_rows
            )
            del src
            write_tables(staging, cohort, split_idx, notes, static_cols, args.static)
        write_manifest(staging, signature, cohort, split_idx, notes, note_counts, static_cols, split_check)
        _validate_bundle(staging, args.static, args.cohort, store_dir)
        _swap_in(staging, inputs_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"[done] Prepared {inputs_dir} in {time.time() - t0:.0f}s (split_check={split_check})")
    return split_check


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.build_notes_store:
        store_dir = args.notes_store or notes_store_dir(args.anchor)
        return build_notes_store(args.anchor, args.store_schemes, store_dir, args.chunk_rows, args.overwrite)
    if len(args.event_list) == 1:
        prepare_endpoint(args, args.event_list[0], {})
        return 0
    cache: dict = {}
    failed = []
    for i, event in enumerate(args.event_list, 1):
        print(f"[events] {i}/{len(args.event_list)} {args.scheme}:{event}", flush=True)
        try:
            prepare_endpoint(args, event, cache)
        except (Exception, SystemExit) as exc:  # one bad event must not stop the batch
            failed.append(event)
            print(f"[error] {args.scheme}:{event} failed: {exc}", flush=True)
            if not isinstance(exc, SystemExit):
                traceback.print_exc()
    print(f"[events] {len(args.event_list) - len(failed)}/{len(args.event_list)} prepared or up to date")
    if failed:
        print(f"[events] failed: {','.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
