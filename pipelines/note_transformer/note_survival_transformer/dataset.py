"""Validated file contracts and landmark histories, independent of outcomes."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
import torch


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# Local adaptation (clinical_text_embedding_project): a shared note store is loaded by every
# endpoint and every parallel search worker, so its SHA-256 (and the finiteness of the
# embeddings) is cached in a ``<file>.sha256.json`` sidecar keyed on (size, mtime_ns). A file
# rewritten in place keeps a stale sidecar only if both size and mtime_ns are unchanged.
DIGEST_SIDECAR_SUFFIX = ".sha256.json"


def _stat_key(path):
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def read_digest_sidecar(path):
    """The cached sidecar for ``path`` if it still matches the file's size and mtime, else None."""
    try:
        with open(str(path) + DIGEST_SIDECAR_SUFFIX) as stream:
            cached = json.load(stream)
    except (OSError, ValueError):
        return None
    if not isinstance(cached, dict) or cached.get("stat") != _stat_key(path) or "sha256" not in cached:
        return None
    return cached


def write_digest_sidecar(path, sha256, finite_checked=False):
    """Atomically record ``sha256`` (and a passed finiteness check) for ``path``."""
    record = {"stat": _stat_key(path), "sha256": sha256, "finite_checked": bool(finite_checked)}
    tmp = f"{path}{DIGEST_SIDECAR_SUFFIX}.tmp-{os.getpid()}"
    with open(tmp, "w") as stream:
        json.dump(record, stream)
    os.replace(tmp, str(path) + DIGEST_SIDECAR_SUFFIX)
    return record


def cached_file_digest(path, finite_checked=False):
    """``file_digest`` with the sidecar cache; recomputes (and rewrites) a stale sidecar."""
    cached = read_digest_sidecar(path)
    if cached is not None:
        return cached["sha256"]
    before = _stat_key(path)
    value = file_digest(path)
    if _stat_key(path) == before:  # do not cache a digest of a file that changed mid-read
        try:
            write_digest_sidecar(path, value, finite_checked)
        except OSError:
            pass  # read-only location: still correct, just not cached
    return value


def _read_table(path, required):
    if str(path).endswith(".parquet"):
        frame = pd.read_parquet(path)
        for name in ("patient_id", "note_id"):
            if name in frame:
                frame[name] = frame[name].astype("string")
    else:
        frame = pd.read_csv(path, dtype={"patient_id": "string", "note_id": "string"})
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    for name in ("patient_id", "note_id"):
        if name in frame:
            invalid = frame[name].isna() | frame[name].str.strip().eq("")
            if invalid.any() or frame[name].str.strip().ne(frame[name]).any():
                raise ValueError(f"{path}: {name} must contain nonempty, unpadded strings")
            frame[name] = frame[name].astype(str)
    return frame


def _numeric(series, name, allow_missing=False):
    values = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64)
    if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
        raise ValueError(f"{name} must be finite")
    return values


def _binary(series, name):
    values = pd.to_numeric(series.astype(str).str.lower().replace(
        {"true": "1", "false": "0"}), errors="raise").to_numpy(dtype=float)
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} must contain only 0/1")
    return values.astype(np.int64)


@dataclass
class StaticTransform:
    columns: list
    medians: list
    means: list
    scales: list

    @classmethod
    def fit(cls, patients, train_ids):
        columns = [c for c in patients.columns if c != "patient_id"] if patients is not None else []
        if not columns:
            return cls([], [], [], [])
        indexed = patients.set_index("patient_id").reindex(train_ids)
        train = np.column_stack([_numeric(indexed[c], c, True) for c in columns])
        medians = np.array([np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.
                            for x in train.T])
        filled = np.where(np.isnan(train), medians, train)
        means = filled.mean(axis=0)
        scales = filled.std(axis=0)
        scales[scales < 1e-8] = 1.
        return cls(columns, medians.tolist(), means.tolist(), scales.tolist())

    @property
    def output_dim(self):
        return 2 * len(self.columns)  # standardized values plus per-feature missingness

    def transform(self, patients, patient_ids):
        if not self.columns:
            return {p: np.empty(0, dtype=np.float32) for p in patient_ids}
        if patients is None or set(patients.columns) != {"patient_id", *self.columns}:
            raise ValueError("patients.csv must match the checkpoint's static columns exactly")
        indexed = patients.set_index("patient_id").reindex(patient_ids)
        raw = np.column_stack([_numeric(indexed[c], c, True) for c in self.columns])
        missing = np.isnan(raw)
        filled = np.where(missing, np.asarray(self.medians), raw)
        scaled = (filled - np.asarray(self.means)) / np.asarray(self.scales)
        result = np.concatenate([scaled, missing.astype(float)], axis=1).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Static preprocessing produced nonfinite float32 values")
        return dict(zip(patient_ids, result))

    def to_dict(self):
        return {"columns": self.columns, "medians": self.medians,
                "means": self.means, "scales": self.scales}


class NoteData:
    """Memory-mapped vectors and deterministic per-patient metadata indices."""

    def __init__(self, embeddings, notes, patient_ids, outcomes=None, splits=None,
                 patients=None, fingerprint="", embedding_model_id="unspecified", indexed=None):
        self.embeddings = embeddings
        self._notes = None if indexed else notes.sort_values(["patient_id", "days_from_index", "note_id"],
                                     kind="mergesort").reset_index(drop=True)
        self.patient_ids = sorted(patient_ids)
        self.outcomes = outcomes.set_index("patient_id") if outcomes is not None else None
        self.splits = splits
        self.patients = patients
        self.fingerprint = fingerprint
        self.embedding_model_id = embedding_model_id
        self.input_dim = embeddings.shape[1]
        self.cache_hits = self.cache_requests = 0
        self._histories = {}
        if indexed:
            self._metadata_path, history, offsets = indexed
            for patient, offset, n in offsets:
                if n and patient in patient_ids:
                    part = history[offset:offset+n]
                    self._histories[patient] = part["day"], part["row"]
            return
        for patient, frame in self.notes.groupby("patient_id", sort=False):
            self._histories[patient] = (frame["days_from_index"].to_numpy(dtype=np.float64),
                                        frame["embedding_row"].to_numpy(dtype=np.int64))

    @property
    def notes(self):
        # Only analysis needs IDs and full metadata. Training uses the mapped histories.
        if self._notes is None:
            frame = _read_table(self._metadata_path, ["patient_id", "note_id"])
            self._notes = frame[frame.patient_id.isin(self.patient_ids)].sort_values(
                ["patient_id", "days_from_index", "note_id"], kind="mergesort").reset_index(drop=True)
        return self._notes

    def split_ids(self, split):
        if self.splits is None:
            raise ValueError("This operation requires patient-level splits")
        return sorted(self.splits.loc[self.splits["split"] == split, "patient_id"].tolist())

    def history(self, patient_id, landmark, max_notes):
        days, rows = self._histories.get(patient_id, (np.empty(0), np.empty(0, dtype=int)))
        end = np.searchsorted(days, landmark, side="right")
        start = max(0, end - max_notes)  # cutoff FIRST, then most recent history
        kept_days = days[start:end].copy()
        vectors = np.array(self.embeddings[rows[start:end]], dtype=np.float32, copy=True)
        return vectors, kept_days

    # ---- local adaptation: fast batch assembly ------------------------------------------------
    # The original assembled every batch from the memory-mapped notes.npy on the CPU and rebuilt
    # the static covariates from the full patients table per call. ``static_rows`` caches the
    # (per-patient, deterministic) static transform once; ``enable_note_cache`` copies the note
    # vectors this endpoint can ever use onto the training device, so a batch is one gather.
    # Both give the same tensors as the original path (float16 storage, if chosen, rounds the
    # note vectors to half precision; float32 storage is exact).

    def _positions(self, patient_ids):
        if getattr(self, "_position_index", None) is None:
            self._position_index = pd.Index(self.patient_ids)
        return self._position_index.get_indexer(list(patient_ids))

    def static_rows(self, static_transform, patient_ids):
        if not static_transform.output_dim:
            return None
        key = json.dumps(static_transform.to_dict(), sort_keys=True)
        cache = getattr(self, "_static_cache", None)
        if cache is None or cache[0] != key:
            rows = static_transform.transform(self.patients, self.patient_ids)
            cache = (key, np.stack([rows[p] for p in self.patient_ids]))
            self._static_cache = cache
        positions = self._positions(patient_ids)
        if (positions < 0).any():  # not in this population: original per-call path
            rows = static_transform.transform(self.patients, list(patient_ids))
            return np.stack([rows[p] for p in patient_ids])
        return cache[1][positions]

    def enable_note_cache(self, device, landmarks, max_notes_cap, dtype=torch.float16, max_bytes=None):
        """Copy every note any (landmark, max_notes <= cap) history can use onto ``device``.

        Concatenate the union of reachable windows, omitting gaps between disjoint windows.
        Each landmark still ends with exactly the same suffix of up to max_notes_cap notes.
        """
        landmarks = tuple(sorted(float(x) for x in landmarks))
        key = (str(device), landmarks, int(max_notes_cap), str(dtype))
        current = getattr(self, "_note_cache", None)
        if (current is not None and current["key"] == key
                and (max_bytes is None or current["summary"]["gib"] * 2**30 <= max_bytes)):
            return current["summary"]
        self._note_cache = None
        n_patients, n_landmarks = len(self.patient_ids), len(landmarks)
        ends = np.zeros((n_landmarks, n_patients), dtype=np.int64)
        offsets = np.zeros(n_patients, dtype=np.int64)
        pieces = []
        total = 0
        for i, patient in enumerate(self.patient_ids):
            offsets[i] = total
            if patient not in self._histories:
                continue
            days, source = self._histories[patient]
            previous = 0
            for j, end in enumerate(np.searchsorted(days, landmarks, side="right")):
                start = max(previous, int(end) - max_notes_cap)
                if end > start:
                    pieces.append((days[start:end], source[start:end]))
                    total += int(end) - start
                ends[j, i] = total - offsets[i]
                previous = int(end)
        itemsize = torch.empty((), dtype=dtype).element_size()
        need = (total + 1) * (self.input_dim * itemsize + 8) + ends.nbytes + offsets.nbytes
        if max_bytes is not None and need > max_bytes:
            self.note_cache_skipped = f"needs {need / 2**30:.1f} GiB > budget {max_bytes / 2**30:.1f} GiB"
            return None
        rows = np.concatenate([p[1] for p in pieces]) if pieces else np.empty(0, dtype=np.int64)
        note_days = np.concatenate([p[0] for p in pieces]) if pieces else np.empty(0)
        del pieces
        # Row 0 of the device table is a zero vector for padding; note k lives at k + 1.
        table = torch.zeros(total + 1, self.input_dim, dtype=dtype, device=device)
        chunk = 1 << 17
        for a in range(0, total, chunk):
            part = rows[a:a + chunk]
            order = np.argsort(part, kind="stable")
            block = np.empty((len(part), self.input_dim), dtype=np.float32)
            block[order] = self.embeddings[part[order]]  # sorted reads from the memory map
            tensor = torch.from_numpy(block)
            if dtype != torch.float32:
                cast = tensor.to(dtype)
                if not torch.isfinite(cast).all():  # half-precision overflow: keep exact values
                    del table
                    return self.enable_note_cache(device, landmarks, max_notes_cap, torch.float32, max_bytes)
                tensor = cast
            table[a + 1:a + 1 + len(part)] = tensor.to(device)
        summary = {"device": str(device), "notes": total, "dtype": str(dtype).replace("torch.", ""),
                   "gib": need / 2**30, "landmarks": list(landmarks), "max_notes_cap": int(max_notes_cap)}
        self._note_cache = {"key": key, "summary": summary, "table": table, "ends": ends,
                            "offsets": offsets, "days": torch.as_tensor(np.concatenate([[0.], note_days]),
                                                                        device=device),
                            "landmarks": np.asarray(landmarks), "cap": int(max_notes_cap),
                            "device": torch.device(device)}
        self.note_cache_skipped = None
        return summary

    def disable_note_cache(self):
        self._note_cache = None

    def _cached_notes(self, patient_ids, landmarks, max_notes, device):
        """Fast path of ``batch``; None when the cache cannot serve this request."""
        cache = getattr(self, "_note_cache", None)
        if cache is None or max_notes > cache["cap"] or torch.device(device) != cache["device"]:
            return None
        positions = self._positions(patient_ids)
        if (positions < 0).any():
            return None
        k = np.searchsorted(cache["landmarks"], landmarks)
        k = np.minimum(k, len(cache["landmarks"]) - 1)
        if not np.array_equal(cache["landmarks"][k], landmarks):
            return None
        end = cache["ends"][k, positions]
        start = np.maximum(0, end - max_notes)
        counts = end - start
        length = max(1, int(counts.max()) if len(counts) else 0)
        steps = np.arange(length)
        mask = steps[None, :] < counts[:, None]
        index = np.where(mask, cache["offsets"][positions][:, None] + start[:, None] + steps[None, :] + 1, 0)
        index_t = torch.as_tensor(index, device=device)
        x = cache["table"][index_t].to(torch.float32)
        days = cache["days"][index_t]  # padding row 0 holds day 0, matching the original zeros
        return x, days, torch.as_tensor(mask, device=device), counts.tolist()

    def batch(self, patient_ids, landmark, config, static_transform, device="cpu"):
        """``landmark`` is a scalar or one landmark per patient (local adaptation)."""
        patient_ids = list(patient_ids)
        per_row = np.broadcast_to(np.asarray(landmark, dtype=np.float64), (len(patient_ids),)).copy()
        cached = self._cached_notes(patient_ids, per_row, config.max_notes, device)
        self.cache_requests += len(patient_ids)
        if cached is not None:
            self.cache_hits += len(patient_ids)
            x_t, days_t, mask_t, counts = cached
        else:
            histories = [self.history(p, lm, config.max_notes) for p, lm in zip(patient_ids, per_row)]
            length = max(1, max((len(days) for _, days in histories), default=0))
            x = np.zeros((len(patient_ids), length, self.input_dim), dtype=np.float32)
            # float64 raw timestamps avoid collapsing fractional cutoff boundaries.
            days = np.zeros((len(patient_ids), length), dtype=np.float64)
            mask = np.zeros((len(patient_ids), length), dtype=bool)
            counts = []
            for row, (vectors, timestamps) in enumerate(histories):
                n = len(timestamps)
                x[row, :n] = vectors
                days[row, :n] = timestamps
                mask[row, :n] = True
                counts.append(n)
            x_t, days_t, mask_t = (torch.as_tensor(x, device=device), torch.as_tensor(days, device=device),
                                   torch.as_tensor(mask, device=device))
        static_array = self.static_rows(static_transform, patient_ids)
        return {"x_notes": x_t, "days": days_t,
                "landmark": torch.as_tensor(per_row, dtype=torch.float64, device=device),
                "attention_mask": mask_t,
                "static_covariates": torch.as_tensor(static_array, device=device) if static_array is not None else None}, counts


def _history_index(meta, vectors, model_id):
    """Only use an index built with, and bound to, this exact store."""
    root = Path(meta).parent
    manifest = root / "store_manifest.json"
    if (Path(meta).name != "notes.parquet" or Path(vectors) != root / "notes.npy"
            or not manifest.is_file()):
        return None
    record = json.loads(manifest.read_text())
    sig = record["signature"]
    if sig.get("store_schema_version") != 2:
        return None
    if sig["timestamp_policy"] != "fractional_days_from_raw_timestamps_v1":
        raise ValueError("Unsupported history timestamp policy")
    if model_id not in ("unspecified", sig["embedding_model_id"]):
        raise ValueError("Embedding metadata disagrees with --embedding_model_id")
    for name in ("notes.parquet", "history.npy", "patients.parquet", "notes.npy"):
        if cached_file_digest(root / name) != record["sha256"][name]:
            raise ValueError(f"Shared store changed: {name}")
    table = pd.read_parquet(root / "patients.parquet", columns=["DFCI_MRN", "offset", "notes"])
    table["DFCI_MRN"] = table["DFCI_MRN"].astype(str)
    history = np.load(root / "history.npy", mmap_mode="r", allow_pickle=False)
    return (meta, history, table.itertuples(index=False, name=None)), sig["embedding_model_id"]


def load_data(note_embeddings_path, note_metadata_path, outcomes_path=None,
              splits_path=None, patients_path=None, patient_ids_path=None,
              embedding_model_id="unspecified", notes_subset=False):
    """Load and validate the five-file contract.

    ``notes_subset=True`` (local adaptation) reads a shared note store: ``notes.npy`` and the note
    metadata may cover more patients than this endpoint's outcomes. Notes are filtered to the
    outcome patients, ``embedding_row`` must be unique and in range rather than a permutation of
    every row, and the large files' digests are cached in sidecars (see ``cached_file_digest``).
    """
    if notes_subset and not outcomes_path:
        raise ValueError("notes_subset requires outcomes_path (it defines the patient population)")
    paths = {"embeddings": note_embeddings_path, "notes": note_metadata_path}
    index = _history_index(note_metadata_path, note_embeddings_path, embedding_model_id) if notes_subset else None
    indexed = None
    if index:
        indexed, embedding_model_id = index
        notes = None
    else:
        notes = _read_table(note_metadata_path, ["patient_id", "note_id", "days_from_index", "embedding_row"])
        if "embedding_model_id" in notes:
            encoder_ids = notes["embedding_model_id"].dropna().astype(str).unique()
            if notes["embedding_model_id"].isna().any() or len(encoder_ids) != 1:
                raise ValueError("Note vectors must use one common embedding model/version")
            if embedding_model_id not in ("unspecified", encoder_ids[0]):
                raise ValueError("Embedding metadata disagrees with --embedding_model_id")
            embedding_model_id = encoder_ids[0]
        if notes.duplicated(["patient_id", "note_id"]).any():
            raise ValueError("Duplicate patient/note IDs")
        notes["days_from_index"] = _numeric(notes["days_from_index"], "days_from_index")
        rows = _numeric(notes["embedding_row"], "embedding_row")
        if not np.equal(rows, np.floor(rows)).all():
            raise ValueError("embedding_row must be an integer")
    embeddings = np.load(note_embeddings_path, mmap_mode="r", allow_pickle=False)
    if embeddings.dtype != np.float32 or embeddings.ndim != 2 or embeddings.shape[1] < 1:
        raise ValueError("notes.npy must be float32 [N_notes, D] with D > 0")
    if indexed:
        if len(indexed[1]) != len(embeddings):
            raise ValueError("Shared note index length mismatch")
    elif notes_subset:
        if len(rows) and (rows.min() < 0 or rows.max() >= embeddings.shape[0]):
            raise ValueError("embedding_row out of range for notes.npy")
        if len(np.unique(rows)) != len(rows):
            raise ValueError("embedding_row values must be unique")
    elif len(notes) != embeddings.shape[0] or set(rows) != set(range(len(notes))):
        raise ValueError("embedding_row must be a permutation of all notes.npy rows")
    if not indexed:
        notes["embedding_row"] = rows.astype(np.int64)
    cached = read_digest_sidecar(note_embeddings_path) if notes_subset else None
    if cached is None or not cached.get("finite_checked"):
        for start in range(0, len(embeddings), 4096):
            if not np.isfinite(embeddings[start:start + 4096]).all():
                raise ValueError("Note embeddings must be finite")
        if notes_subset:
            try:
                if cached is None:
                    cached_file_digest(note_embeddings_path, finite_checked=True)
                else:
                    write_digest_sidecar(note_embeddings_path, cached["sha256"], finite_checked=True)
            except OSError:
                pass  # read-only store: checks still ran, just not cached
    patients = _read_table(patients_path, ["patient_id"]) if patients_path else None
    if patients is not None:
        paths["patients"] = patients_path
        if patients["patient_id"].duplicated().any():
            raise ValueError("Duplicate patient rows")
        for column in patients.columns:
            if column != "patient_id":
                _numeric(patients[column], column, True)
    ids = set() if notes_subset else set(notes["patient_id"])
    if patients is not None:
        ids.update(patients["patient_id"])
    if patient_ids_path:
        ids_table = _read_table(patient_ids_path, ["patient_id"])
        if ids_table["patient_id"].duplicated().any():
            raise ValueError("Duplicate prediction patient IDs")
        ids.update(ids_table["patient_id"])
        paths["patient_ids"] = patient_ids_path
    outcomes = None
    splits = None
    if outcomes_path:
        paths["outcomes"] = outcomes_path
        outcomes = _read_table(outcomes_path, ["patient_id", "time", "event"])
        unexpected = set(outcomes.columns) - {"patient_id", "time", "event", "death_event"}
        if unexpected:
            raise ValueError(f"Unsupported outcome columns {sorted(unexpected)}; delayed entry and recurrent events are unsupported")
        if outcomes["patient_id"].duplicated().any():
            raise ValueError("Outcomes require exactly one first-event/censoring row per patient")
        outcomes["time"] = _numeric(outcomes["time"], "time")
        outcomes["event"] = _binary(outcomes["event"], "event")
        outcomes["death_event"] = _binary(outcomes["death_event"], "death_event") if "death_event" in outcomes else 0
        if ((outcomes["event"] + outcomes["death_event"]) > 1).any():
            raise ValueError("Primary and death cause indicators must be mutually exclusive")
        outcome_ids = set(outcomes["patient_id"])
        if notes_subset and not indexed:
            notes = notes[notes["patient_id"].isin(outcome_ids)].reset_index(drop=True)
        if ids - outcome_ids:
            raise ValueError("Note/patient metadata contains patients absent from outcomes")
        ids = outcome_ids
    if splits_path:
        paths["splits"] = splits_path
        splits = _read_table(splits_path, ["patient_id", "split"])
        if splits["patient_id"].duplicated().any():
            raise ValueError("Patient split isolation violated: duplicate patient assignments")
        if not splits["split"].isin(["train", "val", "test"]).all():
            raise ValueError("split must be train, val or test")
        if set(splits["patient_id"]) != ids:
            raise ValueError("Splits must cover the patient population exactly")
        if outcomes is None:
            raise ValueError("Training splits require outcomes")
        if not {"train", "val", "test"}.issubset(set(splits["split"])):
            raise ValueError("Each split must contain at least one patient")
    if not ids:
        raise ValueError("No patients; use patients.csv or patient_ids_path for patients with no notes")
    hasher = cached_file_digest if notes_subset else file_digest
    record = {"schema": 1, "files": {name: (hasher(path) if name in ("embeddings", "notes") else file_digest(path))
                                     for name, path in paths.items()},
              "embedding_model_id": embedding_model_id}
    if notes_subset:  # only added when set, so existing standalone-bundle fingerprints are unchanged
        record["notes_subset"] = True
    fingerprint = digest(record)
    return NoteData(embeddings, notes, ids, outcomes, splits, patients,
                    fingerprint, embedding_model_id, indexed=indexed)
