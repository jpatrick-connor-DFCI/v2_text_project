"""What drives a trained note-survival transformer's predictions: attention and note occlusion.

Used by ``pipelines/note_transformer/analyze_attention.py``. Nothing here trains or writes model files.

How the model reads a patient (``note_survival_transformer/model.py``)
-----------------------------------------------------------------------
Tokens are ``[landmark prefix, note_1, ..., note_n]``: the patient's most recent ``max_notes`` notes
up to the landmark, oldest first. Attention is causal, and the risk head reads the hidden state of
the **last token** (the most recent note; the prefix when there are no notes), fused with the static
covariates. So the question "which notes does the prediction look at" is the attention row of that
last token.

Three per-note readouts
-----------------------
``attn_last``     last layer, mean over heads, attention from the read-out token to each note.
``attn_rollout``  attention rollout through every layer (Abnar & Zuidema 2020): per layer the
                  head-mean attention mixed half-and-half with the identity for the residual path,
                  rows renormalized, multiplied through the layers. Credits notes that reach the
                  read-out token indirectly, via later notes.
``occlusion``     log-risk with every note minus log-risk with this one note removed (the model's
                  own masking path). Positive: the note raises the predicted risk. This is the
                  faithful one; attention only says where the model looked, not in which direction
                  or whether it mattered, so the analysis checks how well the two agree.

The prefix token's share of attention is kept as ``prefix_attn_*``. ``notes_effect`` is the
log-risk with all notes minus the log-risk with none (static covariates only).

Attention weights come from re-running the trained encoder layers on the exact encoder input the
model built, with ``need_weights=True``. ``encoder_attention`` checks that this reproduces the
model's own encoder output, so the weights belong to the computation that made the prediction.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from pipelines.note_transformer.prepare_os_inputs import transformer_root
from pipelines.note_transformer.note_survival_transformer.predict import restore_model

NOTE_META_COLUMNS = ["EMBEDDING_INDEX", "NOTE_TYPE", "RPT_ID", "EVENT_DATE", "PROC_DESC", "RPT_TYPE",
                     "INP_RPT_TYPE", "PROVIDER_TYPE", "ENCOUNTER_TYPE_DESC"]
NOTE_TYPE_SOURCES = {"Clinician": "PROGRESS_NOTES", "Pathology": "PATHOLOGY_NOTES", "Imaging": "IMAGING_NOTES"}
REPRODUCTION_TOL = 1e-3


# --------------------------------------------------------------------------- loading


@dataclass
class Endpoint:
    scheme: str
    event: str
    data: object
    model: torch.nn.Module
    config: object
    static: object
    state: dict
    inputs_dir: str
    checkpoint: str


def endpoint_paths(scheme: str, event: str, anchor: str = "treatment", tag: str = "full_cohort") -> dict:
    """Input bundle (store-backed first) and selected checkpoint of one trained endpoint."""
    root = transformer_root(anchor, scheme, event)
    inputs = next((os.path.join(root, d) for d in ("inputs_store", "inputs")
                   if os.path.exists(os.path.join(root, d, "prepare_manifest.json"))), None)
    checkpoint = next((os.path.join(root, tag, d, "best_model.pt") for d in ("search", "single_run")
                       if os.path.exists(os.path.join(root, tag, d, "best_model.pt"))), None)
    return {"root": root, "inputs_dir": inputs, "checkpoint": checkpoint,
            "test_dir": os.path.join(root, tag, "test")}


def load_endpoint(scheme: str, event: str, anchor: str = "treatment", tag: str = "full_cohort",
                  device: str = "cpu", data=None) -> Endpoint:
    """Restore the selected checkpoint and its input bundle, checking they belong together.

    Pass ``data`` to reuse an already-loaded bundle (it must have the checkpoint's fingerprint).
    """
    from pipelines.note_transformer.run_os_transformer import load_inputs

    paths = endpoint_paths(scheme, event, anchor, tag)
    if paths["checkpoint"] is None:
        raise FileNotFoundError(f"no best_model.pt under {paths['root']}/{tag}/(search|single_run)")
    if data is None:
        if paths["inputs_dir"] is None:
            raise FileNotFoundError(f"no prepared input bundle under {paths['root']}")
        data, _ = load_inputs(paths["inputs_dir"], anchor, scheme, event)
    model, config, static, state = restore_model(paths["checkpoint"], device=device)
    if data.fingerprint != state["data_fingerprint"]:
        raise ValueError(f"{scheme}:{event}: input bundle differs from the one the checkpoint was trained on")
    if data.input_dim != config.input_dim:
        raise ValueError(f"{scheme}:{event}: embedding dimension differs from the checkpoint")
    return Endpoint(scheme, event, data, model, config, static, state, paths["inputs_dir"], paths["checkpoint"])


# --------------------------------------------------------------------------- attention


@contextmanager
def _record_encoder(model):
    captured = {}

    def pre(_module, args, kwargs):
        captured["src"] = args[0] if args else kwargs["src"]
        captured["mask"] = kwargs.get("mask")
        captured["pad"] = kwargs.get("src_key_padding_mask")

    def post(_module, _args, output):
        captured["out"] = output

    handles = [model.encoder.register_forward_pre_hook(pre, with_kwargs=True),
               model.encoder.register_forward_hook(post)]
    try:
        yield captured
    finally:
        for h in handles:
            h.remove()


def encoder_attention(model, batch) -> dict:
    """Log-risk plus per-layer, per-head attention for one model batch.

    Returns ``log_risk`` [B], ``attention`` [B, layers, heads, T, T] (T = 1 + longest history),
    ``n_notes`` [B] (the read-out token's index) and ``max_abs_diff``, the largest gap between the
    re-run encoder and the model's own encoder output over valid tokens (raises above 1e-3).
    """
    model.eval()
    with torch.no_grad(), _record_encoder(model) as cap:
        log_risk = model(**batch)
        x, mask, pad = cap["src"], cap["mask"], cap["pad"]
        weights = []
        for layer in model.encoder.layers:
            if layer.norm_first:
                raise NotImplementedError("pre-norm encoder layers are not supported")
            attended, w = layer.self_attn(x, x, x, attn_mask=mask, key_padding_mask=pad,
                                          need_weights=True, average_attn_weights=False)
            x = layer.norm1(x + layer.dropout1(attended))
            x = layer.norm2(x + layer._ff_block(x))
            weights.append(w)
        if model.encoder.norm is not None:
            x = model.encoder.norm(x)
        valid = ~pad
        diff = float((x - cap["out"]).abs()[valid].max()) if valid.any() else 0.0
    if not diff <= REPRODUCTION_TOL:
        raise RuntimeError(f"re-run encoder differs from the model's by {diff:.2e}; attention would not match")
    return {"log_risk": log_risk.cpu().numpy(), "attention": torch.stack(weights, dim=1).cpu().numpy(),
            "n_notes": (valid.sum(dim=1) - 1).cpu().numpy(), "max_abs_diff": diff}


def readout_attention(attention: np.ndarray, n_notes: np.ndarray) -> tuple[list, list]:
    """Per patient, the read-out token's last-layer and rollout attention over ``[prefix, notes]``."""
    last, rollout = [], []
    for a, n in zip(attention, n_notes):
        p = int(n)
        heads_mean = a[:, :, : p + 1, : p + 1].mean(axis=1)        # [layers, p+1, p+1]
        last.append(heads_mean[-1, p].copy())
        eye = np.eye(p + 1)
        flow = eye
        for layer in heads_mean:                                    # first layer first
            mixed = 0.5 * layer + 0.5 * eye
            mixed = mixed / mixed.sum(axis=1, keepdims=True)
            flow = mixed @ flow
        rollout.append(flow[p].copy())
    return last, rollout


# --------------------------------------------------------------------------- occlusion


def occlusion(model, batch, n_notes, chunk_rows: int = 2048) -> tuple[list, np.ndarray, np.ndarray]:
    """Per patient: log-risk(all notes) - log-risk(without note j), the full log-risk, and the
    log-risk with no notes. Notes are removed through ``attention_mask``, the model's own path."""
    x, days, lm, am = batch["x_notes"], batch["days"], batch["landmark"], batch["attention_mask"]
    static = batch.get("static_covariates")
    rows = []                                    # (patient, dropped position or -1 none, -2 all)
    for i, n in enumerate(n_notes):
        rows += [(i, -1), (i, -2)] + [(i, j) for j in range(int(n))]
    out = np.empty(len(rows))
    model.eval()
    with torch.no_grad():
        for s in range(0, len(rows), chunk_rows):
            part = rows[s:s + chunk_rows]
            idx = torch.as_tensor([r[0] for r in part], device=x.device)
            mask = am[idx].clone()
            for k, (_, j) in enumerate(part):
                if j == -2:
                    mask[k] = False
                elif j >= 0:
                    mask[k, j] = False
            out[s:s + len(part)] = model(
                x[idx], days[idx], lm[idx], mask,
                static[idx] if static is not None else None).cpu().numpy()
    full, none, deltas = np.empty(len(n_notes)), np.empty(len(n_notes)), [[] for _ in n_notes]
    for (i, j), value in zip(rows, out):
        if j == -1:
            full[i] = value
        elif j == -2:
            none[i] = value
        else:
            deltas[i].append(value)
    return [full[i] - np.asarray(d) for i, d in enumerate(deltas)], full, none


# --------------------------------------------------------------------------- per-note table


def _kept_note_ids(data, patient_ids, landmark: float, max_notes: int) -> dict:
    """Note IDs and days of the notes ``data.batch`` feeds the model, in token order."""
    notes = data.notes[data.notes["patient_id"].isin(set(patient_ids))]
    out = {}
    for patient, frame in notes.groupby("patient_id", sort=False):
        days = frame["days_from_index"].to_numpy(dtype=np.float64)
        end = int(np.searchsorted(days, landmark, side="right"))
        start = max(0, end - max_notes)
        out[patient] = (frame["note_id"].to_numpy()[start:end], days[start:end])
    return out


def note_table(ep: Endpoint, patient_ids, landmark: float = 0.0, batch_size: int | None = None) -> pl.DataFrame:
    """One row per (patient, note the model read at ``landmark``) with the three readouts.

    Patient columns repeat on each row: ``log_risk``, ``log_risk_no_notes``, ``notes_effect``,
    ``prefix_attn_last``, ``prefix_attn_rollout``, outcome ``time``/``event``. Patients with no
    notes before the landmark get no rows (their prediction is static covariates only).
    """
    cfg, data = ep.config, ep.data
    batch_size = batch_size or cfg.eval_batch_size
    patient_ids = list(patient_ids)
    kept = _kept_note_ids(data, patient_ids, landmark, cfg.max_notes)
    outcomes = data.outcomes
    frames = []
    max_diff = 0.0
    for s in range(0, len(patient_ids), batch_size):
        ids = patient_ids[s:s + batch_size]
        batch, counts = data.batch(ids, landmark, cfg, ep.static, cfg.device)
        att = encoder_attention(ep.model, batch)
        max_diff = max(max_diff, att["max_abs_diff"])
        if list(att["n_notes"]) != list(counts):
            raise RuntimeError("model read a different number of notes than the batch supplied")
        last, roll = readout_attention(att["attention"], att["n_notes"])
        deltas, full, none = occlusion(ep.model, batch, att["n_notes"])
        if not np.allclose(full, att["log_risk"], atol=1e-4):
            raise RuntimeError("occlusion baseline differs from the model's prediction")
        for k, patient in enumerate(ids):
            n = int(att["n_notes"][k])
            if n == 0:
                continue
            note_ids, days = kept[patient]
            if len(note_ids) != n:
                raise RuntimeError(f"{patient}: note bookkeeping mismatch ({len(note_ids)} vs {n})")
            time_ = outcomes.at[patient, "time"] if outcomes is not None else np.nan
            event_ = outcomes.at[patient, "event"] if outcomes is not None else None
            frames.append(pl.DataFrame({
                "patient_id": [str(patient)] * n,
                "landmark": [float(landmark)] * n,
                "position": np.arange(n),
                "n_notes": [n] * n,
                "note_id": [str(v) for v in note_ids],
                "days_from_index": days,
                "days_before_landmark": float(landmark) - days,
                "is_readout_note": np.arange(n) == n - 1,
                "attn_last": last[k][1:],
                "attn_rollout": roll[k][1:],
                "occlusion": deltas[k],
                "log_risk": [float(full[k])] * n,
                "log_risk_no_notes": [float(none[k])] * n,
                "notes_effect": [float(full[k] - none[k])] * n,
                "prefix_attn_last": [float(last[k][0])] * n,
                "prefix_attn_rollout": [float(roll[k][0])] * n,
                "time": [float(time_)] * n,
                "event": [None if event_ is None else int(event_)] * n,
            }))
    table = pl.concat(frames) if frames else pl.DataFrame()
    print(f"[attention] {ep.scheme}:{ep.event} landmark {landmark:g}: {len(patient_ids)} patients, "
          f"{table.height:,} notes; encoder re-run matches to {max_diff:.1e}")
    return table


# --------------------------------------------------------------------------- note metadata / text


def attach_note_metadata(table: pl.DataFrame, metadata_path: str | None = None) -> pl.DataFrame:
    """Join note type, report ID, date and description columns on ``note_id`` (EMBEDDING_INDEX)."""
    if table.is_empty():
        return table
    if metadata_path is None:
        from pipelines.note_transformer.prepare_os_inputs import notes_meta_path
        metadata_path = notes_meta_path()
    available = pl.scan_parquet(metadata_path).collect_schema()
    cols = [c for c in NOTE_META_COLUMNS if c in available]
    ids = table["note_id"].cast(pl.Int64).unique()
    meta = (pl.scan_parquet(metadata_path).select(cols)
            .with_columns(pl.col("EMBEDDING_INDEX").cast(pl.Int64))
            .filter(pl.col("EMBEDDING_INDEX").is_in(ids.implode()))
            .collect())
    return (table.with_columns(pl.col("note_id").cast(pl.Int64).alias("EMBEDDING_INDEX"))
            .join(meta, on="EMBEDDING_INDEX", how="left").drop("EMBEDDING_INDEX"))


def note_texts(notes: pl.DataFrame, max_chars: int = 1500) -> pl.DataFrame:
    """``RPT_TEXT`` (truncated) for the given notes' ``RPT_ID``/``NOTE_TYPE``, from the raw note files.

    Patient text: keep the output on the cluster.
    """
    from pipelines.preprocessing import profile_sources as ps

    parts = []
    for note_type, source in NOTE_TYPE_SOURCES.items():
        ids = notes.filter(pl.col("NOTE_TYPE") == note_type)["RPT_ID"].drop_nulls().unique()
        if ids.is_empty():
            continue
        path = ps._note_metadata_path(source)
        raw = (pl.scan_parquet(path).select(["RPT_ID", "RPT_TEXT"])
               .with_columns(pl.col("RPT_ID").cast(ids.dtype, strict=False))
               .filter(pl.col("RPT_ID").is_in(ids.implode())).collect())
        parts.append(raw.with_columns(pl.lit(note_type).alias("NOTE_TYPE")))
    if not parts:
        return pl.DataFrame(schema={"RPT_ID": pl.String, "NOTE_TYPE": pl.String, "text": pl.String})
    return pl.concat(parts, how="vertical_relaxed").with_columns(
        pl.col("RPT_TEXT").fill_null("").str.replace_all(r"\s\s+", " ").str.slice(0, max_chars).alias("text")
    ).drop("RPT_TEXT")


# --------------------------------------------------------------------------- summaries


def patient_sample(data, n: int, seed: int, split: str = "test", landmark: float = 0.0) -> list:
    """Up to ``n`` patients of ``split`` still at risk at ``landmark``, half with the event."""
    ids = data.split_ids(split)
    out = data.outcomes.reindex(ids)
    at_risk = out[out["time"] > landmark]
    rng = np.random.default_rng(seed)
    events = at_risk.index[at_risk["event"] == 1].to_numpy()
    others = at_risk.index[at_risk["event"] != 1].to_numpy()
    k_event = min(len(events), n // 2)
    k_other = min(len(others), n - k_event)
    chosen = np.concatenate([rng.choice(events, k_event, replace=False),
                             rng.choice(others, k_other, replace=False)])
    return sorted(chosen.tolist())


def recency_summary(table: pl.DataFrame, edges=(0, 7, 30, 90, 180, 365, 730, 1e9)) -> pl.DataFrame:
    """Share of read-out attention and mean |occlusion| by days before the landmark."""
    labels = [f"{int(a)}-{int(b)}d" if b < 1e9 else f">{int(a)}d" for a, b in zip(edges[:-1], edges[1:])]
    binned = table.with_columns(
        pl.col("days_before_landmark").cut(list(edges[1:-1]), labels=labels, left_closed=True).alias("recency"))
    per_patient = table.select("patient_id").n_unique()
    return (binned.group_by("recency").agg(
        pl.len().alias("notes"),
        (pl.col("attn_last").sum() / per_patient).alias("attn_last_share"),
        (pl.col("attn_rollout").sum() / per_patient).alias("attn_rollout_share"),
        pl.col("occlusion").abs().mean().alias("mean_abs_occlusion"),
        pl.col("occlusion").mean().alias("mean_occlusion"),
    ).with_columns((pl.col("notes") / pl.col("notes").sum()).alias("note_share"))
            .sort(pl.col("recency").cast(pl.Utf8).replace({l: i for i, l in enumerate(labels)}).cast(pl.Int64)))


def group_summary(table: pl.DataFrame, by: str, min_notes: int = 1) -> pl.DataFrame:
    """Attention share vs note share (``enrichment``) and occlusion by a note attribute."""
    per_patient = table.select("patient_id").n_unique()
    total = table.height
    return (table.group_by(by).agg(
        pl.len().alias("notes"),
        pl.col("patient_id").n_unique().alias("patients"),
        (pl.col("attn_rollout").sum() / per_patient).alias("attn_rollout_share"),
        (pl.col("attn_last").sum() / per_patient).alias("attn_last_share"),
        pl.col("occlusion").mean().alias("mean_occlusion"),
        pl.col("occlusion").abs().mean().alias("mean_abs_occlusion"),
        (pl.col("occlusion") > 0).mean().alias("frac_raises_risk"),
    ).filter(pl.col("notes") >= min_notes)
            .with_columns((pl.col("notes") / total).alias("note_share"))
            .with_columns((pl.col("attn_rollout_share") / pl.col("note_share")).alias("enrichment"))
            .sort("notes", descending=True))


def agreement(table: pl.DataFrame, min_notes: int = 5) -> pl.DataFrame:
    """Per patient, Spearman correlation of attention with |occlusion|, and top-note overlap."""
    rows = []
    for (patient,), g in table.group_by("patient_id"):
        if g.height < min_notes:
            continue
        absocc = g["occlusion"].abs().to_numpy()
        row = {"patient_id": patient, "n_notes": g.height}
        for col in ("attn_last", "attn_rollout"):
            a = g[col].to_numpy()
            row[f"spearman_{col}"] = _spearman(a, absocc)
            row[f"top1_match_{col}"] = bool(np.argmax(a) == np.argmax(absocc))
        rows.append(row)
    schema = {"patient_id": pl.String, "n_notes": pl.Int64}
    for col in ("attn_last", "attn_rollout"):
        schema |= {f"spearman_{col}": pl.Float64, f"top1_match_{col}": pl.Boolean}
    return pl.DataFrame(rows, schema=schema)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
