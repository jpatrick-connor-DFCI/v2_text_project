"""Attention and note-occlusion tables for the trained note transformers (Figure 5b-d).

For each endpoint this restores the selected checkpoint, takes an event-balanced sample of its
held-out test patients and writes one row per note the model read at the landmark, with the three
readouts of ``pipelines/note_transformer/attention.py`` (last-layer attention, attention rollout,
single-note occlusion) and the note's type and description. Nothing is trained.

    python -m pipelines.note_transformer.analyze_attention              # death + 7 metastasis endpoints
    python -m pipelines.note_transformer.analyze_attention --endpoints death_met:death,death_met:lungM
    python -m pipelines.note_transformer.analyze_attention --summaries-only   # re-summarise cached tables

Outputs in ``<results>/note_transformer_attention/<tag>/``:

    notes_<scheme>_<event>_lm<L>_<split>_n<N>_s<seed>.parquet   per-note table (patient-level data)
    runs.csv                          patients, notes and model size per endpoint
    notes_effect_summary.csv          log-risk with all notes minus log-risk with none, per endpoint
    recency_summary.csv               share of notes / attention / |occlusion| by days before the landmark
    latest_note_summary.csv           how much the read-out (latest) note carries
    note_type_summary.csv             attention share vs note share by note type
    attention_occlusion_agreement.csv per-patient Spearman of attention with |occlusion|, summarised

A note table is reused when it is newer than its checkpoint; ``--refresh`` recomputes it. The note
tables carry patient IDs and stay on the cluster; ``figures/prep/figure5.py`` turns them into the
de-identified panel tables.
"""

from __future__ import annotations

import argparse
import os

import polars as pl

from anchors import ANCHORS, DEFAULT_ANCHOR
from config import RESULTS_PATH
from pipelines.note_transformer import attention as att

DEFAULT_TAG = "full_cohort"
DEATH_MET_EVENTS = ("death", "adrenalM", "boneM", "brainM", "liverM", "lungM", "nodeM", "peritonealM")
DEFAULT_ENDPOINTS = tuple(("death_met", e) for e in DEATH_MET_EVENTS)
LANDMARK = 0.0
SPLIT = "test"
N_PATIENTS = 300
SEED = 20261221
MIN_NOTES_FOR_AGREEMENT = 5


def attention_dir(tag: str = DEFAULT_TAG, anchor: str = DEFAULT_ANCHOR) -> str:
    """Where the attention tables of one sweep live (the treatment anchor keeps the bare path)."""
    name = tag if anchor == DEFAULT_ANCHOR else f"{tag}__{anchor}"
    return os.path.join(RESULTS_PATH, "note_transformer_attention", name)


def endpoint_key(scheme: str, event: str) -> str:
    return f"{scheme}:{event}"


def cache_path(out_dir: str, scheme: str, event: str, landmark: float = LANDMARK, split: str = SPLIT,
               n_patients: int = N_PATIENTS, seed: int = SEED) -> str:
    return os.path.join(out_dir, f"notes_{scheme}_{event}_lm{landmark:g}_{split}_n{n_patients}_s{seed}.parquet")


def parse_endpoints(text: str | None) -> list[tuple[str, str]]:
    if not text:
        return list(DEFAULT_ENDPOINTS)
    out = []
    for item in text.split(","):
        scheme, sep, event = item.strip().partition(":")
        if not sep or not scheme or not event:
            raise ValueError(f"endpoint must be <scheme>:<event>, got {item!r}")
        out.append((scheme, event))
    return out


# --------------------------------------------------------------------------- note tables


def build_note_tables(endpoints, anchor: str = DEFAULT_ANCHOR, tag: str = DEFAULT_TAG, out_dir: str | None = None,
                      landmark: float = LANDMARK, split: str = SPLIT, n_patients: int = N_PATIENTS,
                      seed: int = SEED, device: str = "cpu", refresh: bool = False,
                      compute: bool = True) -> tuple[dict, list, list]:
    """Per-endpoint note tables, from the cache when it is newer than the checkpoint.

    Returns ``(tables, runs, skipped)``: ``tables`` maps ``<scheme>:<event>`` to its note table (with
    ``scheme``, ``event_name``, ``endpoint`` and the note metadata columns), ``runs`` describes the
    tables computed in this call, ``skipped`` lists ``(endpoint, reason)``. ``compute=False`` only
    reads cached tables.
    """
    out_dir = out_dir or attention_dir(tag, anchor)
    os.makedirs(out_dir, exist_ok=True)
    tables, runs, skipped = {}, [], []
    for scheme, event in endpoints:
        key = endpoint_key(scheme, event)
        cached = cache_path(out_dir, scheme, event, landmark, split, n_patients, seed)
        checkpoint = att.endpoint_paths(scheme, event, anchor, tag)["checkpoint"]
        fresh = os.path.exists(cached) and (
            checkpoint is None or os.path.getmtime(cached) > os.path.getmtime(checkpoint))
        if os.path.exists(cached) and (not compute or (fresh and not refresh)):
            tables[key] = pl.read_parquet(cached)
            print(f"[cache] {key}: {tables[key].height:,} notes")
            continue
        if not compute:
            skipped.append((key, "no cached note table"))
            continue
        if checkpoint is None:
            skipped.append((key, "no best_model.pt (endpoint not trained under this tag)"))
            continue
        try:
            ep = att.load_endpoint(scheme, event, anchor, tag, device=device)
        except (FileNotFoundError, ValueError) as exc:
            skipped.append((key, str(exc)))
            continue
        ids = att.patient_sample(ep.data, n_patients, seed, split=split, landmark=landmark)
        table = att.note_table(ep, ids, landmark=landmark)
        if table.is_empty():
            skipped.append((key, "no sampled patient has a note before the landmark"))
            continue
        table = att.attach_note_metadata(table).with_columns(
            pl.lit(scheme).alias("scheme"), pl.lit(event).alias("event_name"), pl.lit(key).alias("endpoint"))
        runs.append({"endpoint": key, "patients": len(ids), "patients_with_notes": table["patient_id"].n_unique(),
                     "notes": table.height, "max_notes": ep.config.max_notes, "d_model": ep.config.d_model,
                     "n_heads": ep.config.n_heads, "n_layers": ep.config.n_layers,
                     "landmark": float(landmark), "split": split, "seed": seed})
        tmp = f"{cached}.tmp.{os.getpid()}"
        table.write_parquet(tmp)
        os.replace(tmp, cached)
        tables[key] = table
        del ep
        if device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
    return tables, runs, skipped


# --------------------------------------------------------------------------- summaries


def patient_table(notes: pl.DataFrame) -> pl.DataFrame:
    """One row per (endpoint, patient): the prediction-level columns repeated on its note rows."""
    return notes.group_by(["endpoint", "patient_id"], maintain_order=True).agg(
        pl.col("log_risk", "log_risk_no_notes", "notes_effect", "prefix_attn_last", "prefix_attn_rollout",
               "time", "event", "n_notes").first())


def _in_order(frame: pl.DataFrame, order: list[str]) -> pl.DataFrame:
    rank = {k: i for i, k in enumerate(order)}
    return (frame.with_columns(pl.col("endpoint").replace_strict(rank, default=len(rank), return_dtype=pl.Int64)
                               .alias("_rank")).sort("_rank", maintain_order=True).drop("_rank"))


def summarize(tables: dict, min_notes: int = MIN_NOTES_FOR_AGREEMENT) -> dict[str, pl.DataFrame]:
    """The five summary tables, one block of rows per endpoint, in the order of ``tables``."""
    order = list(tables)
    if not order:
        return {}
    notes = pl.concat([tables[k] for k in order], how="diagonal_relaxed")
    patients = patient_table(notes)

    effect = _in_order(patients.group_by("endpoint").agg(
        pl.len().alias("patients"),
        pl.col("n_notes").median().alias("median_notes"),
        pl.col("notes_effect").std().alias("sd_notes_effect"),
        pl.col("notes_effect").filter(pl.col("event") == 1).mean().alias("mean_effect_event"),
        pl.col("notes_effect").filter(pl.col("event") == 0).mean().alias("mean_effect_no_event"),
        pl.col("prefix_attn_last").mean().alias("prefix_attn_last"),
        pl.col("prefix_attn_rollout").mean().alias("prefix_attn_rollout"),
    ).with_columns((pl.col("mean_effect_event") - pl.col("mean_effect_no_event")).alias("event_gap")), order)

    recency = pl.concat([
        att.recency_summary(tables[k]).with_columns(pl.col("recency").cast(pl.Utf8), pl.lit(k).alias("endpoint"))
        for k in order])

    latest = _in_order(notes.group_by("endpoint").agg(
        pl.col("attn_last").filter(pl.col("is_readout_note")).mean().alias("attn_last_on_latest_note"),
        pl.col("attn_rollout").filter(pl.col("is_readout_note")).mean().alias("rollout_on_latest_note"),
        (pl.col("occlusion").abs().filter(pl.col("is_readout_note")).mean()
         / pl.col("occlusion").abs().mean()).alias("latest_note_abs_occlusion_ratio"),
    ), order)

    out = {"notes_effect_summary": effect, "recency_summary": recency, "latest_note_summary": latest}
    if "NOTE_TYPE" in notes.columns:
        out["note_type_summary"] = pl.concat([
            att.group_summary(tables[k], "NOTE_TYPE").with_columns(pl.lit(k).alias("endpoint")) for k in order])

    agree = pl.concat([att.agreement(tables[k], min_notes=min_notes).with_columns(pl.lit(k).alias("endpoint"))
                       for k in order])
    if agree.height:
        out["attention_occlusion_agreement"] = _in_order(agree.group_by("endpoint").agg(
            pl.len().alias("patients"),
            pl.col("spearman_attn_last").drop_nans().median().alias("median_rho_last"),
            pl.col("spearman_attn_rollout").drop_nans().median().alias("median_rho_rollout"),
            pl.col("top1_match_attn_last").mean().alias("top1_match_last"),
            pl.col("top1_match_attn_rollout").mean().alias("top1_match_rollout"),
            (1 / pl.col("n_notes")).mean().alias("top1_by_chance"),
        ), order)
    return out


def write_summaries(summaries: dict, out_dir: str) -> list[str]:
    paths = []
    for name, frame in summaries.items():
        path = os.path.join(out_dir, f"{name}.csv")
        frame.write_csv(path)
        print(f"[wrote] {path}  ({frame.height:,} rows)")
        paths.append(path)
    return paths


# --------------------------------------------------------------------------- command line


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--anchor", choices=sorted(ANCHORS), default=DEFAULT_ANCHOR)
    p.add_argument("--tag", default=DEFAULT_TAG, help="run tag of the sweep (default: full_cohort)")
    p.add_argument("--endpoints", default=None,
                   help="comma-separated <scheme>:<event> (default: death and the 7 metastasis endpoints)")
    p.add_argument("--landmark", type=float, default=LANDMARK)
    p.add_argument("--split", default=SPLIT, choices=["train", "val", "test"])
    p.add_argument("--n-patients", type=int, default=N_PATIENTS, help="sampled patients per endpoint, half with the event")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", default="auto", help="auto (cuda when available), cuda or cpu")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--refresh", action="store_true", help="recompute note tables even when the cache is current")
    p.add_argument("--summaries-only", action="store_true", help="read cached note tables; load no model")
    args = p.parse_args(argv)

    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    endpoints = parse_endpoints(args.endpoints)
    out_dir = args.out_dir or attention_dir(args.tag, args.anchor)
    print(f"{len(endpoints)} endpoints, {args.n_patients} {args.split} patients each, landmark {args.landmark:g}, "
          f"device {device}\noutputs -> {out_dir}")
    tables, runs, skipped = build_note_tables(
        endpoints, args.anchor, args.tag, out_dir, args.landmark, args.split, args.n_patients, args.seed,
        device=device, refresh=args.refresh, compute=not args.summaries_only)
    for key, why in skipped:
        print(f"[skip] {key}: {why}")
    if runs:
        pl.DataFrame(runs).write_csv(os.path.join(out_dir, "runs.csv"))
    if not tables:
        print("No endpoint could be analysed; nothing written.")
        return 1
    write_summaries(summarize(tables), out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
