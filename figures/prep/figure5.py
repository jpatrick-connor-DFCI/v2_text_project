"""Pre-compute inputs for Figure 5: the longitudinal note transformer.

Reads only saved outputs of the note-transformer sweep (treatment anchor, tag ``full_cohort``):

- ``<results>/note_transformer_comparison/<tag>/holdout_aligned.csv``
      (``python -m pipelines.note_transformer.compare_pooled``)
- ``<results>/note_transformer_attention/<tag>/{note_type,recency}_summary.csv`` and the per-note
      tables ``notes_*.parquet`` (``python -m pipelines.note_transformer.analyze_attention``)

Writes to FIGURE_DATA_DIR:

- fig5_transformer_vs_pooled.csv  panel a. One row per endpoint: hold-out C-index of the transformer and
                                  of the mean-pooled Cox text model on the same 20% test patients
                                  (scheme, event, group, n_patients, n_events, pooled_cindex,
                                  transformer_cindex, base_cindex, delta_cindex)
- fig5_attention_note_type.csv    panel b. Endpoint x note type: note_share, attention_share,
                                  enrichment (= attention share / note share), mean_abs_occlusion
- fig5_attention_recency.csv      panel c. Endpoint x days-before-landmark bin: note_share,
                                  attention_share, occlusion_share. Each is a share of the endpoint's
                                  total over its notes, so the three columns sum to 1 per endpoint
- fig5_case_timelines.csv         panel d. One row per note of the sampled cases: days_from_landmark,
                                  occlusion, attention, note_type, and the case's log_risk /
                                  notes_effect / n_notes. Cases are numbered; no patient or report
                                  identifiers and no dates are written

Cases for panel d are the test patients of ``CASE_ENDPOINT`` who had the event, have at least
``CASE_MIN_NOTES`` notes before the landmark, and received the highest predicted risk.
"""

from __future__ import annotations

import argparse
import glob
import os

import polars as pl

from figures.io import save_figure_data
from pipelines.note_transformer.analyze_attention import DEFAULT_TAG, attention_dir
from pipelines.note_transformer.compare_pooled import comparison_dir

LANDMARK = 0.0
MIN_TEST_EVENTS = 10
CASE_ENDPOINT = "death_met:death"
N_CASES = 3
CASE_MIN_NOTES = 5
# compare_pooled.endpoint_group -> the legend groups of Figure 2a (R: FIG2A_GROUP_*).
GROUP_TO_PLOT_GROUP = {"death": "death", "metastasis": "mets", "icd3": "icd3_post"}

SCATTER_SCHEMA = {
    "scheme": pl.String, "event": pl.String, "group": pl.String, "n_patients": pl.Int64, "n_events": pl.Int64,
    "pooled_cindex": pl.Float64, "transformer_cindex": pl.Float64, "base_cindex": pl.Float64,
    "delta_cindex": pl.Float64,
}
NOTE_TYPE_SCHEMA = {
    "endpoint": pl.String, "scheme": pl.String, "event": pl.String, "note_type": pl.String, "notes": pl.Int64,
    "patients": pl.Int64, "note_share": pl.Float64, "attention_share": pl.Float64, "enrichment": pl.Float64,
    "mean_occlusion": pl.Float64, "mean_abs_occlusion": pl.Float64,
}
RECENCY_SCHEMA = {
    "endpoint": pl.String, "scheme": pl.String, "event": pl.String, "recency": pl.String, "recency_order": pl.Int64,
    "notes": pl.Int64, "note_share": pl.Float64, "attention_share": pl.Float64, "occlusion_share": pl.Float64,
    "mean_abs_occlusion": pl.Float64,
}
CASE_SCHEMA = {
    "endpoint": pl.String, "case": pl.Int64, "n_notes": pl.Int64, "log_risk": pl.Float64,
    "notes_effect": pl.Float64, "days_from_landmark": pl.Float64, "occlusion": pl.Float64,
    "attention": pl.Float64, "attention_last_layer": pl.Float64, "note_type": pl.String,
}


def _read(path: str) -> pl.DataFrame:
    if not os.path.exists(path):
        print(f"  missing {path}")
        return pl.DataFrame()
    return pl.read_csv(path, infer_schema_length=None)


def _split_endpoint(frame: pl.DataFrame) -> pl.DataFrame:
    parts = pl.col("endpoint").str.split_exact(":", 1)
    return frame.with_columns(parts.struct.field("field_0").alias("scheme"),
                              parts.struct.field("field_1").alias("event"))


# --------------------------------------------------------------------------- panel a


def transformer_vs_pooled(holdout: pl.DataFrame, min_test_events: int = MIN_TEST_EVENTS) -> pl.DataFrame:
    """Endpoints with both hold-out C-indices and at least ``min_test_events`` test events."""
    needed = {"scheme", "event", "group", "n_events", "c_pooled", "c_transformer"}
    if holdout.is_empty() or not needed <= set(holdout.columns):
        return pl.DataFrame(schema=SCATTER_SCHEMA)
    if "c_base" not in holdout.columns:
        holdout = holdout.with_columns(pl.lit(None, dtype=pl.Float64).alias("c_base"))
    if "n_patients" not in holdout.columns:
        holdout = holdout.with_columns(pl.lit(None, dtype=pl.Int64).alias("n_patients"))
    return (holdout.filter(pl.col("c_pooled").is_not_null() & pl.col("c_transformer").is_not_null()
                           & (pl.col("n_events") >= min_test_events))
            .select(
                "scheme", "event",
                pl.col("group").replace_strict(GROUP_TO_PLOT_GROUP, default=pl.col("scheme")).alias("group"),
                pl.col("n_patients").cast(pl.Int64), pl.col("n_events").cast(pl.Int64),
                pl.col("c_pooled").cast(pl.Float64).alias("pooled_cindex"),
                pl.col("c_transformer").cast(pl.Float64).alias("transformer_cindex"),
                pl.col("c_base").cast(pl.Float64).alias("base_cindex"),
                (pl.col("c_transformer") - pl.col("c_pooled")).cast(pl.Float64).alias("delta_cindex"))
            .sort("scheme", "event"))


# --------------------------------------------------------------------------- panel b


def attention_by_note_type(note_type: pl.DataFrame) -> pl.DataFrame:
    needed = {"endpoint", "NOTE_TYPE", "notes", "note_share", "attn_rollout_share", "enrichment"}
    if note_type.is_empty() or not needed <= set(note_type.columns):
        return pl.DataFrame(schema=NOTE_TYPE_SCHEMA)
    out = _split_endpoint(note_type.drop_nulls("NOTE_TYPE")).rename(
        {"NOTE_TYPE": "note_type", "attn_rollout_share": "attention_share"})
    for col in ("patients", "mean_occlusion", "mean_abs_occlusion"):
        if col not in out.columns:
            out = out.with_columns(pl.lit(None).alias(col))
    return out.select([pl.col(c).cast(t, strict=False) for c, t in NOTE_TYPE_SCHEMA.items()])


# --------------------------------------------------------------------------- panel c


def attention_by_recency(recency: pl.DataFrame) -> pl.DataFrame:
    """Note, attention and |occlusion| shares by recency bin, each summing to 1 within an endpoint.

    ``attn_rollout_share`` in the source is attention per patient, which leaves out the share on the
    landmark prefix token; it is renormalised over the notes here so the three series are comparable.
    """
    needed = {"endpoint", "recency", "notes", "note_share", "attn_rollout_share", "mean_abs_occlusion"}
    if recency.is_empty() or not needed <= set(recency.columns):
        return pl.DataFrame(schema=RECENCY_SCHEMA)
    total_occlusion = (pl.col("notes") * pl.col("mean_abs_occlusion")).sum().over("endpoint")
    out = _split_endpoint(recency).with_columns(
        pl.int_range(pl.len()).over("endpoint").alias("recency_order"),   # rows are saved in bin order
        (pl.col("attn_rollout_share") / pl.col("attn_rollout_share").sum().over("endpoint")).alias("attention_share"),
        pl.when(total_occlusion > 0).then(pl.col("notes") * pl.col("mean_abs_occlusion") / total_occlusion)
        .otherwise(None).alias("occlusion_share"),
    )
    return out.select([pl.col(c).cast(t, strict=False) for c, t in RECENCY_SCHEMA.items()])


# --------------------------------------------------------------------------- panel d


def load_note_tables(directory: str, landmark: float = LANDMARK) -> pl.DataFrame:
    """The newest cached note table of each endpoint at ``landmark`` (empty frame when there is none)."""
    files = sorted(glob.glob(os.path.join(directory, f"notes_*_lm{landmark:g}_*.parquet")),
                   key=os.path.getmtime, reverse=True)
    chosen = {}
    for path in files:
        head = pl.read_parquet(path, columns=["scheme", "event_name"], n_rows=1)
        if head.height:
            chosen.setdefault(f"{head['scheme'][0]}:{head['event_name'][0]}", path)
    if not chosen:
        return pl.DataFrame()
    frames = [pl.read_parquet(path).with_columns(pl.lit(key).alias("endpoint")) for key, path in chosen.items()]
    return pl.concat(frames, how="diagonal_relaxed")


def case_timelines(notes: pl.DataFrame, endpoint: str = CASE_ENDPOINT, n_cases: int = N_CASES,
                   min_notes: int = CASE_MIN_NOTES) -> pl.DataFrame:
    """Per-note rows of the highest-risk event patients of ``endpoint``, relabelled case 1..n."""
    if notes.is_empty():
        return pl.DataFrame(schema=CASE_SCHEMA)
    sub = notes.filter(pl.col("endpoint") == endpoint)
    patients = (sub.group_by("patient_id").agg(pl.col("log_risk", "notes_effect", "event", "n_notes").first())
                .filter((pl.col("event") == 1) & (pl.col("n_notes") >= min_notes))
                .sort(["log_risk", "patient_id"], descending=[True, False]).head(n_cases)
                .with_row_index("case", offset=1))
    if patients.is_empty():
        return pl.DataFrame(schema=CASE_SCHEMA)
    note_type = pl.col("NOTE_TYPE") if "NOTE_TYPE" in sub.columns else pl.lit(None, dtype=pl.String)
    return (sub.join(patients.select("patient_id", "case"), on="patient_id", how="inner")
            .select(
                "endpoint", pl.col("case").cast(pl.Int64), pl.col("n_notes").cast(pl.Int64), "log_risk",
                "notes_effect", (-pl.col("days_before_landmark")).alias("days_from_landmark"), "occlusion",
                pl.col("attn_rollout").alias("attention"), pl.col("attn_last").alias("attention_last_layer"),
                note_type.fill_null("Unknown").alias("note_type"))
            .sort("case", "days_from_landmark")
            .select([pl.col(c).cast(t, strict=False) for c, t in CASE_SCHEMA.items()]))


# --------------------------------------------------------------------------- entry point


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tag", default=DEFAULT_TAG)
    p.add_argument("--comparison-dir", default=None)
    p.add_argument("--attention-dir", default=None)
    p.add_argument("--case-endpoint", default=CASE_ENDPOINT)
    p.add_argument("--n-cases", type=int, default=N_CASES)
    args = p.parse_args(argv)
    cmp_dir = args.comparison_dir or comparison_dir(args.tag)
    att_dir = args.attention_dir or attention_dir(args.tag)

    save_figure_data(transformer_vs_pooled(_read(os.path.join(cmp_dir, "holdout_aligned.csv"))),
                     "fig5_transformer_vs_pooled.csv")
    save_figure_data(attention_by_note_type(_read(os.path.join(att_dir, "note_type_summary.csv"))),
                     "fig5_attention_note_type.csv")
    save_figure_data(attention_by_recency(_read(os.path.join(att_dir, "recency_summary.csv"))),
                     "fig5_attention_recency.csv")
    save_figure_data(case_timelines(load_note_tables(att_dir), args.case_endpoint, args.n_cases),
                     "fig5_case_timelines.csv")


if __name__ == "__main__":
    main()
