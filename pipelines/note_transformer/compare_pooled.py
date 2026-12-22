"""Pooled Cox text model vs the longitudinal note transformer, across the full-cohort sweep.

The pooled model (``cox_text_oof``) is the Cox text model over patient-level vectors: one
time-decay-weighted mean of note embeddings per note type (``time_decay_mean``, decay 0.01, notes with
integer relative day < 0, i.e. before the anchor day; ``generate_embedding_prediction_datasets``). Its
out-of-fold risk scores are fixed at the anchor. The
transformer reads each note in time order and is re-scored at each landmark with the notes
available then.

Everything here reads files the runs already wrote:

* ``<transformer root>/<tag>/test/comparison.csv``, scope ``cox_holdout`` (the headline): the transformer
  is trained on the Cox train+val patients and tested on the Cox 20% test patients, exactly the
  partition behind the Cox ``text_test.csv`` / ``base_test.csv``, and scored with the same metric code
  (Harrell's C, mean AUC(t) at the Cox evaluation times with the Cox train+val censoring reference).
  Landmark 0 only, and no paired interval: the Cox runs saved metrics, not per-patient test scores.
* the same file, scope ``within_cox_folds``: both models on the same test patients and within-Cox-fold
  pairs, using the Cox out-of-fold scores (fitted on different partitions), at every landmark.
* ``<transformer root>/<tag>/test/test_predictions.csv`` and the Cox ``*_risk_scores.csv``: used for a
  paired bootstrap of the C-index difference on that same retained pair set.

At landmark 0 both models see essentially the same notes: the pooled vector uses notes before the
anchor day, the transformer notes with ``days_from_index <= 0`` (the same, plus any note stamped exactly
at the anchor). The difference is the representation: a pooled vector against a sequence. At later landmarks the transformer also uses notes
written since the anchor, while the pooled score stays fixed. Those rows answer whether updating
helps, not which representation is better.

Run it (after the transformer sweep's ``--stage test``) to write the tables Figure 5a reads:

    python -m pipelines.note_transformer.compare_pooled            # treatment anchor, tag full_cohort
    python -m pipelines.note_transformer.compare_pooled --n-boot 0  # skip the paired bootstrap

Outputs in ``<results>/note_transformer_comparison/<tag>/``: ``sweep_status.csv``,
``holdout_aligned.csv``, ``holdout_summary.csv``, ``endpoint_landmark_c_index.csv``,
``bootstrap_death_met.csv``, ``icd3_chapter_summary.csv``, ``summary_by_group_landmark.csv``.
"""

import argparse
import os

import numpy as np
import polars as pl

from pipelines.note_transformer.prepare_os_inputs import MANIFEST_NAME, default_inputs_dir, transformer_root
from pipelines.note_transformer.run_os_transformer import (
    COX_COMPARATORS,
    _stratified_c_index,
    load_cox_comparators,
    retain_comparable,
)
from anchors import ANCHORS, DEFAULT_ANCHOR
from config import REPO_ROOT, RESULTS_PATH
from schemes import full_cohort_risk_dir
from shared.concordance import pair_weighted_concordance

DEFAULT_TAG = "full_cohort"
DEFAULT_MANIFEST = os.path.join(REPO_ROOT, "slurm", "slurm_manifests", "note_transformer_tasks.tsv")
HEADLINE_LANDMARK = 0.0
MIN_TEST_EVENTS = 10
SEED = 20261207


def comparison_dir(tag: str = DEFAULT_TAG, anchor: str = DEFAULT_ANCHOR) -> str:
    """Where the comparison tables of one sweep live (the treatment anchor keeps the bare path)."""
    name = tag if anchor == DEFAULT_ANCHOR else f"{tag}__{anchor}"
    return os.path.join(RESULTS_PATH, "note_transformer_comparison", name)

POOLED = "cox_text_oof"
BASE = "cox_base_oof"
TRANSFORMER = "transformer"
MODELS = (TRANSFORMER, POOLED, BASE)

# ICD-10 chapters by 3-character code range (inclusive).
ICD10_CHAPTERS = [
    ("A00", "B99", "I Infectious"), ("C00", "D49", "II Neoplasms"), ("D50", "D89", "III Blood/immune"),
    ("E00", "E89", "IV Endocrine/metabolic"), ("F01", "F99", "V Mental/behavioural"),
    ("G00", "G99", "VI Nervous system"), ("H00", "H59", "VII Eye"), ("H60", "H95", "VIII Ear"),
    ("I00", "I99", "IX Circulatory"), ("J00", "J99", "X Respiratory"), ("K00", "K95", "XI Digestive"),
    ("L00", "L99", "XII Skin"), ("M00", "M99", "XIII Musculoskeletal"), ("N00", "N99", "XIV Genitourinary"),
    ("O00", "O9A", "XV Pregnancy"), ("P00", "P96", "XVI Perinatal"), ("Q00", "Q99", "XVII Congenital"),
    ("R00", "R99", "XVIII Symptoms/signs"), ("S00", "T88", "XIX Injury/poisoning"),
    ("V00", "Y99", "XX External causes"), ("Z00", "Z99", "XXI Health-service contact"),
]


def icd10_chapter(code: str) -> str:
    code = code.upper()
    for lo, hi, name in ICD10_CHAPTERS:
        if lo <= code <= hi:
            return name
    return "Other"


def endpoint_group(scheme: str, event: str) -> str:
    if scheme == "death_met":
        return "death" if event == "death" else "metastasis"
    return "icd3"


def read_endpoints(manifest_path: str) -> list[tuple[str, str]]:
    with open(manifest_path) as handle:
        return [tuple(line.rstrip("\n").split("\t")[:2]) for line in handle if line.strip()]


def run_dir(anchor: str, tag: str, scheme: str, event: str) -> str:
    return os.path.join(transformer_root(anchor, scheme, event), tag)


# --------------------------------------------------------------------------- collection


def endpoint_status(endpoints, anchor: str, tag: str) -> pl.DataFrame:
    """One row per endpoint: how far the sweep got (prepared, searching, tested)."""
    rows = []
    for scheme, event in endpoints:
        root = run_dir(anchor, tag, scheme, event)
        prepared = os.path.exists(os.path.join(
            default_inputs_dir(anchor, "text", None, scheme, event, store=True), MANIFEST_NAME))
        if os.path.exists(os.path.join(root, "test", "comparison.csv")):
            status = "tested"
        elif os.path.isdir(os.path.join(root, "search")):
            status = "search_started"
        elif prepared:
            status = "prepared_only"
        else:
            status = "not_prepared"
        rows.append({"scheme": scheme, "event": event, "group": endpoint_group(scheme, event), "status": status})
    return pl.DataFrame(rows, schema={"scheme": pl.String, "event": pl.String, "group": pl.String, "status": pl.String})


def collect_comparisons(endpoints, anchor: str, tag: str) -> pl.DataFrame:
    """Long table of the ``within_cox_folds`` rows of every tested endpoint."""
    frames = []
    for scheme, event in endpoints:
        path = os.path.join(run_dir(anchor, tag, scheme, event), "test", "comparison.csv")
        if not os.path.exists(path):
            continue
        df = pl.read_csv(path, infer_schema_length=0).filter(pl.col("evaluation_scope") == "within_cox_folds")
        frames.append(df.select(
            pl.lit(scheme).alias("scheme"), pl.lit(event).alias("event"),
            pl.col("landmark").cast(pl.Float64), "model",
            pl.col("c_index").cast(pl.Float64, strict=False),
            pl.col("n_patients").cast(pl.Int64, strict=False),
            pl.col("n_events").cast(pl.Int64, strict=False),
            pl.col("n_comparable_pairs").cast(pl.Int64, strict=False),
            "c_index_reason",
        ))
    if not frames:
        return pl.DataFrame(schema={"scheme": pl.String, "event": pl.String, "landmark": pl.Float64,
                                    "model": pl.String, "c_index": pl.Float64, "n_patients": pl.Int64,
                                    "n_events": pl.Int64, "n_comparable_pairs": pl.Int64,
                                    "c_index_reason": pl.String})
    return pl.concat(frames, how="vertical_relaxed")


HOLDOUT_MODELS = {"transformer": "transformer", "cox_text_test": "pooled", "cox_base_test": "base"}


def collect_holdout(endpoints, anchor: str, tag: str) -> pl.DataFrame:
    """One row per tested endpoint: the aligned Cox hold-out C-index and AUC(t) of each model."""
    rows = []
    for scheme, event in endpoints:
        path = os.path.join(run_dir(anchor, tag, scheme, event), "test", "comparison.csv")
        if not os.path.exists(path):
            continue
        df = pl.read_csv(path, infer_schema_length=0).filter(pl.col("evaluation_scope") == "cox_holdout")
        if df.is_empty():  # comparison written before the cox_holdout scope existed
            continue
        row = {"scheme": scheme, "event": event, "group": endpoint_group(scheme, event),
               "chapter": icd10_chapter(event) if scheme != "death_met" else "death/metastasis"}
        for r in df.iter_rows(named=True):
            name = HOLDOUT_MODELS.get(r["model"])
            if name is None:
                continue
            num = lambda v: float(v) if v not in (None, "") else None  # noqa: E731
            row[f"c_{name}"] = num(r["c_index"])
            row[f"auc_{name}"] = num(r.get("mean_auc_t"))
            if name == "transformer":
                row["n_patients"] = int(r["n_patients"]) if r["n_patients"] else None
                row["n_events"] = int(r["n_events"]) if r["n_events"] else None
                row["transformer_reason"] = r["c_index_reason"]
        rows.append(row)
    if not rows:
        return pl.DataFrame()
    out = pl.DataFrame(rows, infer_schema_length=None)
    for name in HOLDOUT_MODELS.values():
        for metric in ("c", "auc"):
            if f"{metric}_{name}" not in out.columns:
                out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"{metric}_{name}"))
    return out.with_columns(
        (pl.col("c_transformer") - pl.col("c_pooled")).alias("delta_c_vs_pooled"),
        (pl.col("auc_transformer") - pl.col("auc_pooled")).alias("delta_auc_vs_pooled"),
        (pl.col("c_transformer") - pl.col("c_base")).alias("delta_c_vs_base"),
    ).sort("scheme", "event")


def wide_table(long: pl.DataFrame) -> pl.DataFrame:
    """Endpoint x landmark rows with one C-index column per model and the paired differences.

    Within an endpoint and landmark all models share one patient and pair set, so ``n_*`` are taken
    from the transformer row.
    """
    if long.is_empty():
        return pl.DataFrame()
    counts = long.filter(pl.col("model") == TRANSFORMER).select(
        "scheme", "event", "landmark", "n_patients", "n_events", "n_comparable_pairs")
    scores = long.filter(pl.col("model").is_in(MODELS)).pivot(
        on="model", index=["scheme", "event", "landmark"], values="c_index")
    for m in MODELS:
        if m not in scores.columns:
            scores = scores.with_columns(pl.lit(None, dtype=pl.Float64).alias(m))
    out = counts.join(scores, on=["scheme", "event", "landmark"], how="left").with_columns(
        (pl.col(TRANSFORMER) - pl.col(POOLED)).alias("delta_vs_pooled"),
        (pl.col(TRANSFORMER) - pl.col(BASE)).alias("delta_vs_base"),
        (pl.col(POOLED) - pl.col(BASE)).alias("pooled_vs_base"),
        pl.struct("scheme", "event").map_elements(
            lambda r: endpoint_group(r["scheme"], r["event"]), return_dtype=pl.String).alias("group"),
        pl.struct("scheme", "event").map_elements(
            lambda r: icd10_chapter(r["event"]) if r["scheme"] != "death_met" else "death/metastasis",
            return_dtype=pl.String).alias("chapter"),
    )
    return out.sort("scheme", "event", "landmark")


# --------------------------------------------------------------------------- paired bootstrap


def comparable_frames(scheme: str, event: str, anchor: str, tag: str, risk_dir: str | None = None):
    """Per-landmark retained frames (the exact patient set behind ``within_cox_folds``)."""
    preds_path = os.path.join(run_dir(anchor, tag, scheme, event), "test", "test_predictions.csv")
    preds = pl.read_csv(preds_path, schema_overrides={
        "patient_id": pl.String, "landmark": pl.Float64, "log_risk_event": pl.Float64,
        "time_from_landmark": pl.Float64, "event": pl.Int64})
    comparators, _ = load_cox_comparators(risk_dir or full_cohort_risk_dir(scheme, event, anchor))
    if POOLED not in comparators:
        return {}, None
    out = {}
    for landmark in sorted(preds["landmark"].unique().to_list()):
        frame = preds.filter(pl.col("landmark") == landmark).select(
            "patient_id", "log_risk_event", "time_from_landmark", "event")
        frame, _, strata_col = retain_comparable(frame, comparators)
        out[float(landmark)] = frame
    return out, strata_col


def _score_columns(frame: pl.DataFrame) -> dict[str, str]:
    cols = {TRANSFORMER: "log_risk_event"}
    for model, (prefix, _) in COX_COMPARATORS.items():
        if f"{prefix}_score" in frame.columns:
            cols[model] = f"{prefix}_score"
    return cols


def paired_bootstrap(frame: pl.DataFrame, strata_col: str | None, n_boot: int = 200, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    """Paired percentile bootstrap of C-index differences on one landmark's retained patients.

    Patients are resampled with replacement within their Cox-fold stratum, so every replicate keeps
    the stratum sizes, and all models are scored on the same replicate. The two-sided p-value is
    ``2 * min(P(delta <= 0), P(delta >= 0))`` over replicates (descriptive; floor ``1 / n_boot``).
    """
    cols = _score_columns(frame)
    point = {m: _stratified_c_index(frame, c, strata_col)["c_index"] for m, c in cols.items()}
    out = {f"c_{m}": point[m] for m in cols}
    out.update({"n_patients": frame.height, "n_events": int(frame["event"].sum()) if frame.height else 0,
                "n_boot": 0})
    if frame.height < 2 or point.get(POOLED) is None or point.get(TRANSFORMER) is None:
        return out
    rng = np.random.default_rng(seed)
    if strata_col is None:
        groups = [np.arange(frame.height)]
    else:
        labels = frame[strata_col].to_numpy()
        groups = [np.flatnonzero(labels == g) for g in np.unique(labels)]
    times = frame["time_from_landmark"].to_numpy()
    event = frame["event"].to_numpy().astype(bool)
    risks = np.stack([frame[c].to_numpy() for c in cols.values()])
    blocks = np.zeros(frame.height, dtype=int)
    for k, group in enumerate(groups):
        blocks[group] = k
    # Bound the multiplicity matrix to 64 MiB. The RNG stream is invariant to chunk size.
    width = max(1, (64 << 20) // (8 * frame.height))
    parts = []
    for first in range(0, n_boot, width):
        weights = np.empty((min(width, n_boot - first), frame.height))
        for row in weights:
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
            row[:] = np.bincount(idx, minlength=frame.height)
        num, den, _ = pair_weighted_concordance(times, event, risks, weights, blocks)
        valid = den > 0
        parts.append(num[valid] / den[valid, None])
    values = np.concatenate(parts) if parts else np.empty((0, len(cols)))
    arr = {m: values[:, k] for k, m in enumerate(cols)}
    n_ok = len(arr[TRANSFORMER])
    out["n_boot"] = n_ok
    if n_ok == 0:
        return out
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for m in cols:
        out[f"c_{m}_lo"], out[f"c_{m}_hi"] = (float(x) for x in np.percentile(arr[m], [lo, hi]))
    for other, name in ((POOLED, "pooled"), (BASE, "base")):
        if other not in arr:
            continue
        delta = arr[TRANSFORMER] - arr[other]
        out[f"delta_vs_{name}"] = point[TRANSFORMER] - point[other]
        out[f"delta_vs_{name}_lo"], out[f"delta_vs_{name}_hi"] = (float(x) for x in np.percentile(delta, [lo, hi]))
        p = 2 * min((delta <= 0).mean(), (delta >= 0).mean())
        out[f"p_vs_{name}"] = float(max(min(p, 1.0), 1.0 / n_ok))
    return out


def bootstrap_endpoints(endpoints, anchor: str, tag: str, landmarks=None, n_boot: int = 200,
                        seed: int = 0, progress=None) -> pl.DataFrame:
    """Paired bootstrap for each tested endpoint and landmark; endpoints without files are skipped."""
    rows = []
    items = list(endpoints)
    for i, (scheme, event) in enumerate(items):
        if progress:
            progress(i, len(items), f"{scheme}:{event}")
        if not os.path.exists(os.path.join(run_dir(anchor, tag, scheme, event), "test", "test_predictions.csv")):
            continue
        frames, strata_col = comparable_frames(scheme, event, anchor, tag)
        for landmark, frame in frames.items():
            if landmarks is not None and landmark not in landmarks:
                continue
            res = paired_bootstrap(frame, strata_col, n_boot=n_boot, seed=seed)
            rows.append({"scheme": scheme, "event": event, "group": endpoint_group(scheme, event),
                         "landmark": landmark, **res})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


# --------------------------------------------------------------------------- cross-endpoint summary


def summarize_deltas(wide: pl.DataFrame, by: list[str], min_test_events: int = 10,
                     delta_col: str = "delta_vs_pooled", transformer_col: str = TRANSFORMER,
                     pooled_col: str = POOLED) -> pl.DataFrame:
    """Median / IQR of transformer - pooled across endpoints, with the win share and a signed-rank test.

    Endpoints share patients and correlated outcomes, so the p-value is descriptive, not a formal test
    of independent replicates. The column arguments select the within-fold table (default) or the
    hold-out table (``delta_c_vs_pooled``, ``c_transformer``, ``c_pooled``).
    """
    from scipy.stats import wilcoxon

    usable = wide.filter(pl.col(delta_col).is_not_null() & (pl.col("n_events") >= min_test_events))
    rows = []
    for key, g in usable.group_by(by, maintain_order=True):
        d = g[delta_col].to_numpy()
        p = float(wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d != 0) else None
        rows.append({
            **dict(zip(by, key)), "n_endpoints": len(d),
            "median_transformer": float(np.median(g[transformer_col].to_numpy())),
            "median_pooled": float(np.median(g[pooled_col].to_numpy())),
            "median_delta": float(np.median(d)), "q25_delta": float(np.percentile(d, 25)),
            "q75_delta": float(np.percentile(d, 75)), "share_transformer_better": float((d > 0).mean()),
            "wilcoxon_p": p,
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


# --------------------------------------------------------------------------- command line


def write_tables(endpoints, anchor: str = DEFAULT_ANCHOR, tag: str = DEFAULT_TAG, out_dir: str | None = None,
                 n_boot: int = 500, seed: int = SEED, min_test_events: int = MIN_TEST_EVENTS) -> dict:
    """Collect every tested endpoint and write the comparison tables; returns ``{name: frame}``.

    Tables with nothing to report (no tested endpoint yet) are not written, and a stale copy of
    them is removed so a figure never mixes two sweeps.
    """
    out_dir = out_dir or comparison_dir(tag, anchor)
    os.makedirs(out_dir, exist_ok=True)
    tables = {"sweep_status": endpoint_status(endpoints, anchor, tag)}

    holdout = collect_holdout(endpoints, anchor, tag)
    tables["holdout_aligned"] = holdout
    if not holdout.is_empty():
        ok = holdout.filter(pl.col("c_transformer").is_not_null() & pl.col("c_pooled").is_not_null())
        parts = [
            summarize_deltas(ok, ["group"], min_test_events, "delta_c_vs_pooled", "c_transformer", "c_pooled")
            .with_columns(pl.lit("Harrell C").alias("metric")),
            summarize_deltas(ok.filter(pl.col("delta_auc_vs_pooled").is_not_null()), ["group"], min_test_events,
                             "delta_auc_vs_pooled", "auc_transformer", "auc_pooled")
            .with_columns(pl.lit("mean AUC(t)").alias("metric")),
        ]
        parts = [x for x in parts if "group" in x.columns]
        tables["holdout_summary"] = pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()

    wide = wide_table(collect_comparisons(endpoints, anchor, tag))
    tables["endpoint_landmark_c_index"] = wide
    if not wide.is_empty():
        chapters = summarize_deltas(
            wide.filter((pl.col("group") == "icd3") & (pl.col("landmark") == HEADLINE_LANDMARK)),
            ["chapter"], min_test_events)
        tables["icd3_chapter_summary"] = chapters.sort("median_delta") if not chapters.is_empty() else chapters
        by_landmark = summarize_deltas(wide, ["group", "landmark"], min_test_events)
        tables["summary_by_group_landmark"] = (by_landmark.sort("group", "landmark")
                                               if not by_landmark.is_empty() else by_landmark)
        if n_boot > 0:
            headline = [(s, e) for s, e in endpoints if s == "death_met"]
            tables["bootstrap_death_met"] = bootstrap_endpoints(headline, anchor, tag, n_boot=n_boot, seed=seed)

    for name in ("sweep_status", "holdout_aligned", "holdout_summary", "endpoint_landmark_c_index",
                 "icd3_chapter_summary", "summary_by_group_landmark", "bootstrap_death_met"):
        path = os.path.join(out_dir, f"{name}.csv")
        frame = tables.get(name)
        if frame is None or frame.is_empty():
            if os.path.exists(path) and not (name == "bootstrap_death_met" and n_boot <= 0):
                os.remove(path)
            continue
        frame.write_csv(path)
        print(f"[wrote] {path}  ({frame.height:,} rows)")
    return tables


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--anchor", choices=sorted(ANCHORS), default=DEFAULT_ANCHOR)
    p.add_argument("--tag", default=DEFAULT_TAG, help="run tag of the sweep (default: full_cohort)")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST, help="<scheme>\\t<event> per line")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--n-boot", type=int, default=500, help="paired-bootstrap replicates for death/mets (0 = skip)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--min-test-events", type=int, default=MIN_TEST_EVENTS)
    args = p.parse_args(argv)
    if not os.path.exists(args.manifest):
        raise FileNotFoundError(f"{args.manifest} not found; generate it with "
                                "`python -m pipelines.note_transformer.full_cohort_plan manifest`")
    endpoints = read_endpoints(args.manifest)
    tables = write_tables(endpoints, args.anchor, args.tag, args.out_dir, args.n_boot, args.seed,
                          args.min_test_events)
    status = tables["sweep_status"]
    counts = status.group_by("status").len().sort("status")
    print(f"{len(endpoints)} endpoints: " + ", ".join(f"{n} {s}" for s, n in counts.iter_rows()))
    if tables["holdout_aligned"].is_empty():
        print("No endpoint has aligned hold-out rows yet; run `run_os_transformer --stage test` first.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
