"""Diagnostic matplotlib figures for the note transformer, drawn from the saved analysis tables.

The manuscript figure is ``R/plot_figure_5.R`` (data from ``figures/prep/figure5.py``). The figures
here show every endpoint and landmark and are for checking a sweep, not for publication.
Reads only; trains and scores nothing.

* ``python -m pipelines.note_transformer.compare_pooled``    -> ``results/note_transformer_comparison/<tag>/*.csv``
* ``python -m pipelines.note_transformer.analyze_attention`` -> ``results/note_transformer_attention/<tag>/``
  (``notes_*.parquet`` per endpoint plus summary CSVs)

    python -m pipelines.note_transformer.transformer_figures     # -> <FIGURE_ROOT>/note_transformer/<tag>/

Each ``fig_*`` function takes the loaded tables and returns a matplotlib figure, or ``None`` when its
input is missing or empty, so a figure whose tables have not been written yet is skipped, not failed.
"""

from __future__ import annotations

import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import TwoSlopeNorm

from pipelines.note_transformer import attention as att

POOLED_COLOR, TRANSFORMER_COLOR, NEUTRAL = "#257de0", "#f47230", "#9c9c9c"
ATTN_COLOR, OCCL_COLOR = TRANSFORMER_COLOR, POOLED_COLOR
INK, INK_2 = "#191919", "#666666"
POOLED_COL, TRANSFORMER_COL = "cox_text_oof", "transformer"   # compare_pooled.POOLED / TRANSFORMER
DEATH_MET_ORDER = ["death", "adrenalM", "boneM", "brainM", "liverM", "lungM", "nodeM", "peritonealM"]
GROUP_ORDER = ["death", "metastasis", "icd3"]

RC_PARAMS = {
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "font.size": 9,
    "lines.linewidth": 2, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
}
_MPL = tuple(int(p) for p in matplotlib.__version__.split(".")[:2])
BOX_H = {"orientation": "horizontal"} if _MPL >= (3, 10) else {"vert": False}


# --------------------------------------------------------------------------- loading


def read_csv(directory: str, name: str) -> pl.DataFrame:
    path = os.path.join(directory, name)
    if not os.path.exists(path):
        return pl.DataFrame()
    return pl.read_csv(path, infer_schema_length=None)


def load_comparison(directory: str) -> dict[str, pl.DataFrame]:
    """The CSVs written by ``compare_pooled`` (missing files give empty frames)."""
    names = {"holdout": "holdout_aligned.csv", "boot": "bootstrap_death_met.csv",
             "wide": "endpoint_landmark_c_index.csv", "chapters": "icd3_chapter_summary.csv",
             "by_landmark": "summary_by_group_landmark.csv"}
    return {k: read_csv(directory, v) for k, v in names.items()}


def load_attention(directory: str, landmark: float = 0.0) -> dict[str, pl.DataFrame]:
    """The note tables and summary CSVs written by ``analyze_attention``.

    When an endpoint has note tables from several settings (patients, seed, split), the newest file at
    ``landmark`` is used and the others are listed in ``files``.
    """
    files = sorted(glob.glob(os.path.join(directory, f"notes_*_lm{landmark:g}_*.parquet")),
                   key=os.path.getmtime, reverse=True)
    chosen, used = {}, []
    for path in files:
        head = pl.read_parquet(path, columns=["scheme", "event_name"], n_rows=1)
        if head.is_empty():
            continue
        key = f"{head['scheme'][0]}:{head['event_name'][0]}"
        used.append({"endpoint": key, "file": os.path.basename(path), "used": key not in chosen})
        chosen.setdefault(key, path)
    notes = (pl.concat([pl.read_parquet(p) for p in chosen.values()], how="vertical_relaxed")
             .with_columns(pl.concat_str(["scheme", "event_name"], separator=":").alias("endpoint"))
             if chosen else pl.DataFrame())
    return {"notes": notes, "files": pl.DataFrame(used),
            "recency": read_csv(directory, "recency_summary.csv"),
            "note_type": read_csv(directory, "note_type_summary.csv")}


def endpoint_order(endpoints) -> list[str]:
    """death, the mets in a fixed order, then anything else alphabetically."""
    rank = {f"death_met:{e}": i for i, e in enumerate(DEATH_MET_ORDER)}
    return sorted(set(endpoints), key=lambda k: (rank.get(k, len(rank)), k))


def short(key: str) -> str:
    return key.split(":", 1)[-1]


def save_fig(fig, name: str, out_dir: str, formats=("png", "pdf")) -> list[str]:
    """Write ``<out_dir>/<fmt>/<name>.<fmt>`` (same layout as config.PNG_OUT_DIR / PDF_OUT_DIR)."""
    paths = []
    for fmt in formats:
        os.makedirs(os.path.join(out_dir, fmt), exist_ok=True)
        path = os.path.join(out_dir, fmt, f"{name}.{fmt}")
        fig.savefig(path)
        paths.append(path)
    return paths


# --------------------------------------------------------------------------- pooled vs transformer


def fig_holdout_scatter(holdout: pl.DataFrame, min_events: int = 10):
    if holdout.is_empty() or "c_transformer" not in holdout.columns:
        return None
    ok = holdout.filter(pl.col("c_transformer").is_not_null() & pl.col("c_pooled").is_not_null()
                        & (pl.col("n_events") >= min_events))
    if ok.is_empty():
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metric, label in ((axes[0], "c", "Harrell C"), (axes[1], "auc", "mean AUC(t)")):
        sub = ok.filter(pl.col(f"{metric}_transformer").is_not_null() & pl.col(f"{metric}_pooled").is_not_null())
        if sub.is_empty():
            ax.set_visible(False)
            continue
        x, y = sub[f"{metric}_pooled"].to_numpy(), sub[f"{metric}_transformer"].to_numpy()
        lims = [min(x.min(), y.min()) - 0.02, max(x.max(), y.max()) + 0.02]
        ax.plot(lims, lims, color=NEUTRAL, lw=1)
        icd = (sub["group"] == "icd3").to_numpy()
        ax.scatter(x[icd], y[icd], s=40, color=TRANSFORMER_COLOR, alpha=0.6, edgecolors="white",
                   linewidths=0.8, label="ICD-3 codes")
        ax.scatter(x[~icd], y[~icd], s=70, color=POOLED_COLOR, edgecolors="white", linewidths=1.5,
                   label="death / metastases", zorder=3)
        for name, xi, yi in zip(sub["event"].to_list(), x, y):
            if name == "death":
                ax.annotate(name, (xi, yi), xytext=(6, -10), textcoords="offset points", color=INK_2)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Pooled Cox text, {label}")
        ax.set_ylabel(f"Transformer, {label}")
        ax.set_title(f"{label}: transformer higher in {int((y > x).sum())}/{len(x)}", loc="left")
    axes[0].legend(loc="lower right")
    fig.suptitle(f"Aligned hold-out: Cox 20% test patients, landmark 0 (≥ {min_events} test events)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def fig_death_met_forest(boot: pl.DataFrame, landmark: float = 0.0):
    if boot.is_empty() or "delta_vs_pooled_lo" not in boot.columns:
        return None
    head = boot.filter((pl.col("landmark") == landmark) & pl.col("delta_vs_pooled_lo").is_not_null()
                       ).sort("delta_vs_pooled")
    if head.is_empty():
        return None
    fig, ax = plt.subplots(figsize=(7, 0.45 * max(head.height, 3) + 1.2))
    y = np.arange(head.height)
    ax.axvline(0, color=NEUTRAL, lw=1)
    ax.hlines(y, head["delta_vs_pooled_lo"].to_numpy(), head["delta_vs_pooled_hi"].to_numpy(),
              color=TRANSFORMER_COLOR, lw=2)
    ax.plot(head["delta_vs_pooled"].to_numpy(), y, "o", ms=8, color=TRANSFORMER_COLOR, mec="white", mew=2)
    ax.set_yticks(y, head["event"].to_list())
    ax.set_xlabel("C-index difference, transformer − pooled (95% bootstrap CI)")
    ax.set_title(f"Death and metastases, within Cox folds, landmark {landmark:g}", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fig_icd3_scatter(wide: pl.DataFrame, landmark: float = 0.0, min_events: int = 10):
    if wide.is_empty() or "delta_vs_pooled" not in wide.columns:
        return None
    icd = wide.filter((pl.col("group") == "icd3") & (pl.col("landmark") == landmark)
                      & pl.col("delta_vs_pooled").is_not_null() & (pl.col("n_events") >= min_events))
    if icd.is_empty():
        return None
    x, y = icd[POOLED_COL].to_numpy(), icd[TRANSFORMER_COL].to_numpy()
    n_better = int((y > x).sum())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    lims = [min(x.min(), y.min()) - 0.02, max(x.max(), y.max()) + 0.02]
    ax.plot(lims, lims, color=NEUTRAL, lw=1)
    ax.scatter(x, y, s=40, color=TRANSFORMER_COLOR, alpha=0.75, edgecolors="white", linewidths=0.8)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_xlabel("Pooled Cox text C-index")
    ax.set_ylabel("Transformer C-index")
    ax.set_title(f"{icd.height} ICD-3 codes: transformer higher in {n_better} ({n_better / icd.height:.0%})",
                 loc="left")
    ax = axes[1]
    ax.axhline(0, color=NEUTRAL, lw=1)
    n_ev = icd["n_events"].to_numpy()
    ax.scatter(n_ev, icd["delta_vs_pooled"].to_numpy(), s=40, color=TRANSFORMER_COLOR, alpha=0.75,
               edgecolors="white", linewidths=0.8)
    if n_ev.max() >= 10 * n_ev.min():
        from matplotlib.ticker import ScalarFormatter
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Events among compared test patients (log scale)")
    else:
        ax.set_xlabel("Events among compared test patients")
    ax.set_ylabel("Transformer − pooled C-index")
    ax.set_title("Difference by endpoint size", loc="left")
    fig.suptitle(f"Within Cox folds, landmark {landmark:g}", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def fig_icd3_chapters(chapters: pl.DataFrame, landmark: float = 0.0):
    if chapters.is_empty() or "median_delta" not in chapters.columns:
        return None
    chapters = chapters.sort("median_delta")
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * chapters.height + 1.2))
    yy = np.arange(chapters.height)
    ax.axvline(0, color=NEUTRAL, lw=1)
    ax.hlines(yy, chapters["q25_delta"].to_numpy(), chapters["q75_delta"].to_numpy(), color=TRANSFORMER_COLOR, lw=2)
    ax.plot(chapters["median_delta"].to_numpy(), yy, "o", ms=8, color=TRANSFORMER_COLOR, mec="white", mew=2)
    ax.set_yticks(yy, [f"{c}  (n={n})" for c, n in zip(chapters["chapter"], chapters["n_endpoints"])])
    ax.set_xlabel("Transformer − pooled C-index: median and IQR across codes")
    ax.set_title(f"ICD-3 codes by ICD-10 chapter, landmark {landmark:g}", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fig_landmark_trend(by_landmark: pl.DataFrame):
    if by_landmark.is_empty() or "median_delta" not in by_landmark.columns:
        return None
    groups = [g for g in GROUP_ORDER if g in by_landmark["group"].to_list()]
    if not groups:
        return None
    fig, axes = plt.subplots(1, len(groups), figsize=(3.8 * len(groups), 3.6), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        sub = by_landmark.filter(pl.col("group") == g).sort("landmark")
        lm = sub["landmark"].to_numpy()
        ax.axhline(0, color=NEUTRAL, lw=1)
        if sub["n_endpoints"].max() > 1:
            ax.fill_between(lm, sub["q25_delta"].to_numpy(), sub["q75_delta"].to_numpy(),
                            color=TRANSFORMER_COLOR, alpha=0.15, lw=0)
        ax.plot(lm, sub["median_delta"].to_numpy(), "-o", color=TRANSFORMER_COLOR, ms=8, mec="white", mew=2)
        ax.set_xticks(lm)
        ax.set_xlabel("Landmark (days from first treatment)")
        ax.set_title(f"{g} (n = {int(sub['n_endpoints'].max())})", loc="left")
    axes[0][0].set_ylabel("Transformer − pooled C-index (median, IQR)")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- attention


def patient_table(notes: pl.DataFrame) -> pl.DataFrame:
    return (notes.group_by(["endpoint", "patient_id"])
            .agg(pl.col("log_risk", "log_risk_no_notes", "notes_effect", "prefix_attn_last",
                        "prefix_attn_rollout", "time", "event", "n_notes").first()))


def fig_notes_effect(notes: pl.DataFrame):
    if notes.is_empty():
        return None
    patients = patient_table(notes)
    order = endpoint_order(patients["endpoint"].to_list())
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(order) + 1))
    for i, key in enumerate(order):
        for offset, ev, color in ((-0.17, 1, ATTN_COLOR), (0.17, 0, NEUTRAL)):
            vals = patients.filter((pl.col("endpoint") == key) & (pl.col("event") == ev))["notes_effect"].to_numpy()
            if not len(vals):
                continue
            bp = ax.boxplot(vals, positions=[i + offset], widths=0.28, showfliers=False, patch_artist=True,
                            medianprops={"color": INK, "linewidth": 1.5}, **BOX_H)
            bp["boxes"][0].set(facecolor=color, edgecolor=color, alpha=0.75)
            for part in ("whiskers", "caps"):
                for line in bp[part]:
                    line.set(color=color, linewidth=1)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_yticks(range(len(order)), [short(k) for k in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel("log-risk(all notes) − log-risk(no notes)")
    ax.set_title("Effect of the notes on each prediction, by outcome", loc="left")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ATTN_COLOR, alpha=0.75),
                       plt.Rectangle((0, 0), 1, 1, color=NEUTRAL, alpha=0.75)],
              labels=["event", "no event"], loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def fig_recency(recency: pl.DataFrame, ncol: int = 4):
    if recency.is_empty() or "attn_rollout_share" not in recency.columns:
        return None
    order = endpoint_order(recency["endpoint"].to_list())
    ncol = min(ncol, len(order))
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(2 * nrow, ncol, figsize=(3.2 * ncol, 2.4 * 2 * nrow), squeeze=False)
    for i, key in enumerate(order):
        r, c = divmod(i, ncol)
        rec = recency.filter(pl.col("endpoint") == key)   # rows saved in recency order
        x = np.arange(rec.height)
        labels = rec["recency"].cast(pl.Utf8).to_list()
        ax = axes[2 * r, c]
        ax.bar(x - 0.2, rec["note_share"], width=0.38, color=NEUTRAL, label="share of notes")
        ax.bar(x + 0.2, rec["attn_rollout_share"], width=0.38, color=ATTN_COLOR, label="share of attention")
        ax.set_title(short(key))
        ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=7)
        if c == 0:
            ax.set_ylabel("share")
        ax2 = axes[2 * r + 1, c]
        ax2.bar(x, rec["mean_abs_occlusion"], width=0.6, color=OCCL_COLOR)
        ax2.set_xticks(x, labels, rotation=45, ha="right", fontsize=7)
        if c == 0:
            ax2.set_ylabel("mean |occlusion|")
    for j in range(len(order), nrow * ncol):
        r, c = divmod(j, ncol)
        axes[2 * r, c].axis("off")
        axes[2 * r + 1, c].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Attention and note effect by days before the landmark", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.955), fontsize=8)
    return fig


def fig_note_type_enrichment(note_type: pl.DataFrame):
    if note_type.is_empty() or "enrichment" not in note_type.columns:
        return None
    nt = note_type.drop_nulls("NOTE_TYPE").filter(pl.col("enrichment") > 0)
    if nt.is_empty():
        return None
    order = endpoint_order(nt["endpoint"].to_list())
    types = sorted(nt["NOTE_TYPE"].unique().to_list())
    grid = np.full((len(order), len(types)), np.nan)
    for row in nt.iter_rows(named=True):
        grid[order.index(row["endpoint"]), types.index(row["NOTE_TYPE"])] = np.log2(row["enrichment"])
    lim = max(0.5, float(np.nanmax(np.abs(grid))))
    fig, ax = plt.subplots(figsize=(1.4 * len(types) + 2.5, 0.42 * len(order) + 1.2))
    im = ax.imshow(grid, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for (i, j), v in np.ndenumerate(grid):
        if np.isfinite(v):
            ax.text(j, i, f"{2 ** v:.2f}×", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 * lim else INK)
    ax.set_xticks(range(len(types)), types)
    ax.set_yticks(range(len(order)), [short(k) for k in order])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="log2 attention enrichment")
    ax.set_title("Attention share / note share, by note type", loc="left")
    fig.tight_layout()
    return fig


def fig_agreement(notes: pl.DataFrame, min_notes: int = 5):
    if notes.is_empty():
        return None
    order = endpoint_order(notes["endpoint"].to_list())
    agree = {k: att.agreement(notes.filter(pl.col("endpoint") == k), min_notes=min_notes) for k in order}
    order = [k for k in order if agree[k].height]
    if not order:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.4 * len(order) + 1.3), sharey=True)
    for ax, col, title in ((axes[0], "spearman_attn_last", "last-layer attention"),
                           (axes[1], "spearman_attn_rollout", "attention rollout")):
        data = [agree[k][col].drop_nans().drop_nulls().to_numpy() for k in order]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.55,
                        medianprops={"color": INK, "linewidth": 1.5}, **BOX_H)
        for box in bp["boxes"]:
            box.set(facecolor=ATTN_COLOR, edgecolor=ATTN_COLOR, alpha=0.7)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("per-patient Spearman ρ with |occlusion|")
        ax.set_title(title, loc="left")
    axes[0].set_yticks(range(1, len(order) + 1), [short(k) for k in order])
    axes[0].set_ylim(len(order) + 0.5, 0.5)
    fig.suptitle(f"Does attention point at the influential notes? (patients with ≥ {min_notes} notes)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def fig_case_timelines(notes: pl.DataFrame, endpoint: str, n_cases: int = 3, min_notes: int = 5,
                       landmark: float = 0.0):
    """Highest-risk event patients of one endpoint: occlusion stems, dot size = rollout attention.

    Patient IDs are replaced by "case 1..n" so the figure can leave the cluster.
    """
    if notes.is_empty():
        return None
    patients = patient_table(notes.filter(pl.col("endpoint") == endpoint))
    cases = (patients.filter((pl.col("event") == 1) & (pl.col("n_notes") >= min_notes))
             .sort("log_risk", descending=True).head(n_cases)["patient_id"].to_list())
    if not cases:
        return None
    fig, axes = plt.subplots(len(cases), 1, figsize=(10, 2.3 * len(cases)), squeeze=False, sharex=True)
    for n, (ax, pid) in enumerate(zip(axes[:, 0], cases), start=1):
        g = notes.filter((pl.col("endpoint") == endpoint) & (pl.col("patient_id") == pid)).sort("position")
        x = -g["days_before_landmark"].to_numpy()
        occ = g["occlusion"].to_numpy()
        colors = np.where(occ > 0, ATTN_COLOR, OCCL_COLOR)
        ax.vlines(x, 0, occ, color=colors, linewidth=1.2)
        ax.scatter(x, occ, s=20 + 600 * g["attn_rollout"].to_numpy(), color=colors, edgecolor="white",
                   linewidth=1, zorder=3)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        p = patients.filter(pl.col("patient_id") == pid).row(0, named=True)
        ax.set_title(f"case {n}: log-risk {p['log_risk']:.2f} (notes effect {p['notes_effect']:+.2f}), "
                     f"{p['n_notes']} notes", fontsize=9, loc="left")
        ax.set_ylabel("occlusion")
    axes[-1, 0].set_xlabel(f"days relative to landmark {landmark:g}")
    fig.suptitle(f"{short(endpoint)}: notes behind the highest-risk event patients' scores "
                 "(up = raises risk; dot size = attention)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- command line


def main(argv=None) -> int:
    import argparse

    from config import FIGURE_ROOT
    from pipelines.note_transformer.analyze_attention import DEFAULT_TAG, attention_dir
    from pipelines.note_transformer.compare_pooled import comparison_dir

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tag", default=DEFAULT_TAG)
    p.add_argument("--landmark", type=float, default=0.0)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    matplotlib.use("Agg")
    plt.rcParams.update(RC_PARAMS)
    out_dir = args.out_dir or os.path.join(FIGURE_ROOT, "note_transformer", args.tag)
    cmp, attn = load_comparison(comparison_dir(args.tag)), load_attention(attention_dir(args.tag), args.landmark)
    notes = attn["notes"]
    case_endpoint = endpoint_order(notes["endpoint"].to_list())[0] if not notes.is_empty() else None
    figures = {
        "holdout_aligned_scatter": fig_holdout_scatter(cmp["holdout"]),
        "within_folds_death_met_forest": fig_death_met_forest(cmp["boot"], args.landmark),
        "within_folds_icd3_scatter": fig_icd3_scatter(cmp["wide"], args.landmark),
        "within_folds_icd3_chapters": fig_icd3_chapters(cmp["chapters"], args.landmark),
        "within_folds_by_landmark": fig_landmark_trend(cmp["by_landmark"]),
        "attention_notes_effect": fig_notes_effect(notes),
        "attention_recency": fig_recency(attn["recency"]),
        "attention_note_type": fig_note_type_enrichment(attn["note_type"]),
        "attention_occlusion_agreement": fig_agreement(notes),
        "attention_case_timelines": (fig_case_timelines(notes, case_endpoint, landmark=args.landmark)
                                     if case_endpoint else None),
    }
    for name, fig in figures.items():
        if fig is None:
            print(f"[skip] {name}: no data")
            continue
        for path in save_fig(fig, name, out_dir):
            print(f"[saved] {path}")
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
