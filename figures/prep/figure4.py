"""Pre-compute inputs for Figure 4 (mortality-risk *dynamics*).

Patients are grouped by the SLOPE of their model-estimated mortality risk over
months 0..L, where L = SLOPE_LANDMARK_MONTHS. Each per-patient OLS slope uses
only that patient's observed landmarks (at least MIN_SLOPE_POINTS; no imputation).
The resulting landmark cohort is patients alive at L, rather than patients
selected for near-complete follow-up through a later landmark, so the figure
surfaces whose risk is *changing* (Falling / Stable / Rising) as clinical notes
accumulate over early follow-up.

Writes to FIGURE_DATA_DIR:
- fig4_trajectories_heatmap.csv        DFCI_MRN, cluster, <month columns kept>, downsampled to
                                       <= HEATMAP_ROWS_PER_CLUSTER per slope group and ordered by
                                       within-group mean risk (panel A reads this)
- fig4_km_data.csv                     DFCI_MRN, cluster, death, tt_death, stage,
                                       landmark_month  (stage = major stage I-IV for the
                                       within-stage supplement, NaN if unknown)
- fig4_cluster_severity.csv            cluster, mean_met_sites, rmst_months, pct_stage_iv,
                                       pct_ici, n_patients, mean_n_lines, mean_met_burden,
                                       mean_max_stage  (Fig 4C plots the last three plus
                                       rmst_months; the rest are retained for other readers)
- fig4_group_trajectories.csv          group, month, mean_risk, q25, q75  (per slope group +
                                       a "cohort" pseudo-group = cohort-wide average band)
- fig4_slope_by_stage.csv              stage, cluster, n_patients, mean_slope  (stage-matched
                                       breakdown: dynamics groups occur across every major stage)
- fig4_silhouette.csv                  k, silhouette  (slope-group-count justification, appendix)
"""

from __future__ import annotations

import argparse
import os
import re

# Some cluster nodes advertise more CPUs than the precompiled OpenBLAS build
# supports. Cap inherited/default thread counts before NumPy, lifelines, or
# scikit-learn initializes a BLAS runtime; otherwise OpenBLAS can segfault while
# allocating its thread metadata rather than raising a Python exception.
_BLAS_THREAD_LIMIT = 8
for _thread_var in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    try:
        _configured_threads = int(os.environ.get(_thread_var, _BLAS_THREAD_LIMIT))
    except ValueError:
        _configured_threads = _BLAS_THREAD_LIMIT + 1
    if not 1 <= _configured_threads <= _BLAS_THREAD_LIMIT:
        os.environ[_thread_var] = str(_BLAS_THREAD_LIMIT)
    else:
        os.environ.setdefault(_thread_var, str(_BLAS_THREAD_LIMIT))

import numpy as np
import polars as pl
from lifelines import KaplanMeierFitter
from lifelines.utils import restricted_mean_survival_time
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from config import FEATURE_PATH, RESULTS_PATH, SURV_PATH
from figures.io import save_figure_data
from shared.polars_utils import filter_finite_rows, finite_or_zero
from shared.stages import STAGE_ORDER, is_stage_iv, load_stage_map, normalize_stage


N_SLOPE_GROUPS = 3  # Falling / Stable / Rising risk dynamics
SLOPE_LANDMARK_MONTHS = 12  # L; set to 24 for the longer-window variant
MIN_SLOPE_POINTS = 3
DEFAULT_DECAY = 0.1
HEATMAP_ROWS_PER_CLUSTER = 500

KM_COLUMNS = ["DFCI_MRN", "cluster", "death", "tt_death", "stage", "landmark_month"]
# The Fig 4C panel displays four of these: mean_n_lines, mean_met_burden,
# rmst_months, mean_max_stage. mean_met_sites / pct_stage_iv / pct_ici are
# retained as figure data (other panels and the heatmap's full-N labels read
# this file) but are no longer plotted in 4C. mean_slope was dropped entirely:
# it restated the quantity the groups are defined on rather than describing
# their disease severity.
SEVERITY_COLUMNS = ["cluster", "mean_met_sites", "rmst_months",
                    "pct_stage_iv", "pct_ici", "n_patients",
                    "mean_n_lines", "mean_met_burden", "mean_max_stage",
                    "mean_met_sites_low", "mean_met_sites_high",
                    "pct_stage_iv_low", "pct_stage_iv_high",
                    "rmst_months_low", "rmst_months_high",
                    "mean_n_lines_low", "mean_n_lines_high",
                    "mean_met_burden_low", "mean_met_burden_high",
                    "mean_max_stage_low", "mean_max_stage_high"]
GROUP_TRAJECTORY_COLUMNS = ["group", "month", "mean_risk", "q25", "q75"]
SLOPE_BY_STAGE_COLUMNS = ["stage", "cluster", "n_patients", "mean_slope"]
SILHOUETTE_COLUMNS = ["k", "silhouette"]
MET_EVENTS = ["brainM", "boneM", "adrenalM", "liverM", "lungM", "nodeM", "peritonealM"]
RMST_TAU_MONTHS = 120  # 10-year horizon from first treatment
SILHOUETTE_K_RANGE = range(2, 9)


def _major_stage_map() -> dict[int, str] | None:
    """MRN -> major stage (I-IV) from cancer_stage_df.csv.gz's raw CANCER_STAGE
    column. None on read failure."""
    mrn_to_stage = load_stage_map()
    if mrn_to_stage is None:
        print("  slope-by-stage will be empty")
        return None
    out: dict[int, str] = {}
    for mrn, raw in mrn_to_stage.items():
        stg = normalize_stage(raw)
        if stg is not None:
            out[mrn] = stg
    return out


def _stage_iv_mrns() -> set[int] | None:
    """MRNs with raw stage value normalizing to IV. None on read failure."""
    mrn_to_stage = load_stage_map()
    if mrn_to_stage is None:
        print("  pct_stage_iv will be NaN")
        return None
    return {mrn for mrn, raw in mrn_to_stage.items() if is_stage_iv(raw)}


def _find_ici_column(cols: list[str]) -> str | None:
    """Find the PX_on_<MOA_Category> column that corresponds to ICI treatment.
    The MOA category strings come from GPT_generated_med_classes.csv (free-form),
    so match on a normalized form rather than a literal column name."""
    def _norm(s: str) -> str:
        return re.sub(r"[\s_\-]+", " ", s).strip().lower()
    for c in cols:
        bare = _norm(c.replace("PX_on_", "", 1))
        if bare in {"immune checkpoint inhibitors", "immune checkpoint inhibitor",
                    "ici", "immunotherapy"}:
            return c
    return None


def _default_trajectory_input(decay: float) -> str:
    """Canonical output path of generate_mortality_trajectories.py."""
    return os.path.join(
        RESULTS_PATH, "death_met_results", "mortality_trajectories",
        f"survival_trajectories_w_decay_param_{decay}.csv",
    )


def _scaled_trajectory_matrix(input_path: str) -> tuple[pl.DataFrame, list[str]]:
    """Load the un-imputed trajectory window and retain sufficiently observed rows.

    Returns ``(traj_sub, months_to_keep)`` for landmarks in months 0..L. Patients
    must have at least ``MIN_SLOPE_POINTS`` observed values in the window. Despite
    the historical function name, standardization now happens only after the
    per-patient slope feature is computed.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Trajectory input not found: {input_path}\n"
            "Run pipelines/trajectories/generate_mortality_trajectories.py first, "
            "or pass --input to override."
        )
    traj_df = pl.read_csv(input_path)
    monthly_cols = [c for c in traj_df.columns if c != "DFCI_MRN"]
    n_rows = len(traj_df)
    observed_colwise = {
        c: int(traj_df.select(pl.col(c).cast(pl.Float64, strict=False).is_finite().sum()).item())
        for c in monthly_cols
    }
    months_to_keep = [c for c in monthly_cols if observed_colwise[c] > 0.1 * n_rows]
    month_nums = _month_nums(months_to_keep)
    months_to_keep = [col for col, month in zip(months_to_keep, month_nums)
                      if month <= SLOPE_LANDMARK_MONTHS]
    if months_to_keep:
        non_null_counts = traj_df.select(
            pl.sum_horizontal([
                pl.col(c).cast(pl.Float64, strict=False).is_finite().cast(pl.Int64)
                for c in months_to_keep
            ]).alias("_n")
        )["_n"].to_numpy()
    else:
        non_null_counts = np.zeros(n_rows, dtype=int)
    keep_mask = non_null_counts >= MIN_SLOPE_POINTS
    traj_sub = traj_df.filter(pl.Series(keep_mask)).select(["DFCI_MRN"] + months_to_keep)
    return traj_sub, months_to_keep


def _month_nums(month_cols: list[str]) -> np.ndarray:
    """Parse the numeric month from each 'plus_<n>_months_data' column name."""
    return np.array([int(re.search(r"\d+", c).group()) for c in month_cols], dtype=float)


def _ols_slopes(traj_sub: pl.DataFrame, months_to_keep: list[str]) -> np.ndarray:
    """Per-patient OLS risk slope using each row's observed landmarks in 0..L."""
    x = _month_nums(months_to_keep)
    values = traj_sub.select(months_to_keep).to_numpy().astype(float)
    slopes = np.full(len(traj_sub), np.nan, dtype=float)
    for i, y in enumerate(values):
        mask = np.isfinite(y)
        if mask.sum() < MIN_SLOPE_POINTS:
            continue
        x_obs = x[mask]
        y_obs = y[mask]
        x_centered = x_obs - x_obs.mean()
        denom = np.sum(x_centered ** 2)
        if denom <= 0:
            continue
        slopes[i] = np.sum(x_centered * (y_obs - y_obs.mean())) / denom
    return slopes


def _cluster_trajectories(input_path: str) -> tuple[pl.DataFrame, list[str]]:
    """Group patients by risk-trajectory SLOPE (Falling / Stable / Rising).

    Returns (traj_sub with `cluster` and `slope` cols, months_to_keep). `cluster`
    is an integer 0..N-1 relabeled by ASCENDING mean slope
    (0 = most falling risk … N-1 = most rising), preserving the integer-cluster
    contract the KM / severity / heatmap code already keys on.
    """
    traj_sub, months_to_keep = _scaled_trajectory_matrix(input_path)
    if len(traj_sub) < N_SLOPE_GROUPS:
        print(f"  only {len(traj_sub)} patients survived filtering; need >= {N_SLOPE_GROUPS} "
              "for slope grouping. Emitting empty figure-data.")
        empty = pl.DataFrame(schema={c: pl.Float64 for c in ["DFCI_MRN", "cluster", "slope", *months_to_keep]})
        return empty, months_to_keep

    slopes = _ols_slopes(traj_sub, months_to_keep)
    finite = np.isfinite(slopes)
    if not finite.all():
        traj_sub = traj_sub.filter(pl.Series(finite))
        slopes = slopes[finite]
    if len(traj_sub) < N_SLOPE_GROUPS:
        print(f"  only {len(traj_sub)} patients have finite slopes; need >= {N_SLOPE_GROUPS} "
              "for slope grouping. Emitting empty figure-data.")
        empty = pl.DataFrame(schema={c: pl.Float64 for c in ["DFCI_MRN", "cluster", "slope", *months_to_keep]})
        return empty, months_to_keep
    traj_sub = traj_sub.with_columns(pl.Series("slope", slopes))

    # Cluster on the standardized 1-D slope so the Falling/Stable/Rising boundaries
    # are data-driven rather than arbitrary thresholds.
    slope_z = StandardScaler().fit_transform(slopes.reshape(-1, 1))
    raw_labels = KMeans(n_clusters=N_SLOPE_GROUPS, random_state=0, n_init=10).fit_predict(slope_z)

    # Relabel groups by ascending mean slope so cluster 0 is always most-falling.
    # Mirrors the previous ascending-mean-risk relabel; stabilizes labels across reruns.
    group_mean_slope = {k: slopes[raw_labels == k].mean() for k in np.unique(raw_labels)}
    label_order = sorted(group_mean_slope, key=group_mean_slope.get)
    relabel = {old: new for new, old in enumerate(label_order)}
    cluster_vals = [relabel[lbl] for lbl in raw_labels]
    traj_sub = traj_sub.with_columns(pl.Series("cluster", cluster_vals, dtype=pl.Int64))
    return traj_sub, months_to_keep


def _silhouette_1d(x, labels):
    """Exact Euclidean silhouette in one dimension using sums either side of each point."""
    x = np.asarray(x, dtype=float).ravel()
    own = np.zeros_like(x)
    other = np.full_like(x, np.inf)
    for label in np.unique(labels):
        here = labels == label
        z = np.sort(x[here])
        prefix = np.r_[0., np.cumsum(z)]
        i = np.searchsorted(z, x)
        dist = np.maximum(0., x * (2*i - z.size) + prefix[-1] - 2*prefix[i])
        if z.size == 1:
            own[here] = np.inf
        else:
            own[here] = dist[here] / (z.size - 1)
        other[~here] = np.minimum(other[~here], dist[~here] / z.size)
    denom = np.maximum(own, other)
    valid = (denom > 0) & np.isfinite(denom)
    result = np.zeros_like(x)
    result[valid] = (other[valid] - own[valid]) / denom[valid]
    return float(result.mean())


def _silhouette_scan(input_path: str, slopes=None) -> pl.DataFrame:
    if slopes is None:
        traj_sub, months_to_keep = _scaled_trajectory_matrix(input_path)
        slopes = _ols_slopes(traj_sub, months_to_keep)
    slopes = slopes[np.isfinite(slopes)]
    if len(slopes) <= max(SILHOUETTE_K_RANGE):
        return pl.DataFrame(schema={c: pl.Float64 for c in SILHOUETTE_COLUMNS})
    slope_z = StandardScaler().fit_transform(slopes.reshape(-1, 1))
    rows = []
    for k in SILHOUETTE_K_RANGE:
        labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(slope_z)
        rows.append({"k": int(k), "silhouette": float(_silhouette_1d(slope_z, labels))})
    return pl.DataFrame(rows).select(SILHOUETTE_COLUMNS) if rows else pl.DataFrame(schema={c: pl.Float64 for c in SILHOUETTE_COLUMNS})


def _heatmap_downsample(traj_sub: pl.DataFrame, months_to_keep: list[str],
                         rows_per_cluster: int = HEATMAP_ROWS_PER_CLUSTER) -> pl.DataFrame:
    """Within each cluster, sample at most `rows_per_cluster` patients and order
    them by within-cluster mean trajectory so the heatmap shows clean cluster
    blocks rather than an unreadable smear of 30k+ rows.

    Saved values are column-wise z-scored — each month's distribution is centered
    on 0 with unit SD across the cohort. The raw mortality
    risk varies hugely across months (e.g. by 100× near event time), washing out
    cluster structure under a single linear color scale. Z-scoring makes each
    cluster's relative-to-cohort signal pop on a diverging scale centered at 0.
    """
    if traj_sub.is_empty():
        return traj_sub.clear()

    # Panel A reads only DFCI_MRN + cluster + month columns (it treats every other
    # column as a month), so drop the per-patient `slope` helper column here.
    keep = ["DFCI_MRN", "cluster"] + list(months_to_keep)
    scaled = traj_sub.select(keep)
    # Display-only forward fill keeps the raster readable. Grouping slopes above
    # always use the original, un-imputed observations.
    display_values = scaled.select(months_to_keep).to_numpy().astype(float, copy=False)
    # Forward-fill horizontally without creating a pandas frame. Leading NaNs
    # remain NaN, matching pandas' ``ffill(axis=1)`` behavior.
    if display_values.shape[1] > 0:
        valid = ~np.isnan(display_values)
        source_col = np.where(valid, np.arange(display_values.shape[1]), 0)
        np.maximum.accumulate(source_col, axis=1, out=source_col)
        display_values = display_values[
            np.arange(display_values.shape[0])[:, None], source_col
        ]
    scaled_vals = StandardScaler().fit_transform(display_values)
    scaled = scaled.select(["DFCI_MRN", "cluster"]).with_columns([
        pl.Series(months_to_keep[i], scaled_vals[:, i]) for i in range(len(months_to_keep))
    ])

    rng = np.random.default_rng(0)
    chunks = []
    for (k,), g in scaled.group_by(["cluster"], maintain_order=True):
        if len(g) > rows_per_cluster:
            idx = rng.choice(len(g), size=rows_per_cluster, replace=False)
            g = g[idx.tolist()]
        row_mean = g.select(months_to_keep).mean_horizontal()
        g = g.with_columns(row_mean.alias("_mean")).sort("_mean").drop("_mean")
        chunks.append(g)
    return pl.concat(chunks, how="diagonal_relaxed") if chunks else scaled.clear()


def _km_data(traj_sub: pl.DataFrame) -> pl.DataFrame:
    if traj_sub.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in KM_COLUMNS})
    surv_df = pl.read_parquet(os.path.join(SURV_PATH, "death_met_surv_df.parquet"))
    out = traj_sub.select(["DFCI_MRN", "cluster"]).join(
        surv_df.select(["DFCI_MRN", "death", "tt_death"]), on="DFCI_MRN", how="inner"
    )
    out = filter_finite_rows(out, ["cluster", "death", "tt_death"]).filter(pl.col("tt_death") > 0)
    # Attach major stage (I-IV) so the Fig 4 supplement can build within-stage KM
    # curves (Stage I / Stage IV) stratified by trajectory cluster. NaN where the
    # pickle is unavailable or the MRN has no recognizable stage.
    stage_map = _major_stage_map()
    if stage_map is not None:
        stage_vals = [stage_map.get(mrn) for mrn in out["DFCI_MRN"].to_list()]
    else:
        stage_vals = [None] * out.height
    out = out.with_columns(pl.Series("stage", stage_vals, dtype=pl.Utf8))
    out = out.with_columns(pl.lit(SLOPE_LANDMARK_MONTHS).alias("landmark_month"))
    return out.select(KM_COLUMNS)


def _lines_of_therapy_map() -> pl.DataFrame | None:
    """MRN -> number of lines of therapy the patient ends up on.

    Derived from PROFILE medications, not from
    categorical_treatment_data_by_line.csv.gz: despite its name, that file is
    collapsed to one row per patient with `treatment_line` hardcoded to 1 (see
    generate_all_non_text_covariates.build_categorical_treatment_data_by_line),
    so counting lines from it would return 1 for everybody.

    NOTE: MEDICATIONS_SUMMARY carries 7 fixed drug slots per patient, so a
    patient on more than 7 antineoplastics has late lines truncated and this
    count saturates (see profile_lines' module docstring). Returns None if the
    PROFILE source is unavailable, in which case the metric is left NaN.
    """
    try:
        from pipelines.preprocessing.profile_lines import derive_lines_of_therapy
        from pipelines.preprocessing import profile_sources as ps

        lines = derive_lines_of_therapy(ps.unpivot_medications_summary())
    except Exception as e:
        print(f"  lines of therapy unavailable ({type(e).__name__}: {e}); mean_n_lines will be NaN")
        return None
    if lines.is_empty():
        return None
    per_patient = lines.group_by("DFCI_MRN").agg(pl.len().cast(pl.Float64).alias("n_lines"))
    # Report the derived distribution. A panel showing ~1.0 lines for every group
    # is the signature of a stale fig4_cluster_severity.csv (written before this
    # raw-medications derivation existed, when the count came from
    # categorical_treatment_data_by_line.csv.gz and was 1 for everybody), so print
    # enough here to tell a genuine distribution from a degenerate one.
    print(f"  lines of therapy: {lines.height} lines across "
          f"{per_patient.height} patients; per-patient median "
          f"{per_patient['n_lines'].median()} / mean "
          f"{per_patient['n_lines'].mean():.2f} / max {per_patient['n_lines'].max()}")
    return per_patient


def _met_burden_map() -> pl.DataFrame | None:
    """MRN -> pre-index metastatic burden (N_MET_SITES from met_burden_df).

    This is the BASELINE covariate built by
    generate_all_non_text_covariates.build_met_burden_df (distinct pre-index
    C77-C79 organ groups), deliberately not the post-index `n_met_sites` count
    derived from death_met_surv_df outcomes elsewhere in this module. Both are
    kept in the severity CSV under different names; do not conflate them.
    """
    path = os.path.join(FEATURE_PATH, "met_burden_df.csv.gz")
    try:
        df = pl.read_csv(path, columns=["DFCI_MRN", "N_MET_SITES"])
    except Exception as e:
        print(f"  {path} unavailable ({type(e).__name__}: {e}); mean_met_burden will be NaN")
        return None
    return df.with_columns(
        pl.col("N_MET_SITES").cast(pl.Float64, strict=False).alias("met_burden")
    ).select(["DFCI_MRN", "met_burden"])


def _max_stage_map() -> dict[int, float] | None:
    """MRN -> maximum major stage as an ordinal (I=1, II=2, III=3, IV=4).

    cancer_stage_df carries one raw stage per patient, so "maximum" is that
    patient's recorded major stage; the ordinal encoding exists so the panel can
    average it across a group. Unrecognized / in-situ / unstageable values are
    omitted rather than coerced to a number.
    """
    mrn_to_stage = _major_stage_map()
    if mrn_to_stage is None:
        print("  mean_max_stage will be NaN")
        return None
    ordinal = {stage: i + 1 for i, stage in enumerate(STAGE_ORDER)}
    return {mrn: float(ordinal[stg]) for mrn, stg in mrn_to_stage.items()}


def _cluster_severity(traj_sub: pl.DataFrame, treatment_df: pl.DataFrame) -> pl.DataFrame:
    """Per-cluster disease-severity metrics for the Fig 4C characteristics panel.

    The four metrics Fig 4C plots:
    - mean_n_lines:    mean number of lines of therapy the patient ends up on.
    - mean_met_burden: mean pre-index metastatic burden (N_MET_SITES covariate).
    - rmst_months:     cluster restricted mean survival time conditional on being
                       alive at the trajectory landmark, from that landmark to
                       RMST_TAU_MONTHS.
    - mean_max_stage:  mean maximum major stage as an ordinal (I=1 ... IV=4).

    Also retained for other readers (panel labels, supplements), not plotted in 4C:
    - mean_met_sites: mean number of distinct POST-index metastasis sites (0-7).
    - pct_stage_iv:   % of cluster patients whose raw stage normalizes to IV.
    - pct_ici:        % of cluster patients ever treated with ICI (any line).

    mean_slope is deliberately absent: it restated the quantity the groups are
    defined on rather than describing their disease severity. The per-patient
    `slope` feature itself is untouched — it still defines and orders the groups,
    and fig4_slope_by_stage.csv still reports it.

    pct_stage_iv and pct_ici are computed here rather than read from the
    cluster_composition_* CSVs because _composition() retains only the top-N
    treatments per cluster, and ICI usage typically falls outside the top 8 —
    so it gets folded into OTHER and disappears from the panel.
    """
    if traj_sub.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in SEVERITY_COLUMNS})
    surv_df = pl.read_parquet(os.path.join(SURV_PATH, "death_met_surv_df.parquet"))
    met_cols = [c for c in MET_EVENTS if c in surv_df.columns]
    keep_cols = ["DFCI_MRN", "death", "tt_death"] + met_cols
    traj_cols = ["DFCI_MRN", "cluster"] + (["slope"] if "slope" in traj_sub.columns else [])
    merged = traj_sub.select(traj_cols).join(
        surv_df.select(keep_cols), on="DFCI_MRN", how="inner",
    )
    if "slope" not in merged.columns:
        merged = merged.with_columns(pl.lit(None, dtype=pl.Float64).alias("slope"))
    if met_cols:
        # NOTE: this is a *post-index* outcome-derived count (any MET_EVENTS ever
        # observed, from death_met_surv_df), unrelated to the pre-index covariate
        # N_MET_SITES built by generate_all_non_text_covariates.build_met_burden_df
        # and used in the metburden modality. Different anatomy source, different
        # time window, different column casing — do not conflate the two.
        n_met_sites = pl.sum_horizontal([
            finite_or_zero(c).clip(upper_bound=1) for c in met_cols
        ]).alias("n_met_sites")
        merged = merged.with_columns(n_met_sites)
    else:
        merged = merged.with_columns(pl.lit(None, dtype=pl.Float64).alias("n_met_sites"))

    # Per-MRN flags for stage IV and ever-on-ICI
    stage_iv_set = _stage_iv_mrns()
    if stage_iv_set is not None:
        merged = merged.with_columns(
            pl.col("DFCI_MRN").is_in(stage_iv_set).cast(pl.Float64).alias("is_stage_iv")
        )
    else:
        merged = merged.with_columns(pl.lit(None, dtype=pl.Float64).alias("is_stage_iv"))

    # The three Fig 4C metrics sourced outside the survival frame. Each is
    # optional: a missing source leaves the column all-null, so _mean_ci returns
    # NaN and the panel renders an empty facet rather than aborting the figure.
    lines_df = _lines_of_therapy_map()
    if lines_df is not None:
        merged = merged.join(lines_df, on="DFCI_MRN", how="left")
    else:
        merged = merged.with_columns(pl.lit(None, dtype=pl.Float64).alias("n_lines"))

    burden_df = _met_burden_map()
    if burden_df is not None:
        merged = merged.join(burden_df, on="DFCI_MRN", how="left")
    else:
        merged = merged.with_columns(pl.lit(None, dtype=pl.Float64).alias("met_burden"))

    max_stage = _max_stage_map()
    if max_stage is not None:
        merged = merged.with_columns(
            pl.col("DFCI_MRN").replace_strict(
                max_stage, default=None, return_dtype=pl.Float64
            ).alias("max_stage")
        )
    else:
        merged = merged.with_columns(pl.lit(None, dtype=pl.Float64).alias("max_stage"))

    ici_col = _find_ici_column([c for c in treatment_df.columns if c.startswith("PX_on_")])
    if ici_col is not None:
        ever_ici = (treatment_df.group_by("DFCI_MRN")
                    .agg(pl.col(ici_col).max().alias("ever_ici")))
        merged = merged.join(ever_ici, on="DFCI_MRN", how="left")
        merged = merged.with_columns(finite_or_zero("ever_ici").alias("ever_ici"))
    else:
        print("  no ICI column found among PX_on_* (looked for ICI/immune checkpoint inhibitors)")
        merged = merged.with_columns(pl.lit(None, dtype=pl.Float64).alias("ever_ici"))

    rows = []
    for (k,), sub in merged.group_by(["cluster"], maintain_order=True):
        landmark = float(SLOPE_LANDMARK_MONTHS)
        valid = filter_finite_rows(sub, ["death", "tt_death"]).filter(
            (pl.col("tt_death") / 30.44) > landmark
        )
        rmst = np.nan
        rmst_low = rmst_high = np.nan
        if not valid.is_empty():
            # Reset the clock at the landmark. Using time from treatment start
            # among patients selected for survival to the landmark would bake an
            # immortal period into every group's RMST.
            valid_time = valid["tt_death"].to_numpy() / 30.44 - landmark
            valid_event = valid["death"].to_numpy()
            kmf = KaplanMeierFitter().fit(valid_time, valid_event)
            conditional_tau = max(0.0, RMST_TAU_MONTHS - landmark)
            try:
                rmst = float(restricted_mean_survival_time(kmf, t=conditional_tau))
            except Exception as e:  # pragma: no cover - defensive
                print(f"  RMST failed for cluster {k}: {e}")
                rmst = np.nan
            if np.isfinite(rmst):
                try:
                    rng = np.random.default_rng(10_000 + int(k))
                    boot = []
                    for _ in range(int(os.getenv("FIG4_BOOTSTRAP_REPS", "200"))):
                        idx = rng.integers(0, len(valid_time), len(valid_time))
                        km_boot = KaplanMeierFitter().fit(valid_time[idx], valid_event[idx])
                        boot.append(float(restricted_mean_survival_time(km_boot, t=conditional_tau)))
                    rmst_low, rmst_high = np.quantile(boot, [0.025, 0.975])
                except Exception as e:  # pragma: no cover - defensive
                    print(f"  RMST bootstrap failed for cluster {k}: {e}")
        n_sub = len(sub)
        def _mean_ci(column: str, scale: float = 1.0) -> tuple[float, float]:
            values = sub[column].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
            values = values[np.isfinite(values)]
            if values.size < 2:
                return np.nan, np.nan
            estimate = scale * float(values.mean())
            half_width = 1.96 * scale * float(values.std(ddof=1)) / np.sqrt(values.size)
            return estimate - half_width, estimate + half_width

        def _mean_or_nan(column: str) -> float:
            value = sub[column].cast(pl.Float64, strict=False).mean()
            return float(value) if value is not None else np.nan

        met_low, met_high = _mean_ci("n_met_sites")
        stage_low, stage_high = _mean_ci("is_stage_iv", scale=100.0)
        lines_low, lines_high = _mean_ci("n_lines")
        burden_low, burden_high = _mean_ci("met_burden")
        max_stage_low, max_stage_high = _mean_ci("max_stage")
        rows.append({
            "cluster": int(k),
            "mean_met_sites": float(sub["n_met_sites"].mean()) if sub["n_met_sites"].mean() is not None else np.nan,
            "rmst_months": rmst,
            "pct_stage_iv": 100.0 * float(sub["is_stage_iv"].mean()) if sub["is_stage_iv"].mean() is not None else np.nan,
            "pct_ici":      100.0 * float(sub["ever_ici"].mean()) if sub["ever_ici"].mean() is not None else np.nan,
            "mean_n_lines":    _mean_or_nan("n_lines"),
            "mean_met_burden": _mean_or_nan("met_burden"),
            "mean_max_stage":  _mean_or_nan("max_stage"),
            "n_patients": int(n_sub),
            "mean_met_sites_low": met_low, "mean_met_sites_high": met_high,
            "pct_stage_iv_low": max(0.0, stage_low) if np.isfinite(stage_low) else np.nan,
            "pct_stage_iv_high": min(100.0, stage_high) if np.isfinite(stage_high) else np.nan,
            "rmst_months_low": rmst_low, "rmst_months_high": rmst_high,
            "mean_n_lines_low": lines_low, "mean_n_lines_high": lines_high,
            "mean_met_burden_low": burden_low, "mean_met_burden_high": burden_high,
            "mean_max_stage_low": max_stage_low, "mean_max_stage_high": max_stage_high,
        })
    return pl.DataFrame(rows).select(SEVERITY_COLUMNS) if rows else pl.DataFrame(schema={c: pl.Float64 for c in SEVERITY_COLUMNS})


def _group_trajectories(traj_sub: pl.DataFrame, months_to_keep: list[str]) -> pl.DataFrame:
    """Mean raw-risk trajectory (+ IQR) per slope group and for the whole cohort.

    Long format: group, month, mean_risk, q25, q75. Group values are 0..N-1 slope
    groups plus a "cohort" pseudo-group whose row at each month is the cohort-wide
    average band (the neutral reference the Fig 4D panel draws underneath).
    """
    if traj_sub.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in GROUP_TRAJECTORY_COLUMNS})
    month_nums = _month_nums(months_to_keep)

    def _summ(df: pl.DataFrame, group_val) -> list[dict]:
        vals = df.select(months_to_keep).to_numpy().astype(float)
        return [
            {"group": group_val, "month": float(month_nums[i]),
             "mean_risk": float(np.nanmean(vals[:, i])),
             "q25": float(np.nanpercentile(vals[:, i], 25)),
             "q75": float(np.nanpercentile(vals[:, i], 75))}
            for i in range(len(months_to_keep))
        ]

    rows: list[dict] = []
    for (k,), g in traj_sub.group_by(["cluster"], maintain_order=True):
        rows.extend(_summ(g, int(k)))
    rows.extend(_summ(traj_sub, "cohort"))
    return pl.DataFrame(rows).select(GROUP_TRAJECTORY_COLUMNS) if rows else pl.DataFrame(schema={c: pl.Float64 for c in GROUP_TRAJECTORY_COLUMNS})


def _slope_by_stage(traj_sub: pl.DataFrame) -> pl.DataFrame:
    """Slope-group composition within each major stage (I-IV).

    Shows that Falling/Stable/Rising dynamics occur across every stage — i.e. the
    trajectory signal is not merely a restatement of baseline stage severity.
    Long format: stage, cluster, n_patients, mean_slope.
    """
    if traj_sub.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in SLOPE_BY_STAGE_COLUMNS})
    stage_map = _major_stage_map()
    if stage_map is None:
        return pl.DataFrame(schema={c: pl.Float64 for c in SLOPE_BY_STAGE_COLUMNS})
    d = traj_sub.select(["DFCI_MRN", "cluster"])
    if "slope" in traj_sub.columns:
        d = d.with_columns(traj_sub["slope"])
    else:
        d = d.with_columns(pl.lit(None, dtype=pl.Float64).alias("slope"))
    stage_vals = [stage_map.get(mrn) for mrn in d["DFCI_MRN"].to_list()]
    d = d.with_columns(pl.Series("stage", stage_vals, dtype=pl.Utf8))
    d = d.filter(pl.col("stage").is_in(STAGE_ORDER))
    if d.is_empty():
        return pl.DataFrame(schema={c: pl.Float64 for c in SLOPE_BY_STAGE_COLUMNS})
    out = (d.group_by(["stage", "cluster"])
           .agg([
               pl.len().alias("n_patients"),
               pl.col("slope").mean().alias("mean_slope"),
           ]))
    out = out.with_columns([
        pl.col("cluster").cast(pl.Int64),
        pl.col("n_patients").cast(pl.Int64),
    ])
    return out.select(SLOPE_BY_STAGE_COLUMNS)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY,
                        help="Trajectory decay parameter — selects the input filename")
    parser.add_argument("--input", type=str, default=None,
                        help="Override trajectory input path entirely")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = args.input or _default_trajectory_input(args.decay)
    print(f"  trajectory input: {input_path}")

    treatment_df = pl.read_csv(os.path.join(FEATURE_PATH, "categorical_treatment_data_by_line.csv.gz"))

    traj_sub, months_to_keep = _cluster_trajectories(input_path)
    save_figure_data(_heatmap_downsample(traj_sub, months_to_keep),
                     "fig4_trajectories_heatmap.csv")
    save_figure_data(_km_data(traj_sub), "fig4_km_data.csv")
    save_figure_data(_cluster_severity(traj_sub, treatment_df), "fig4_cluster_severity.csv")
    save_figure_data(_group_trajectories(traj_sub, months_to_keep),
                     "fig4_group_trajectories.csv")
    save_figure_data(_slope_by_stage(traj_sub), "fig4_slope_by_stage.csv")
    save_figure_data(_silhouette_scan(input_path, traj_sub["slope"].to_numpy()), "fig4_silhouette.csv")


if __name__ == "__main__":
    main()
