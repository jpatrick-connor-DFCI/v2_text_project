"""Build the per-scheme survival tables and pooled-embedding prediction frames.

    python -m pipelines.preprocessing.generate_embedding_prediction_datasets --anchor treatment
    python -m pipelines.preprocessing.generate_embedding_prediction_datasets --anchor sequencing

Time zero is the chosen anchor (see anchors.py). Endpoint times are re-derived from the
anchor date, and only notes dated before it are pooled into the text features.

At-risk rule
------------
Every endpoint is a *first incident* event. A patient with a record of the endpoint on or
before the anchor (a diagnosis code, a phecode, or a metastasis at that site) is not at risk
of it: their `<event>` and `tt_<event>` are null, which removes them from that endpoint's
cohort and no other. Everyone else has the event at their first post-anchor record within
follow-up, or is censored at death/last contact. `<scheme>_at_risk_summary.csv` records, per
endpoint, how many patients were excluded, how many remained at risk and how many had the
event. Endpoints need at least 100 incident events to be kept.

Metastasis endpoints are stricter. A metastasis at *any* site on or before the anchor removes
the patient from every metastasis endpoint (they stay in overall survival), and patients with a
primary brain cancer (`CANCER_TYPE_BRAIN`) are removed from brain metastasis (`brainM`).
"""

import argparse
import os
import re
from typing import Optional

import numpy as np
import polars as pl
from shared.embedding_store import mapped_embeddings
from tqdm import tqdm

from anchors import DEFAULT_ANCHOR, anchor_suffix, date_col, ensure_anchor, note_time_col
from config import CODE_PATH, COHORT_PATH, FEATURE_PATH, NOTES_PATH, PROCESSED_DATA_PATH, SURV_PATH
from shared.icd10 import normalize_icd10_undotted, to_icd10_level_3, to_icd10_level_4
from shared.vte import ACUTE, classify_vte_icd, is_vte_phecode
from survival import generate_survival_embedding_df, map_incident_time_to_event
from shared.feature_tables import read_features
from shared.polars_utils import filter_finite_rows, finite_or_zero
from schemes import feature_file

# Shared columns/config
BASE_INPUT_COLS = [
    'DFCI_MRN',
    'AGE_AT_TREATMENTSTART',
    'AGE_AT_SEQUENCING',
    'GENDER',
    'first_treatment_date',
    'sequencing_date',
    'death_date',
    'last_contact_date',
    'tt_death',
    'tt_death_treatment',
    'tt_death_sequencing',
    'death',
    'eligible_treatment',
    'eligible_sequencing',
]
BASE_OUTPUT_COLS = [
    'DFCI_MRN', 'first_treatment_date', 'sequencing_date', 'last_contact_date',
    'AGE_AT_TREATMENTSTART', 'AGE_AT_SEQUENCING', 'GENDER',
]
CORE_EVENT_COLS = ['death', 'tt_death']
VTE_EVENTS = ['vte', 'vte_phecode']
NOTE_TYPES = ['Clinician', 'Imaging', 'Pathology']
MET_SITES = ['brain', 'bone', 'adrenal', 'liver', 'lung', 'node', 'peritoneal']
BRAIN_MET_EVENT = 'brainM'
BRAIN_PRIMARY_COL = 'CANCER_TYPE_BRAIN'


# Promoted to shared/icd10.py so pipelines.preprocessing.generate_all_non_text_covariates
# can reuse them without importing this heavier, later-stage module.
_normalize_icd10_undotted = normalize_icd10_undotted
_to_icd10_level_3 = to_icd10_level_3
_to_icd10_level_4 = to_icd10_level_4


def _normalize_phecode(code: str) -> Optional[str]:
    if code is None:
        return None
    code = str(code).strip()
    code = re.sub(r"[^0-9.]", "", code)
    if not code:
        return None

    if code.count('.') > 1:
        left, right = code.split('.', 1)
        code = f"{left}.{right.replace('.', '')}"

    if '.' in code:
        left, right = code.split('.', 1)
        left = left.lstrip('0') or '0'
        right = right.rstrip('0')
        return left if right == '' else f"{left}.{right}"
    return code.lstrip('0') or '0'


def _resolve_column(df: pl.DataFrame, expected: str) -> str:
    col_map = {col.strip().lower(): col for col in df.columns}
    if expected not in col_map:
        raise ValueError(f"Expected column '{expected}' not found. Available columns: {list(df.columns)}")
    return col_map[expected]


def _suffixed(filename: str, anchor: str) -> str:
    """Insert `anchor_suffix()` before the extension; `treatment` reproduces
    `filename` exactly, e.g. 'death_met_embedding_prediction_df.parquet' ->
    'death_met_embedding_prediction_df__sequencing.parquet'."""
    suffix = anchor_suffix(anchor)
    if not suffix:
        return filename
    stem, ext = os.path.splitext(filename)
    return f"{stem}{suffix}{ext}"


def _dedupe_in_order(values: list[str]) -> list[str]:
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            out.append(value)
            seen.add(value)
    return out


# ICD-10 chapter exclusions: external causes (V-Y), pregnancy (O), neoplasms (C, D00-D49)
# C77-C79 (secondary/metastatic neoplasms) are excluded here as ICD endpoint
# codes, but are deliberately consumed elsewhere: see build_met_burden_df in
# generate_all_non_text_covariates.py, which reads timestamped_icd_info.parquet
# directly and never passes through _is_excluded_icd10.
_ICD10_EXCLUDED_PREFIXES = {'V', 'W', 'X', 'Y', 'O', 'C'}


def _is_excluded_icd10(code: str) -> bool:
    """Return True if an ICD-10 code falls in an excluded chapter."""
    if not code:
        return True
    first = code[0].upper()
    if first in _ICD10_EXCLUDED_PREFIXES:
        return True
    # D00-D49 are neoplasms; D50+ are blood/immune disorders (keep those)
    if first == 'D' and len(code) >= 3:
        try:
            num = int(code[1:3])
            if num <= 49:
                return True
        except ValueError:
            pass
    return False


# Phecode range exclusions: neoplasms (140-239), pregnancy (635-677), injuries/external (800-999)
_PHECODE_EXCLUDED_RANGES = [(140, 239.99), (635, 677.99), (800, 999.99)]


def _is_excluded_phecode(code: str) -> bool:
    """Return True if a phecode falls in an excluded range."""
    if not code:
        return True
    try:
        val = float(code)
    except (ValueError, TypeError):
        return True
    return any(lo <= val <= hi for lo, hi in _PHECODE_EXCLUDED_RANGES)


def _filter_endpoint_events_by_min_post_baseline_count(
    cohort_df: pl.DataFrame,
    endpoint_events: list[str],
    min_events: int = 100,
) -> list[str]:
    kept_events = []
    for event in endpoint_events:
        tt_col = f'tt_{event}'
        if event not in cohort_df.columns or tt_col not in cohort_df.columns:
            continue

        post_baseline_events = cohort_df.filter(
            (pl.col(event) == 1) & (pl.col(tt_col) > 0)
        ).height
        if post_baseline_events >= min_events:
            kept_events.append(event)
    return kept_events


def _to_datetime(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """Parse a column to Datetime whether it's stored as a date string or
    already a temporal dtype (mirrors `pd.to_datetime(..., errors='coerce')`:
    unparseable values become null rather than raising)."""
    if dtype == pl.Utf8:
        return expr.str.to_datetime(strict=False)
    return expr.cast(pl.Datetime)


def _load_shared_inputs(anchor: str = DEFAULT_ANCHOR) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, pl.DataFrame]:
    """Load and anchor-restrict shared inputs. `base_cohort_df` is filtered to
    `eligible_<anchor>` rows (drops patients not at risk at the chosen t=0 —
    the "exclude" half of "re-anchor and exclude") and gets a `tt_death`
    column aliased from `tt_death_<anchor>` so downstream code, which is
    anchor-agnostic, keeps working unmodified. ICD event times
    (`split_ehr_icd_subset['TIME_TO_ICD']`) are re-derived here from the raw
    `START_DT` relative to the anchor's date column rather than trusting the
    treatment-anchor-locked value baked in by extract_ICD_times.py."""
    ensure_anchor(anchor)
    base_cohort_df = pl.read_parquet(os.path.join(COHORT_PATH, 'cohort_df.parquet')).select(BASE_INPUT_COLS)

    eligible_col = f'eligible_{anchor}'
    base_cohort_df = base_cohort_df.filter(pl.col(eligible_col))
    base_cohort_df = base_cohort_df.with_columns(pl.col(f'tt_death_{anchor}').alias('tt_death'))

    anchor_date_col = date_col(anchor)
    anchor_dates = base_cohort_df.select(
        "DFCI_MRN", _to_datetime(pl.col(anchor_date_col), base_cohort_df.schema[anchor_date_col]).alias("_anchor")
    )
    diagnoses = pl.read_parquet(os.path.join(COHORT_PATH, 'timestamped_icd_info.parquet'),
                                columns=["DFCI_MRN", "START_DT", "DIAGNOSIS_ICD10_CD"])
    split_ehr_icd_subset = (
        diagnoses.join(anchor_dates, on="DFCI_MRN", maintain_order="left", validate="m:1")
        .select("DFCI_MRN", "DIAGNOSIS_ICD10_CD",
                (_to_datetime(pl.col("START_DT"), diagnoses.schema["START_DT"]) - pl.col("_anchor"))
                .dt.total_days().alias("TIME_TO_ICD"))
    )

    embeddings_data = mapped_embeddings(
        os.path.join(NOTES_PATH, "full_clinical_notes_embeddings_as_array.npy.zst"), SURV_PATH)
    notes_meta = pl.read_parquet(os.path.join(NOTES_PATH, 'full_clinical_notes_embeddings_metadata.parquet'))
    return base_cohort_df, split_ehr_icd_subset, embeddings_data, notes_meta


def _prefilter_events_by_min_count(
    event_data: pl.DataFrame,
    cohort_mrns: set,
    event_col: str,
    time_col: str,
    events_to_analyze: list[str],
    min_events: int = 100,
) -> list[str]:
    """Fast pre-filter: keep only codes with >= min_events unique patients
    in the cohort who have a post-baseline (time > 0) occurrence."""
    # restrict to cohort and post-baseline
    filtered = event_data.filter(
        pl.col('DFCI_MRN').is_in(cohort_mrns) & (pl.col(time_col) > 0)
    ).unique(subset=['DFCI_MRN', event_col])
    counts_df = filtered[event_col].value_counts()
    counts = dict(zip(counts_df[event_col].to_list(), counts_df['count'].to_list())) if filtered.height else {}
    kept = [e for e in events_to_analyze if counts.get(e, 0) >= min_events]
    n_dropped = len(events_to_analyze) - len(kept)
    print(f"  Pre-filter: {len(kept)}/{len(events_to_analyze)} codes have >= {min_events} post-baseline events ({n_dropped} dropped)")
    return kept


def _prefilter_events_by_prevalence(
    event_data: pl.DataFrame,
    cohort_mrns: set,
    event_col: str,
    events_to_analyze: list[str],
    min_prevalence: float = 0.01,
) -> list[str]:
    """Keep only codes with >= min_prevalence unique-patient prevalence in the full cohort
    (any time, pre- or post-baseline)."""
    cohort_size = len(cohort_mrns)
    min_patients = max(1, int(min_prevalence * cohort_size))
    filtered = event_data.filter(pl.col('DFCI_MRN').is_in(cohort_mrns)).unique(subset=['DFCI_MRN', event_col])
    counts_df = filtered[event_col].value_counts()
    counts = dict(zip(counts_df[event_col].to_list(), counts_df['count'].to_list())) if filtered.height else {}
    kept = [e for e in events_to_analyze if counts.get(e, 0) >= min_patients]
    n_dropped = len(events_to_analyze) - len(kept)
    print(f"  Prevalence filter (>={min_prevalence:.1%}, n>={min_patients}): {len(kept)}/{len(events_to_analyze)} codes ({n_dropped} dropped)")
    return kept


AT_RISK_COLUMNS = ['event', 'n_cohort', 'n_excluded_prior', 'n_at_risk', 'n_events']


def _at_risk_row(event: str, tt: pl.Series, status: pl.Series, n_excluded: int) -> dict:
    return {
        'event': event, 'n_cohort': len(status), 'n_excluded_prior': n_excluded,
        'n_at_risk': int(status.is_not_null().sum()),
        'n_events': int(((status == 1) & (tt > 0)).sum()),
    }


def _map_events_to_columns(
    cohort_df: pl.DataFrame,
    event_data: pl.DataFrame,
    events_to_analyze: list[str],
    event_col: str,
    time_col: str,
    progress_desc: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Add `<code>` / `tt_<code>` columns for first-incident events.

    `event_data` must hold every dated record of every code, before *and* after the anchor:
    `map_incident_time_to_event` needs the pre-anchor records to find the patients who are not
    at risk (see its docstring). The returned Series are aligned row-for-row with `cohort_df`,
    so attaching them with `with_columns` is positional and safe.

    Returns the widened cohort frame and one at-risk summary row per code.
    """
    # Any prior occurrence excludes the patient, so the earliest date alone
    # determines both eligibility and the first incident time.
    compact = (
        event_data.filter(pl.col(time_col).is_not_null() & pl.col(event_col).is_in(events_to_analyze))
        .group_by("DFCI_MRN", event_col).agg(pl.col(time_col).min())
        .join(cohort_df.select("DFCI_MRN").with_row_index("_row"), on="DFCI_MRN", validate="m:1")
        .select(event_col, "_row", time_col)
    )
    by_code = compact.partition_by(event_col, as_dict=True)
    empty = compact.clear()
    censor = cohort_df["tt_death"].cast(pl.Float64).to_numpy()
    new_cols, summary = {}, []
    for event in tqdm(events_to_analyze, desc=progress_desc):
        rows = by_code.get((event,), by_code.get(event, empty))
        idx = rows["_row"].to_numpy()
        times = rows[time_col].to_numpy()
        prior = idx[times <= 0]
        seen = (times > 0) & (times <= censor[idx])
        tt = censor.copy()
        status = np.zeros(len(censor))
        tt[idx[seen]] = times[seen]
        status[idx[seen]] = 1
        tt[prior] = status[prior] = np.nan
        n_excluded = len(prior)
        tt_series = pl.Series(time_col, tt, nan_to_null=True)
        event_series = pl.Series(event, status, nan_to_null=True)
        new_cols[f'tt_{event}'] = tt_series
        new_cols[event] = event_series
        summary.append(_at_risk_row(event, tt_series, event_series, n_excluded))
    cohort_df = cohort_df.with_columns([values.alias(name) for name, values in new_cols.items()])
    return cohort_df, pl.DataFrame(summary, schema=AT_RISK_COLUMNS, orient='row') if summary else pl.DataFrame(
        schema={c: (pl.Utf8 if c == 'event' else pl.Int64) for c in AT_RISK_COLUMNS})


def _write_at_risk_summary(summary: pl.DataFrame, kept_events: list[str], filename: str) -> None:
    """Per-endpoint at-risk accounting: how many patients were excluded for a pre-anchor
    occurrence, how many remained at risk, and how many of those had the event."""
    out = summary.with_columns(pl.col('event').is_in(kept_events).alias('kept'))
    out.write_csv(os.path.join(SURV_PATH, filename))
    if out.height:
        share = out['n_excluded_prior'].sum() / max(1, out['n_cohort'].sum())
        print(f"  At-risk rule: {share:.1%} of patient-endpoint pairs excluded for a pre-anchor "
              f"occurrence -> {filename}")


def _primary_brain_mrns(anchor: str = DEFAULT_ANCHOR) -> set:
    """Patients with a primary brain cancer, by the same rule the Cox fits use
    (`slurm_array_utils.event_mask`: a non-zero, finite `CANCER_TYPE_BRAIN`)."""
    path = os.path.join(FEATURE_PATH, feature_file('cancer_type_df.csv.gz', anchor))
    types = read_features(path)
    if BRAIN_PRIMARY_COL not in types.columns:
        print(f"  Warning: {BRAIN_PRIMARY_COL} not in {path}; no primary brain cancers removed from {BRAIN_MET_EVENT}")
        return set()
    return set(types.filter(finite_or_zero(BRAIN_PRIMARY_COL) != 0)['DFCI_MRN'].to_list())


def _apply_met_exclusions(
    cohort_df: pl.DataFrame, met_events: list[str], prior_met_mrns: set, primary_brain_mrns: set,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Null every metastasis endpoint for patients with any pre-anchor metastasis, and
    `brainM` for patients with a primary brain cancer. Returns the frame and the at-risk
    summary of the metastasis endpoints after both exclusions."""
    prior = pl.col('DFCI_MRN').is_in(list(prior_met_mrns))
    brain = pl.col('DFCI_MRN').is_in(list(primary_brain_mrns))
    columns = []
    for event in met_events:
        drop = (prior | brain) if event == BRAIN_MET_EVENT else prior
        columns += [pl.when(drop).then(None).otherwise(pl.col(c)).alias(c) for c in (event, f'tt_{event}')]
    cohort_df = cohort_df.with_columns(columns)
    ids = cohort_df['DFCI_MRN']
    n_prior = int(ids.is_in(list(prior_met_mrns)).sum())
    n_brain = int((ids.is_in(list(primary_brain_mrns)) & ~ids.is_in(list(prior_met_mrns))).sum())
    rows = [{
        'event': event, 'n_cohort': cohort_df.height, 'n_excluded_prior': n_prior,
        'n_excluded_primary_brain': n_brain if event == BRAIN_MET_EVENT else 0,
        'n_at_risk': int(cohort_df[event].is_not_null().sum()),
        'n_events': int((cohort_df[event] == 1).sum()),
    } for event in met_events]
    schema = {'event': pl.Utf8, **{c: pl.Int64 for c in
              ('n_cohort', 'n_excluded_prior', 'n_excluded_primary_brain', 'n_at_risk', 'n_events')}}
    return cohort_df, pl.DataFrame(rows, schema=schema)


def _add_metastatic_events(cohort_df: pl.DataFrame, anchor: str = DEFAULT_ANCHOR,
                           primary_brain_mrns: set | None = None) -> tuple[pl.DataFrame, list[str], pl.DataFrame]:
    dfs_to_concat = [
        pl.read_csv(
            os.path.join(PROCESSED_DATA_PATH, f'clinical_to_{site}_met.csv'),
            schema_overrides={'dfci_mrn': pl.Float64},
        )
        .filter(pl.col('event') == 1)
        .select(['dfci_mrn', 'date', 'type'])
        .with_columns(pl.col('dfci_mrn').cast(pl.Int64))
        for site in MET_SITES
    ]
    met_date_df = pl.concat(dfs_to_concat, how='vertical')
    met_date_df = met_date_df.rename({'dfci_mrn': 'DFCI_MRN', 'date': 'MET_DATE', 'type': 'MET_LOCATION'})

    anchor_date_col = date_col(anchor)
    anchor_dt_col = _to_datetime(pl.col(anchor_date_col), cohort_df.schema[anchor_date_col])
    met_date_df = met_date_df.join(
        cohort_df.select("DFCI_MRN", anchor_dt_col.alias(anchor_date_col)),
        on="DFCI_MRN", maintain_order="left", validate="m:1",
    ).with_columns(
        pl.col('MET_DATE').cast(pl.Utf8).str.split(' ').list.first().str.to_datetime(strict=False),
    )
    met_date_df = met_date_df.with_columns(
        (pl.col('MET_DATE') - pl.col(anchor_date_col)).dt.total_days().alias('TIME_TO_MET')
    )
    met_date_df = met_date_df.drop_nulls(subset=['TIME_TO_MET'])
    # Pre-anchor records are kept: a patient with a metastasis on or before the anchor, at any
    # site, is not at risk of a first metastasis and is removed from every site's endpoint.

    met_events_added = sorted(met_date_df["MET_LOCATION"].drop_nulls().unique().to_list())
    cohort_df, _ = _map_events_to_columns(
        cohort_df, met_date_df, met_events_added, "MET_LOCATION", "TIME_TO_MET", "Metastatic events")
    prior_met_mrns = set(met_date_df.filter(pl.col('TIME_TO_MET') <= 0)['DFCI_MRN'].to_list())
    if primary_brain_mrns is None:
        primary_brain_mrns = _primary_brain_mrns(anchor)
    cohort_df, summary_df = _apply_met_exclusions(cohort_df, met_events_added, prior_met_mrns, primary_brain_mrns)
    n_prior = summary_df['n_excluded_prior'].max() or 0
    n_brain = summary_df['n_excluded_primary_brain'].max() or 0
    print(f"  Metastasis endpoints: {n_prior} patients with a pre-anchor metastasis excluded from all sites; "
          f"{n_brain} primary brain cancers excluded from {BRAIN_MET_EVENT}")
    return cohort_df, met_events_added, summary_df


def _write_outputs(
    cohort_df: pl.DataFrame,
    endpoint_events: list[str],
    surv_filename: str,
    embedding_filename: str,
    pooled_embedding_df: pl.DataFrame,
) -> None:
    event_cols = [event for event in endpoint_events if event in cohort_df.columns]
    event_cols = _dedupe_in_order(event_cols)
    tt_event_cols = [f'tt_{event}' for event in event_cols]

    # Always include the core survival event (death) so downstream scripts can use it
    core_cols = [c for c in CORE_EVENT_COLS if c in cohort_df.columns]
    events_data_sub = cohort_df.select(BASE_OUTPUT_COLS + core_cols + event_cols + tt_event_cols)
    events_data_sub.write_parquet(os.path.join(SURV_PATH, surv_filename))

    monthly_data = events_data_sub.join(pooled_embedding_df, on='DFCI_MRN', how='left')
    embedding_cols = [col for col in pooled_embedding_df.columns if col != 'DFCI_MRN']
    monthly_data = filter_finite_rows(monthly_data, embedding_cols)
    monthly_data.write_parquet(os.path.join(SURV_PATH, embedding_filename))


def _write_death_met_outputs(
    base_cohort_df: pl.DataFrame,
    pooled_embedding_df: pl.DataFrame,
    surv_filename: str = 'death_met_surv_df.parquet',
    embedding_filename: str = 'death_met_embedding_prediction_df.parquet',
    min_events: int = 100,
    anchor: str = DEFAULT_ANCHOR,
) -> None:
    cohort_df = base_cohort_df.clone()
    cohort_df, met_events_added, at_risk = _add_metastatic_events(cohort_df, anchor=anchor)

    met_events_added = _filter_endpoint_events_by_min_post_baseline_count(
        cohort_df, met_events_added, min_events=min_events
    )
    _write_at_risk_summary(at_risk, met_events_added, _suffixed('death_met_at_risk_summary.csv', anchor))

    event_cols = ['death'] + [event for event in met_events_added if event in cohort_df.columns]
    event_cols = _dedupe_in_order(event_cols)
    tt_event_cols = [f'tt_{event}' for event in event_cols]

    core_cols = [c for c in CORE_EVENT_COLS if c in cohort_df.columns and c not in event_cols and c not in tt_event_cols]
    events_data_sub = cohort_df.select(BASE_OUTPUT_COLS + core_cols + event_cols + tt_event_cols)
    events_data_sub.write_parquet(os.path.join(SURV_PATH, surv_filename))

    monthly_data = events_data_sub.join(pooled_embedding_df, on='DFCI_MRN', how='left')
    embedding_cols = [col for col in pooled_embedding_df.columns if col != 'DFCI_MRN']
    monthly_data = filter_finite_rows(monthly_data, embedding_cols)
    monthly_data.write_parquet(os.path.join(SURV_PATH, embedding_filename))


def _add_vte_events(
    cohort_df: pl.DataFrame, icd_df: pl.DataFrame, phe_df: pl.DataFrame,
) -> pl.DataFrame:
    """Add `vte`/`tt_vte` (first acute PE/DVT ICD-10 code after the anchor,
    `shared.vte`) and `vte_phecode`/`tt_vte_phecode` (first PE/DVT phecode
    after the anchor), censored at `tt_death` by `map_time_to_event`.

    Patients with any VTE record on or before the anchor - an acute or
    history-of ICD-10 code, or a VTE phecode - are not at risk of a first
    VTE: both events and times are set to null for them, so
    `filter_event_rows` drops them from these endpoints only. One shared
    prior-VTE set keeps both endpoints on the same at-risk population.
    `icd_df`/`phe_df` carry `TIME_TO_ICD` relative to the anchor."""
    icd = icd_df.select(
        'DFCI_MRN', 'TIME_TO_ICD',
        pl.col('_VTE_CLASS') if '_VTE_CLASS' in icd_df.columns else
        pl.col('DIAGNOSIS_ICD10_CD').map_elements(classify_vte_icd, return_dtype=pl.Utf8).alias('_VTE_CLASS'),
    ).drop_nulls(['_VTE_CLASS', 'TIME_TO_ICD'])
    phe = phe_df.filter(
        pl.col('_is_vte') if '_is_vte' in phe_df.columns else
        pl.col('PHECODE').map_elements(is_vte_phecode, return_dtype=pl.Boolean)
    ).select('DFCI_MRN', 'TIME_TO_ICD').drop_nulls('TIME_TO_ICD')

    prior_mrns = (
        pl.concat([icd.select('DFCI_MRN', 'TIME_TO_ICD'), phe])
        .filter(pl.col('TIME_TO_ICD') <= 0)['DFCI_MRN'].unique().to_list()
    )
    prior = pl.col('DFCI_MRN').is_in(prior_mrns)

    event_rows = {'vte': icd.filter(pl.col('_VTE_CLASS') == ACUTE), 'vte_phecode': phe}
    for event, rows in event_rows.items():
        tt_series, event_series, _ = map_incident_time_to_event(rows, cohort_df, 'DFCI_MRN', event, 'TIME_TO_ICD')
        cohort_df = cohort_df.with_columns(
            tt_series.cast(pl.Float64).alias(f'tt_{event}'), event_series.cast(pl.Float64).alias(event),
        ).with_columns(
            pl.when(prior).then(None).otherwise(pl.col(c)).alias(c) for c in (f'tt_{event}', event)
        )
        n_events = cohort_df.filter((pl.col(event) == 1) & (pl.col(f'tt_{event}') > 0)).height
        print(f"  {event}: {n_events} post-anchor events")
    n_prior = cohort_df.filter(prior).height
    print(f"  VTE: {n_prior}/{cohort_df.height} patients excluded for VTE on or before the anchor")
    return cohort_df


def _write_vte_outputs(
    base_cohort_df: pl.DataFrame,
    icd_df: pl.DataFrame,
    phe_df: pl.DataFrame,
    pooled_embedding_df: pl.DataFrame,
    surv_filename: str = 'vte_surv_df.parquet',
    embedding_filename: str = 'vte_embedding_prediction_df.parquet',
) -> None:
    """The `vte` scheme. `death`/`tt_death` are left out so the scheme's
    events (every `tt_*` column) are the VTE endpoints only; death is
    trained under `death_met`."""
    cohort_df = _add_vte_events(base_cohort_df.clone(), icd_df, phe_df)
    tt_event_cols = [f'tt_{event}' for event in VTE_EVENTS]
    events_data_sub = cohort_df.select(BASE_OUTPUT_COLS + VTE_EVENTS + tt_event_cols)
    events_data_sub.write_parquet(os.path.join(SURV_PATH, surv_filename))

    monthly_data = events_data_sub.join(pooled_embedding_df, on='DFCI_MRN', how='left')
    embedding_cols = [col for col in pooled_embedding_df.columns if col != 'DFCI_MRN']
    monthly_data = filter_finite_rows(monthly_data, embedding_cols)
    monthly_data.write_parquet(os.path.join(SURV_PATH, embedding_filename))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--anchor", choices=["treatment", "sequencing"], default=DEFAULT_ANCHOR,
        help="Time-zero anchor (see anchors.py). Default: treatment.",
    )
    args = parser.parse_args()
    anchor = ensure_anchor(args.anchor)
    os.makedirs(SURV_PATH, exist_ok=True)   # nothing else creates the v2 folder when inputs are reused

    # Shared input loading (once)
    base_cohort_df, split_ehr_icd_subset, embeddings_data, notes_meta = _load_shared_inputs(anchor=anchor)

    # Pool embeddings once; merge into each endpoint-specific survival table below.
    pooled_embedding_df = generate_survival_embedding_df(
        notes_meta=notes_meta,
        survival_df=None,
        embedding_array=embeddings_data,
        note_types=NOTE_TYPES,
        note_timing_col=note_time_col(anchor),
        continuous_window=False,
        pool_fx={key: 'time_decay_mean' for key in NOTE_TYPES},
        decay_param=0.01,
    )
    n_any_text = len(pooled_embedding_df)
    pooled_feature_cols = [c for c in pooled_embedding_df.columns if c != 'DFCI_MRN']
    pooled_embedding_df = filter_finite_rows(
        pooled_embedding_df.drop_nulls('DFCI_MRN'), pooled_feature_cols
    )
    print(
        "  Complete-case text cohort (Clinician + Imaging + Pathology): "
        f"{len(pooled_embedding_df)}/{n_any_text} patients retained"
    )
    if pooled_embedding_df.is_empty():
        raise ValueError("No patients have complete pre-anchor embeddings for all note types.")

    # =========================
    # SHARED DEATH + MET DATASET
    # =========================
    _write_death_met_outputs(
        base_cohort_df=base_cohort_df,
        pooled_embedding_df=pooled_embedding_df,
        surv_filename=_suffixed('death_met_surv_df.parquet', anchor),
        embedding_filename=_suffixed('death_met_embedding_prediction_df.parquet', anchor),
        anchor=anchor,
    )

    # =========================
    # SHARED ICD SETUP
    # =========================
    cohort_mrns = set(base_cohort_df['DFCI_MRN'].to_list())

    code = pl.col("DIAGNOSIS_ICD10_CD")
    annotations = split_ehr_icd_subset.select(code).unique().with_columns(
        code.map_elements(_to_icd10_level_3, return_dtype=pl.String).alias("ICD10_LEVEL_3_CD"),
        code.map_elements(_to_icd10_level_4, return_dtype=pl.String).alias("ICD10_LEVEL_4_CD"),
        code.map_elements(_normalize_icd10_undotted, return_dtype=pl.String).alias("ICD10_NORM"),
        code.map_elements(classify_vte_icd, return_dtype=pl.String).alias("_VTE_CLASS"),
    ).with_columns(
        pl.col("ICD10_LEVEL_3_CD").map_elements(_is_excluded_icd10, return_dtype=pl.Boolean).alias("_excluded")
    )
    split_ehr_icd_subset = split_ehr_icd_subset.join(
        annotations, on="DIAGNOSIS_ICD10_CD", how="left", maintain_order="left")
    icd_data_base = split_ehr_icd_subset.filter(~pl.col("_excluded")).select(
        "DFCI_MRN", "TIME_TO_ICD", "ICD10_LEVEL_3_CD", "ICD10_LEVEL_4_CD")
    split_ehr_icd_subset = split_ehr_icd_subset.select("DFCI_MRN", "TIME_TO_ICD", "ICD10_NORM", "_VTE_CLASS")

    # =========================
    # ICD-10 LEVEL 3 DATASET (first incident occurrence after the anchor)
    # =========================
    icd3_codes_raw = icd_data_base['ICD10_LEVEL_3_CD'].unique(maintain_order=True).to_list()
    icd3_codes = _prefilter_events_by_prevalence(
        icd_data_base, cohort_mrns, 'ICD10_LEVEL_3_CD', icd3_codes_raw, min_prevalence=0.01
    )
    print(f"  Level-3 ICD codes (>=1% prevalence): {len(icd3_codes)}")

    pl.DataFrame({'ICD10_LEVEL_3_CD': sorted(icd3_codes)}).write_csv(
        os.path.join(SURV_PATH, 'allowed_icd3_post_codes.csv')
    )

    cohort_df = base_cohort_df.clone()
    cohort_df, at_risk = _map_events_to_columns(
        cohort_df=cohort_df,
        event_data=icd_data_base,
        events_to_analyze=icd3_codes,
        event_col='ICD10_LEVEL_3_CD',
        time_col='TIME_TO_ICD',
        progress_desc='Generating level-3 ICD events (first incident after the anchor)',
    )
    kept = _filter_endpoint_events_by_min_post_baseline_count(cohort_df, icd3_codes, min_events=100)
    _write_at_risk_summary(at_risk, kept, _suffixed('level_3_ICD_post_at_risk_summary.csv', anchor))
    _write_outputs(
        cohort_df=cohort_df,
        endpoint_events=kept,
        surv_filename=_suffixed('level_3_ICD_post_surv_df.parquet', anchor),
        embedding_filename=_suffixed('level_3_ICD_post_embedding_prediction_df.parquet', anchor),
        pooled_embedding_df=pooled_embedding_df,
    )

    # =========================
    # ICD-10 LEVEL 4 DATASET (first incident occurrence after the anchor)
    # =========================
    icd4_data_base = icd_data_base.drop_nulls(subset=['ICD10_LEVEL_4_CD'])
    icd4_codes_raw = icd4_data_base['ICD10_LEVEL_4_CD'].unique(maintain_order=True).to_list()
    icd4_codes = _prefilter_events_by_prevalence(
        icd4_data_base, cohort_mrns, 'ICD10_LEVEL_4_CD', icd4_codes_raw, min_prevalence=0.01
    )
    print(f"  Level-4 ICD codes (>=1% prevalence): {len(icd4_codes)}")

    pl.DataFrame({'ICD10_LEVEL_4_CD': sorted(icd4_codes)}).write_csv(
        os.path.join(SURV_PATH, 'allowed_icd4_post_codes.csv')
    )

    cohort_df = base_cohort_df.clone()
    cohort_df, at_risk = _map_events_to_columns(
        cohort_df=cohort_df,
        event_data=icd4_data_base,
        events_to_analyze=icd4_codes,
        event_col='ICD10_LEVEL_4_CD',
        time_col='TIME_TO_ICD',
        progress_desc='Generating level-4 ICD events (first incident after the anchor)',
    )
    kept = _filter_endpoint_events_by_min_post_baseline_count(cohort_df, icd4_codes, min_events=100)
    _write_at_risk_summary(at_risk, kept, _suffixed('level_4_ICD_post_at_risk_summary.csv', anchor))
    _write_outputs(
        cohort_df=cohort_df,
        endpoint_events=kept,
        surv_filename=_suffixed('level_4_ICD_post_surv_df.parquet', anchor),
        embedding_filename=_suffixed('level_4_ICD_post_embedding_prediction_df.parquet', anchor),
        pooled_embedding_df=pooled_embedding_df,
    )

    # =========================
    # PHECODE DATASET (first incident occurrence after the anchor)
    # =========================
    del icd_data_base, icd4_data_base
    mapping_file = os.path.join(CODE_PATH, 'icd10_to_phecode_mapping.csv')
    mapping_df = pl.read_csv(mapping_file)
    mapping_icd_col = _resolve_column(mapping_df, 'icd10_code')
    mapping_phecode_col = _resolve_column(mapping_df, 'phecode')
    mapping_df = mapping_df.with_columns([
        pl.col(mapping_icd_col).map_elements(_normalize_icd10_undotted, return_dtype=pl.Utf8).alias('ICD10_NORM'),
        pl.col(mapping_phecode_col).map_elements(_normalize_phecode, return_dtype=pl.Utf8).alias('PHECODE'),
    ])
    mapping_df = mapping_df.drop_nulls(subset=['ICD10_NORM', 'PHECODE']).unique(subset=['ICD10_NORM', 'PHECODE'], maintain_order=True)

    phe_flags = mapping_df.select("PHECODE").unique().with_columns(
        pl.col("PHECODE").map_elements(_is_excluded_phecode, return_dtype=pl.Boolean).alias("_excluded"),
        pl.col("PHECODE").map_elements(is_vte_phecode, return_dtype=pl.Boolean).alias("_is_vte"),
    )
    phe_data = (
        split_ehr_icd_subset.select("DFCI_MRN", "TIME_TO_ICD", "ICD10_NORM")
        .join(mapping_df.select("ICD10_NORM", "PHECODE"), on="ICD10_NORM", maintain_order="left_right")
        .join(phe_flags, on="PHECODE", maintain_order="left")
    )

    # =========================
    # VTE DATASET (curated ICD-10 endpoint + phecode sensitivity endpoint)
    # =========================
    _write_vte_outputs(
        base_cohort_df=base_cohort_df,
        icd_df=split_ehr_icd_subset,
        phe_df=phe_data,
        pooled_embedding_df=pooled_embedding_df,
        surv_filename=_suffixed('vte_surv_df.parquet', anchor),
        embedding_filename=_suffixed('vte_embedding_prediction_df.parquet', anchor),
    )

    phe_data = phe_data.filter(~pl.col('_excluded'))

    phecode_codes_raw = phe_data['PHECODE'].drop_nulls().unique(maintain_order=True).to_list()
    phecode_codes = _prefilter_events_by_prevalence(
        phe_data, cohort_mrns, 'PHECODE', phecode_codes_raw, min_prevalence=0.01
    )
    print(f"  Phecode codes (>=1% prevalence): {len(phecode_codes)}")

    pl.DataFrame({'PHECODE': sorted(phecode_codes)}).write_csv(
        os.path.join(SURV_PATH, 'allowed_phecode_post_codes.csv')
    )

    cohort_df = base_cohort_df.clone()
    cohort_df, at_risk = _map_events_to_columns(
        cohort_df=cohort_df,
        event_data=phe_data,
        events_to_analyze=phecode_codes,
        event_col='PHECODE',
        time_col='TIME_TO_ICD',
        progress_desc='Generating phecode events (first incident after the anchor)',
    )
    kept = _filter_endpoint_events_by_min_post_baseline_count(cohort_df, phecode_codes, min_events=100)
    _write_at_risk_summary(at_risk, kept, _suffixed('phecode_post_at_risk_summary.csv', anchor))
    _write_outputs(
        cohort_df=cohort_df,
        endpoint_events=kept,
        surv_filename=_suffixed('phecode_post_surv_df.parquet', anchor),
        embedding_filename=_suffixed('phecode_post_embedding_prediction_df.parquet', anchor),
        pooled_embedding_df=pooled_embedding_df,
    )


if __name__ == "__main__":
    main()
