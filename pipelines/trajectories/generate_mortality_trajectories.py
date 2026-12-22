"""Generate Mortality Trajectories script for model evaluation workflows."""

import concurrent.futures
import os
import time

import numpy as np
import polars as pl
from shared.embedding_store import mapped_embeddings
from shared.artifacts import identity
from survival.decay import DecayPool

from config import FEATURE_PATH, NOTES_PATH, SURV_PATH
from pipelines.training.slurm_array_utils import (DEFAULT_ALPHAS, DEFAULT_L1_RATIOS,
                                                  adaptive_low_alphas_for)
from schemes import scheme_results_dir
from survival import (LandmarkCheckpoint, dataframe_fingerprint, fit_external_CoxPH_model,
                      generate_survival_embedding_df, run_nested_CoxPH, score_external_CoxPH)
from shared.polars_utils import filter_finite_rows


SHOW_PROGRESS = os.environ.get("TRAJECTORY_PROGRESS", "1") not in {"0", "false", "False"}

# Resume.  Each landmark's scores are checkpointed as soon as they exist, so an interrupted run
# picks up where it left off instead of refitting from month 0.  Set TRAJECTORY_RESUME=0 to force
# a full recompute, and TRAJECTORY_RETRY_FAILED=1 to refit landmarks a previous run recorded as
# failed (they are skipped by default, so a resume does not burn hours re-hitting the same error).
RESUME = os.environ.get("TRAJECTORY_RESUME", "1") not in {"0", "false", "False"}
RETRY_FAILED = os.environ.get("TRAJECTORY_RETRY_FAILED", "0") not in {"0", "false", "False"}

# Parallel updates use disjoint patient partitions and one shared read-only map.
WORKERS_ENV = os.environ.get("TRAJECTORY_WORKERS", "").strip()

# Conservative per-worker budget for temporary gather and weighting buffers.
WORKER_MEM_GB = float(os.environ.get("TRAJECTORY_WORKER_MEM_GB", "8"))

def _stage(msg: str) -> None:
    """One timestamped progress line, flushed so a piped reader sees it immediately."""
    if SHOW_PROGRESS:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _resolve_workers(n_tasks: int) -> int:
    """Auto-size the pool: leave a core free, and budget WORKER_MEM_GB per worker."""
    if WORKERS_ENV:
        return max(1, min(int(WORKERS_ENV), n_tasks))
    workers = int(os.getenv("SLURM_CPUS_PER_TASK") or max(1, (os.cpu_count() or 1) - 1))
    try:
        # Linux-only; on a cgroup-limited node this reflects the real allowance better than
        # total system memory. Skipped silently where unavailable (e.g. macOS).
        available_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_AVPHYS_PAGES')) / 1024 ** 3
        workers = max(1, min(workers, int(available_gb // WORKER_MEM_GB)))
    except (ValueError, OSError, AttributeError):
        pass
    return max(1, min(workers, n_tasks))


def main() -> None:
    os.environ["JOBLIB_DEFAULT_WORKER_TIMEOUT"] = "600"

    run_started = time.time()
    trajectory_path = os.path.join(scheme_results_dir("death_met"), 'mortality_trajectories/')
    os.makedirs(trajectory_path, exist_ok=True)

    # Load datasets
    _stage("loading note metadata ...")
    notes_meta = pl.read_parquet(NOTES_PATH + 'full_clinical_notes_embeddings_metadata.parquet')
    _stage(f"  {notes_meta.height:,} notes")

    source = NOTES_PATH + 'full_clinical_notes_embeddings_as_array.npy.zst'
    embeddings_data = mapped_embeddings(source, SURV_PATH)

    _stage("loading survival cohort and cancer types ...")
    events_data = pl.read_parquet(SURV_PATH + 'death_met_surv_df.parquet')
    cancer_type_df = pl.read_csv(os.path.join(FEATURE_PATH, 'cancer_type_df.csv.gz'))
    _stage(f"  {events_data.height:,} patients in the survival cohort")

    # Drop the sequencing columns outright.  This is a treatment-anchored death model: it uses
    # AGE_AT_TREATMENTSTART, never AGE_AT_SEQUENCING, and nothing downstream reads
    # sequencing_date.  They ride along only because the survival parquet is written with the
    # whole of BASE_OUTPUT_COLS.  Both are null for every patient without a genomic specimen
    # (build_cohort derives them from a left-joined sequencing_date), so leaving them in the
    # frame made them a live drop criterion for any complete-case filter scoped by dtype -- which
    # is exactly what evicted tens of thousands of patients from a model that never reads them.
    # Removing them here, at the source, means no filter or feature list downstream can pick
    # them up again.
    _sequencing_cols = [c for c in ('AGE_AT_SEQUENCING', 'sequencing_date')
                        if c in events_data.columns]
    if _sequencing_cols:
        events_data = events_data.drop(_sequencing_cols)
        _stage(f"  dropped sequencing columns (unused by this model): "
               f"{', '.join(_sequencing_cols)}")

    event = 'death'
    # Hyperparameter grid matched to the full-cohort training setup
    # (pipelines/training/run_full_cohort_*), including its adaptive low-alpha refinement, so a
    # month-0 trajectory score is tuned over the same space as the full-cohort risk score.
    alphas_to_test = DEFAULT_ALPHAS
    l1_ratios = DEFAULT_L1_RATIOS
    low_alphas = adaptive_low_alphas_for(alphas_to_test)
    max_iter = 1000

    # regenerate predication dataframe at time 0 with new decay parameter
    decay_param = 0.1
    note_types = ['Clinician', 'Imaging', 'Pathology']
    # continuous_window=False matches the canonical text cohort built by
    # pipelines/preprocessing/generate_embedding_prediction_datasets.py, which pools every
    # pre-landmark note.  The default (True) routes through
    # find_continuous_records_to_analyze, which drops notes across gaps > 2 years -- a
    # different note set, hence different embeddings, and a month-0 column that could not be
    # compared against the full-cohort risk scores it is meant to reproduce.
    _stage(f"pooling baseline embeddings (decay_param={decay_param}, window=0) ...")
    pooled_baseline = generate_survival_embedding_df(
        notes_meta, events_data, embeddings_data,
        note_types=note_types, pool_fx={key: 'time_decay_mean' for key in note_types},
        decay_param=decay_param, max_note_window=0, continuous_window=False,
    )

    # Cohort attrition, reported step by step.  The cancer-type join is an INNER join, so a
    # patient with no cancer_type_df row leaves the cohort here -- before `cohort_mrns` is
    # taken, and therefore before the per-landmark `n_at_risk` denominators are computed.
    # Without this the coverage table downstream would show full coverage of a quietly
    # shrunken cohort, since it can only measure against a denominator this join already cut.
    n_pooled = pooled_baseline.height
    full_prediction_df = pooled_baseline.join(cancer_type_df, on='DFCI_MRN')
    n_typed = full_prediction_df.height

    # Feature columns, defined before the complete-case filter because the filter is scoped to
    # them (see below).  `base_vars` and the cancer-type indicators are the model's non-embedding
    # inputs; embed_cols is the pooled text block plus the two year-adjustment columns.
    base_vars = ['GENDER', 'AGE_AT_TREATMENTSTART']
    embed_cols_all = [c for c in full_prediction_df.columns if 'EMBEDDING' in c or '2015' in c]
    type_cols = [c for c in full_prediction_df.columns if c.startswith('CANCER_TYPE_')]
    base_vars_all = base_vars + type_cols

    # Complete-case on the MODEL's columns only -- the pooled embeddings, the year-adjustment
    # columns, the two baseline covariates, the cancer-type indicators, and this endpoint's own
    # outcome pair.  Emphatically NOT every numeric column in the frame: `events_data` also
    # carries every OTHER endpoint's event/tt pair (tt_brain_met and friends), which are null for
    # patients who never had that event and would otherwise each become a drop criterion for a
    # death model.  The sequencing columns were the worst case and are now dropped at load, but
    # scoping the filter is the durable fix -- a dtype-based filter silently acquires any numeric
    # column a future change adds to the parquet.  Mirrors the canonical builder, which likewise
    # filters on the pooled feature columns rather than on dtype.
    model_cols = [c for c in
                  dict.fromkeys(base_vars_all + embed_cols_all + [event, f'tt_{event}'])
                  if c in full_prediction_df.columns]
    full_prediction_df = filter_finite_rows(full_prediction_df, model_cols)
    n_complete = full_prediction_df.height
    full_prediction_df = full_prediction_df.filter(pl.col(f'tt_{event}') > 0)

    attrition = [
        ('survival cohort', events_data.height),
        ('after embedding pooling', n_pooled),
        ('after cancer-type join', n_typed),
        ('after complete-case filter', n_complete),
        ('baseline cohort (tt>0)', full_prediction_df.height),
    ]
    _prev = None
    for _label, _n in attrition:
        _drop = '' if _prev is None else f'  ({_prev - _n:,} dropped)'
        _stage(f"  {_label + ':':<28}{_n:>7,}{_drop}")
        _prev = _n
    if n_typed < n_pooled:
        pct = 100.0 * (n_pooled - n_typed) / n_pooled
        _stage(f"  [warn] {pct:.1f}% of pooled patients had no cancer_type_df row and left the "
               "cohort before the landmark denominators were computed")

    # Persisted so a coverage check can show what the at-risk denominators are a
    # denominator *of*: every count below is upstream of `cohort_mrns`, so a patient dropped
    # here is invisible to the per-landmark coverage table.
    pl.DataFrame({'step': [s for s, _ in attrition],
                  'n_patients': [n for _, n in attrition]}).write_csv(
        os.path.join(trajectory_path, f'cohort_attrition_w_decay_param_{decay_param}.csv'))

    # Column groups. base_vars, type_cols and embed_cols_all are defined above, before the
    # complete-case filter that is scoped to them.
    embed_cols = embed_cols_all
    continuous_vars = ['AGE_AT_TREATMENTSTART'] + embed_cols

    ## Generate monthly data frames
    months_to_test = [i * 3 for i in range(1, 21)]

    cohort_mrns = full_prediction_df['DFCI_MRN'].unique().to_list()

    # === Checkpoint store (persists each landmark as it completes; enables resume) ===
    # Fingerprint the deterministic inputs. A mismatch on a later run means the cohort, the
    # feature set, the decay parameter, or the landmark grid changed, so stored landmarks are
    # stale and LandmarkCheckpoint starts fresh on its own rather than mixing score columns
    # computed under different definitions into one trajectory matrix.
    fingerprint = {
        'script': 'mortality_trajectories',
        'pooling_version': 2,
        'note_sources': [identity(source), identity(NOTES_PATH + 'full_clinical_notes_embeddings_metadata.parquet')],
        # Bumped when landmarks stopped refitting per landmark and became inference from the
        # month-0 model: checkpoints written under the old scheme are not comparable.
        'scoring': 'fit_once_month0_infer_forward',
        # Note-selection rule. `data_hash` below already changes when this does, but naming it
        # makes the invalidation legible in landmark_meta.json rather than an opaque hash diff.
        'continuous_window': False,
        'alphas': [float(a) for a in alphas_to_test],
        'l1_ratios': [float(r) for r in l1_ratios],
        'max_iter': max_iter,
        'n_cohort': int(len(cohort_mrns)),
        'n_embed': int(len(embed_cols)),
        'n_base': int(len(base_vars)),
        'n_type': int(len(type_cols)),
        'decay_param': decay_param,
        'months': list(months_to_test),
        'seed': 1234,
        'data_hash': dataframe_fingerprint(
            full_prediction_df,
            ['DFCI_MRN', event, f'tt_{event}'] + base_vars + type_cols + embed_cols,
        ),
    }
    ckpt = LandmarkCheckpoint(os.path.join(trajectory_path, 'checkpoints'), fingerprint,
                              resume=RESUME, retry_failed=RETRY_FAILED)
    trajectory_predictions_df = pl.DataFrame(
        {'DFCI_MRN': cohort_mrns} |
        {f'plus_{month_adj}_months_data': [np.nan for _ in range(len(cohort_mrns))] for month_adj in months_to_test}
    )

    # === Month 0: select hyperparameters ONCE, on the baseline cohort ===
    # Every later landmark re-scores this same model rather than refitting its own. Refitting per
    # landmark made each column a different model -- different penalty, different scaling -- so a
    # per-patient slope across columns (figures.prep.figure4) mixed real risk change with model
    # drift. One fixed model makes the trajectory a statement about the patient.
    #
    # Tuning uses the full-cohort grid search; the reported month-0 column stays the nested-CV
    # held-out score, so no patient's own outcome informs their own month-0 value.
    # The search itself is checkpointed, separately from the month-0 score column below: they are
    # two independent expenses, and only the column used to be saved. The model every landmark
    # scores with is refit from these two floats in ~90s further down, so reloading them skips
    # the search outright on a resume.
    _hp = ckpt.load_hyperparams() if RESUME else None
    need_month0 = not ckpt.landmark_done(0)
    nested = None
    if _hp is None or need_month0:
        # One nested run serves both needs: outer fold 0 is the grid search on the canonical 80%
        # (the hyperparameters), and the outer-test scores of all five folds are the month-0
        # column. When only the hyperparameters are missing, fold 0 alone is run.
        _stage(f"landmark 0/{len(months_to_test)} (month 0, baseline): nested CV on "
               f"{full_prediction_df.height:,} patients ...")
        _t0 = time.time()
        nested = run_nested_CoxPH(
            full_prediction_df, base_vars + type_cols, continuous_vars, embed_cols,
            l1_ratios, alphas_to_test, event_col=event, tstop_col=f'tt_{event}',
            id_col='DFCI_MRN', max_iter=max_iter, adaptive_low_alphas=low_alphas,
            holdout_only=not need_month0, label='trajectory month 0',
        )
        _elapsed = time.time() - _t0

    if _hp is not None:
        best_l1, best_alpha, _hp_auc = _hp
        _stage(f"  reusing checkpointed hyperparameters l1_ratio={best_l1}, alpha={best_alpha:.3e}"
               + (f" (mean_auc(t)={_hp_auc:.4f})" if _hp_auc is not None else ""))
    else:
        _best = nested.test_df.row(0, named=True)
        best_l1, best_alpha = float(_best['selected_l1_ratio']), float(_best['selected_alpha'])
        ckpt.save_hyperparams(best_l1, best_alpha, mean_auc=_best['selected_cv_mean_auc(t)'],
                              elapsed_s=_elapsed)
        _stage(f"  selected l1_ratio={best_l1}, alpha={best_alpha:.3e} "
               f"(mean_auc(t)={_best['selected_cv_mean_auc(t)']:.4f}) in {_elapsed / 60:.1f} min")

    # Month 0's own column: nested-CV held-out scores under the same grid.
    if not need_month0:
        risk_map = ckpt.load_landmark(0)
    else:
        risk_scores = nested.risk_scores
        ckpt.save_landmark(0, risk_scores,
                           meta={'n_at_risk': int(full_prediction_df.height),
                                 'n_scored': int(risk_scores.height),
                                 'elapsed_s': round(_elapsed, 1)})
        _stage(f"  month 0 done in {_elapsed / 60:.1f} min")
        risk_map = dict(zip(risk_scores['DFCI_MRN'].to_list(),
                            risk_scores['risk_score'].to_list()))

    trajectory_predictions_df = trajectory_predictions_df.with_columns(
        pl.col('DFCI_MRN').replace_strict(risk_map, default=np.nan).alias('plus_0_months_data')
    )

    # Landmark eligibility is defined on the ORIGINAL, unshifted event times.
    # generate_survival_embedding_df shifts every tt_* column back by the
    # landmark, so a post-shift `tt_death > 0` filter is not a statement about
    # who was at risk at the landmark -- and chaining the survivors of one
    # landmark into the next (the old `prev_mrns`) compounded that into a
    # progressively survivor-enriched cohort, making AUCs non-comparable across
    # the x-axis of the trajectory figure.  Each landmark is now drawn
    # independently from the full baseline cohort.
    baseline_tt = dict(
        zip(events_data['DFCI_MRN'].to_list(), events_data[f'tt_{event}'].to_list())
    )

    failed_landmarks = []
    landmark_sizes = []

    # Landmark eligibility and resume status are decided here, in the parent, before any work is
    # dispatched: the checkpoint store appends to a shared manifest CSV and mutates in-process
    # bookkeeping. Worker threads update only their own patient histories.
    pending = []
    for month_adj in months_to_test:
        landmark_day = month_adj * 30
        # At risk at the landmark: still under follow-up strictly beyond it.
        eligible_mrns = [
            mrn for mrn in cohort_mrns
            if baseline_tt.get(mrn) is not None and baseline_tt[mrn] > landmark_day
        ]
        landmark_sizes.append((month_adj, len(eligible_mrns)))

        # Resume: reload a completed landmark rather than refitting it. Done before dispatch, so
        # a resumed landmark costs a CSV read instead of a worker slot.
        if ckpt.landmark_done(month_adj):
            risk_map = ckpt.load_landmark(month_adj)
            trajectory_predictions_df = trajectory_predictions_df.with_columns(
                pl.col('DFCI_MRN').replace_strict(risk_map, default=np.nan)
                .alias(f'plus_{month_adj}_months_data')
            )
            continue

        # A landmark a previous run recorded as failed is left failed unless RETRY_FAILED is
        # set: without this a resume would spend hours re-hitting the same error every time.
        if ckpt.should_skip_failed(month_adj):
            reason = ckpt.failure_reason(month_adj) or 'previously failed'
            _stage(f"landmark month {month_adj}: skipping previously failed landmark "
                   f"({reason}); set TRAJECTORY_RETRY_FAILED=1 to refit")
            failed_landmarks.append((month_adj, f"previously failed: {reason}"))
            continue

        if not eligible_mrns:
            print(f"Trajectory landmark {month_adj} months: no patients at risk, skipping")
            ckpt.mark_failed(month_adj, "no patients at risk at landmark", meta={'n_at_risk': 0})
            failed_landmarks.append((month_adj, "no patients at risk at landmark"))
            continue

        pending.append((month_adj, eligible_mrns))

    def _record_result(result: dict) -> None:
        """Apply one worker result in the parent: checkpoint it, then fold it into the matrix."""
        nonlocal trajectory_predictions_df
        month_adj = result['month']
        if result['ok']:
            ckpt.save_landmark(month_adj, result['scores'],
                               meta={'n_at_risk': result['n_at_risk'],
                                     'n_scored': result['n_scored'],
                                     'elapsed_s': result['elapsed_s']})
            risk_map = dict(zip(result['scores']['DFCI_MRN'].to_list(),
                                result['scores']['risk_score'].to_list()))
            trajectory_predictions_df = trajectory_predictions_df.with_columns(
                pl.col('DFCI_MRN').replace_strict(risk_map, default=np.nan)
                .alias(f'plus_{month_adj}_months_data')
            )
            _stage(f"  month {month_adj} done in {result['elapsed_s'] / 60:.1f} min "
                   f"({result['n_scored']:,}/{result['n_at_risk']:,} at-risk patients scored, "
                   f"{(time.time() - run_started) / 3600:.2f} h elapsed)")
        else:
            print(f"Trajectory landmark {month_adj} months failed: {result['error']}")
            ckpt.mark_failed(month_adj, result['error'],
                             meta={'n_at_risk': result['n_at_risk'],
                                   'elapsed_s': result['elapsed_s']})
            _stage(f"  month {month_adj} FAILED after {result['elapsed_s'] / 60:.1f} min")
            failed_landmarks.append((month_adj, result['error']))

    if pending:
        _stage("fitting the fixed month-0 model")
        fitted = fit_external_CoxPH_model(
            full_prediction_df, base_vars + type_cols, continuous_vars, embed_cols,
            event_col=event, tstop_col=f'tt_{event}', l1_ratio=best_l1, alpha=best_alpha,
            max_iter=max_iter)
        static = full_prediction_df.select("DFCI_MRN", *base_vars, *type_cols)
        time_col = "NOTE_TIME_REL_FIRST_TREATMENT_START"
        n_workers = _resolve_workers(min(16, len(static)))
        indexed = static.select("DFCI_MRN").with_row_index("_row").with_columns(
            (pl.col("_row") % n_workers).alias("_partition"))
        notes = notes_meta.select("DFCI_MRN", "NOTE_TYPE", "EMBEDDING_INDEX",
                                  "NOTE_DATETIME", time_col).join(indexed, on="DFCI_MRN")
        parts = notes.partition_by("_partition", as_dict=True)
        empty = notes.clear()
        pools = [DecayPool(indexed.filter(pl.col("_partition") == k)["DFCI_MRN"],
                           parts.get((k,), parts.get(k, empty)), embeddings_data, note_types, decay_param, time_col)
                 for k in range(n_workers)]
        del notes, parts
        with concurrent.futures.ThreadPoolExecutor(n_workers) as executor:
            for month, eligible in pending:
                started = time.time()
                # Advance every partition before checkpointing. An update failure must stop
                # the run because subsequent states would depend on a partial update.
                list(executor.map(lambda pool: pool.advance(month * 30), pools))
                try:
                    keep = pl.Series("eligible", eligible, dtype=static["DFCI_MRN"].dtype).implode()
                    features = pl.concat([pool.frame(pool.ids.is_in(keep)) for pool in pools])
                    frame = filter_finite_rows(features.join(static, on="DFCI_MRN"), embed_cols)
                    scores = pl.DataFrame({"DFCI_MRN": frame["DFCI_MRN"],
                                           "risk_score": score_external_CoxPH(fitted, frame)})
                    result = dict(ok=True, scores=scores, n_scored=len(scores))
                except Exception as exc:
                    result = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
                _record_result(dict(result, month=month, n_at_risk=len(eligible),
                                    elapsed_s=time.time() - started))

    # Keep resumed and freshly computed results in chronological order.
    landmark_sizes.sort()
    failed_landmarks.sort()
    trajectory_predictions_df = trajectory_predictions_df.select(
        ['DFCI_MRN'] + [f'plus_{m}_months_data' for m in months_to_test]
    )


    _stage("writing trajectory scores ...")
    trajectory_predictions_df.write_csv(
        os.path.join(trajectory_path, f'survival_trajectories_w_decay_param_{decay_param}.csv'))

    # The at-risk count now declines for an explicit, auditable reason, so record
    # it next to the scores: any comparison of AUC across landmarks has to be read
    # against the denominator each landmark was computed on.
    pl.DataFrame(
        {
            'months': [m for m, _ in landmark_sizes],
            'n_at_risk': [n for _, n in landmark_sizes],
        }
    ).write_csv(
        os.path.join(trajectory_path, f'landmark_risk_sets_w_decay_param_{decay_param}.csv'))

    n_ok = len(months_to_test) - len(failed_landmarks)
    _resumed, _fit, _failed = ckpt.counts()
    _stage(f"wrote both CSVs to {trajectory_path}")
    _stage(f"[summary] {n_ok}/{len(months_to_test)} landmarks scored plus the month-0 baseline, "
           f"in {(time.time() - run_started) / 3600:.2f} h total.")
    _stage(f"[summary] this session: {_resumed} resumed from checkpoint, {_fit} fit, "
           f"{_failed} failed.")
    _stage(f"[summary] checkpoints + progress log under: "
           f"{os.path.join(trajectory_path, 'checkpoints')}")

    if failed_landmarks:
        failed_months = ", ".join(str(month) for month, _ in failed_landmarks)
        raise RuntimeError(
            f"Trajectory generation failed at month landmarks: {failed_months}. "
            "Completed landmarks are checkpointed — re-running resumes from them and refits "
            "only what is missing (set TRAJECTORY_RETRY_FAILED=1 to also retry the failures)."
        )


if __name__ == "__main__":
    main()
