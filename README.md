# v2_text_project

Clinical-note embeddings as predictors of time-to-event outcomes in oncology. This is the reworked
version of `clinical_text_embedding_project`: the same cohort, raw data and environment, with a
faster Cox engine, a sequencing-date time zero for the multimodal comparison, a strict at-risk rule
for every endpoint, and a fifth figure on the longitudinal note transformer.

## Where things live

| | Path | Override |
|---|---|---|
| Code | `/data/gusev/USERS/jpconnor/code/v2_text_project` | `PROJECT_ROOT` (Slurm launchers) |
| Data outputs | `/data/gusev/USERS/jpconnor/data/v2_text_project` | `V2_DATA_PATH` |
| Reused inputs (read-only) | `/data/gusev/USERS/jpconnor/data/clinical_text_embedding_project` | `V2_INPUT_DATA_PATH` |
| Figures | `/data/gusev/USERS/jpconnor/figures/v2_text_project` | `V2_FIGURE_ROOT`, `V2_FIGURES_OUT` |
| Python environment | `/data/gusev/USERS/jpconnor/conda/envs/clinical_notes_project` (GPU steps: `clinical_notes_gpu`) | `CONDA_ENV_PREFIX`, `PYTHON_BIN` |

v2 reuses everything v1 already built the same way and writes only what changed. Read from the v1
data folder, never written:

- the cohort and time-stamped diagnosis codes (`time-to-event_analysis/cohort_df.parquet`,
  `timestamped_icd_info.parquet`);
- the phecode lookups (`code_data/`);
- the covariates for both time zeros and the published-score tables
  (`clinical_and_genomic_features/`), including the PRS features;
- the Clinical ModernBERT note embeddings and the medication-class table.

Written to the v2 data folder: the endpoint tables and prediction frames (with the at-risk rule),
every model result, the trajectories, the transformer outputs and the figure data. The `datasets`
stage starts by listing the reused files and stops if one is missing.

To rebuild the reused inputs from the raw tables, set `V2_INPUT_DATA_PATH` to a folder of your own
(the v2 data folder works) and run the optional stages. The scripts that write those inputs refuse to
run against the v1 folder. To rebuild only the embeddings, run the optional `embeddings` stage;
`config.NOTES_PATH` then uses the new store automatically. All paths are defined in
[config.py](config.py) and [R/config.R](R/config.R). The R scripts source their config by
absolute path, so the repo must sit at the code path above (or `REPO_ROOT` in `R/config.R` and the
`source(...)` lines must be changed together).

## What changed from v1

**1. Pooled Cox training is much faster.** [survival/cox_models/engine.py](survival/cox_models/engine.py)
replaces the per-penalty grid search and the separate nested risk-score job with one call per model:

- one warm-started coordinate-descent path per (fold, `l1_ratio`) instead of one cold fit per
  penalty; every penalty is then scored with one matrix product;
- worker processes instead of threads (the Coxnet solver holds the GIL), reading the feature matrix
  from a shared read-only memory map;
- one flat task pool over every (outer fold, inner fold, `l1_ratio`), so all CPUs stay busy;
- outer fold 0 is the canonical 20% hold-out, so the reported grid search, the hold-out test metrics
  and the out-of-fold risk scores come from the same five grids; nothing is fitted twice;
- one Slurm array task loads a scheme's feature frame once and fits all of its endpoints.

On identical synthetic data (8 workers, a laptop), old code versus new, covering the grid search plus
nested risk scores: 48.9 s → 3.7 s at 6,000 × 600 and 197.3 s → 10.2 s at 12,000 × 1,200, with
identical hold-out C-index, AUC(t) and selected hyperparameters. Cluster timings on the real data
have not been measured yet.

Behaviour that differs from v1, by design: the integrated Brier score is no longer computed
(`mean_ibs` stays in the files as null); the PRS group PCA is fitted once per outer fold on that
fold's training patients rather than inside every inner split; out-of-fold risk scores now use fold 0
= the hold-out and folds 1–4 = a 4-fold split of the other 80%. The selection metric is still mean
inner-fold AUC(t); `--selection-metric mean_c_index` switches it.

**2. The multimodal comparison predicts from sequencing date.** Stage, treatment, somatic, PRS,
metastatic burden and text models (Figure 3 and its supplements) use the date of the first genomic
report as time zero; the text and base models of Figures 2, 4 and 5 keep first treatment. Features
are restricted to what was known on or before that date. No modality comparison sets a
treatment-date text model beside sequencing-date modalities: the within-cancer overall-survival
supplement takes its text-versus-base panel from full-cohort models refitted from sequencing date
(`cox_sequencing_extras`). Somatic features come from the report dated
on the sequencing date itself: the `datasets` stage checks the reused somatic file and stops if any
patient's features come from a different date, and the covariate builder makes the same check when
the inputs are rebuilt. One difference remains while v1's somatic file is reused: when a patient has
several reports on the sequencing date, v1 keeps the first by timestamp, whereas a rebuild keeps the
latest that has results. Sequencing-anchored files carry a
`__sequencing` suffix and results sit under `anchor_sequencing/`; see [anchors.py](anchors.py) and
[schemes.py](schemes.py).

**3. Each endpoint's at-risk population excludes patients who already had the event.** In
[generate_embedding_prediction_datasets.py](pipelines/preprocessing/generate_embedding_prediction_datasets.py)
a patient with a record of the endpoint on or before time zero (a diagnosis code or a phecode) has a
null time and event for that endpoint only, which removes them from that endpoint's models and
metrics. Metastasis endpoints are stricter: a metastasis at any site on or before time zero removes
the patient from every metastasis endpoint (not from overall survival), and patients with a primary
brain cancer are removed from brain metastasis. `<scheme>_at_risk_summary[__sequencing].csv` in the
survival data directory lists, per endpoint, how many patients were excluded, remained at risk and
had the event.
v1 instead ignored pre-baseline records and counted the first later one as incident.

**4. Figure 5** is built from the note transformer (below). The ICI biomarker figure, the semantic
search arm and the v1 analysis notebooks are not part of v2; every step is a command.

## Running it

[run_pipeline.py](run_pipeline.py) lists and runs the stages in order. Each step is a plain command
that can also be run by hand from the repo root.

```bash
python run_pipeline.py --list                       # every stage and its commands
python run_pipeline.py datasets manifests
python run_pipeline.py cox                          # submits the two Cox arrays; wait for them
python run_pipeline.py cox_sequencing_extras trajectories
python run_pipeline.py transformer_prepare          # local; needs ~96 GB for the note store
python run_pipeline.py transformer_train            # submit, wait; re-run until nothing is left
python run_pipeline.py transformer_analysis         # local
python run_pipeline.py figure_data figures
```

[run_pipeline.ipynb](run_pipeline.ipynb) runs the same non-Slurm stages one cell at a time, from a
`clinical_notes_project` kernel started inside an interactive allocation. It checks the reused inputs first,
says where each Slurm stage is submitted from a terminal (those commands only submit jobs; every
Python step before them runs in the notebook), and checks that the Slurm results are
complete before it builds the figure data. Stage output is also logged under
`<data>/logs/notebook/`. Clear the cell outputs before sharing the file.

| Stage | What it does |
|---|---|
| `cohort` | Optional. Cohort and time-stamped diagnosis codes from the raw PROFILE tables. |
| `code_lookups` | Optional. ICD-10 → phecode mapping and phecode descriptions (R; needs `arrow`, `data.table` and the GitHub package `vcastro/Phecode`). |
| `covariates` | Optional. Non-text features for both time zeros. |
| `published_scores` | Optional. Published prognostic scores and note-documented performance status (Figure 2e). |
| `embeddings` | Optional. Tokenise, embed (GPU) and knit the notes instead of reusing the legacy embeddings. |
| `datasets` | Checks the reused inputs; data-availability report; endpoint tables and pooled-embedding frames for both time zeros, with the at-risk rule. |
| `manifests` | `slurm/slurm_manifests/full_cohort_tasks.tsv` (treatment), `feature_comp_tasks.tsv` (sequencing), `full_cohort_endpoints.tsv` (every eligible endpoint) and `note_transformer_tasks.tsv` (the transformer sweep's endpoints, from that list). |
| `cox` | `slurm/launch_full_cohort.sh` and `slurm/launch_feature_comp.sh`. Finished endpoints are skipped, so resubmitting resumes. |
| `cox_sequencing_extras` | Sequencing-anchored text/base models for overall survival and VTE (within-cancer overall-survival supplement, published-score and Khorana analyses). |
| `trajectories` | Landmark mortality-risk trajectories, months 0–60 (Figure 4). Checkpointed per landmark. |
| `transformer_prepare` / `_train` / `_analysis` | Note-transformer inputs (local), the GPU training array (Slurm), then the comparison and attention tables (local). The local steps use the `clinical_notes_gpu` Python (`V2_GPU_PYTHON`) for torch but no GPU. See [pipelines/note_transformer/README.md](pipelines/note_transformer/README.md). |
| `figure_data` | `figures/prep/*.py` → CSVs in `<data>/figure_data/`. `--only figure5 within_cancer` runs a subset. |
| `figures` | Figure 1 schematic, then `R/render_all_figures.sh` → `<figures>/manuscript_figures/{png,pdf,captions}/`. One-time: `Rscript R/install_packages.R`. |

The optional stages rebuild inputs that are otherwise read from the v1 data folder. They are left out
of `all` and of `--from/--to` ranges unless `--include-optional` is given, and the first four need
`V2_INPUT_DATA_PATH`:

```bash
export V2_INPUT_DATA_PATH=/data/gusev/USERS/jpconnor/data/v2_text_project/
python run_pipeline.py cohort code_lookups covariates published_scores
```

Keep the variable set for every later stage and Slurm submission, or they will read the v1 inputs again.

Each CPU array task runs a batch of endpoints. Override the batch size with `ROWS_PER_TASK`
when invoking the launcher. The defaults assume a 12-hour allocation.

| Array | Endpoints per task | Tasks for 484 endpoints |
|---|---:|---:|
| Full-cohort Cox | 20 | 25 |
| Multimodal Cox (six models per endpoint) | 10 | 49 |
| Transformer input preparation | 50 | 10 |

Transformer preparation also has a separate shared store job. GPU training packs endpoints
by estimated runtime. These batch sizes predate the engine speedups, which were measured only
on small synthetic designs; time one real batch on the cluster before raising them.

Cox launchers also accept `CPUS_PER_TASK` (default 16), `MEMORY` (64G),
`TIME_LIMIT`, `MAX_CONCURRENT`, `OVERWRITE=1`, `COXNET_MAX_ITER` and `SELECTION_METRIC`. Set the same
overrides when building manifests and submitting arrays. The engine limits concurrent fits based
on memory and reuses workers across folds. Outside Slurm, use `--n-jobs` to limit CPU use.
For example, these commands run individual endpoints.

```bash
python -m pipelines.training.run_full_cohort_event --scheme death_met --event death
python -m pipelines.training.run_feature_comp_task --scheme death_met --event death --modality all
```

## Performance and restarts

- Regenerate manifests before submitting a new batch. Each submission gets a private snapshot
  in `slurm/slurm_manifests/`. Keep the snapshot until all tasks using it finish. Run through one
  Slurm submission stage at a time and wait for its jobs before starting dependent stages.
- A Cox job skips a model when its `*_test.csv.done.json` matches the inputs, fit settings and
  all five result files. Legacy files without a marker are recomputed once. Identical death
  designs share fits across schemes after checking row order, outcomes, features and settings.
  A task never waits for another task's death fit: if the same design is being fitted
  elsewhere, it fits its own copy.
  `--overwrite` forces a fit. Changes to source paths, sizes or file timestamps can invalidate caches.
- New covariate builds write Parquet copies beside the compressed CSVs. Training falls back to
  CSV whenever the copy is missing or stale. A covariate rebuild builds both anchors together.
- Reserve space under `V2_DATA_PATH/time-to-event_analysis/embedding_cache/` for one uncompressed
  original-index array, plus a temporary replacement during refresh. This cache contains clinical
  data and inherits the project's storage and retention requirements. Readers map it read-only.
  `COX_STORE_DIR` gives the preferred scratch directory for temporary designs. The engine checks
  available disk space and falls back to shared memory or the system temporary directory. If no
  candidate has the estimated space, it warns and uses the roomiest one rather than stopping.
- Trajectories use the original month-zero cross-validation and a fixed model for later landmarks.
  `TRAJECTORY_WORKERS` controls patient partitions. A change to note metadata or vectors invalidates
  the trajectory checkpoints, including changes affecting only later landmarks.
- Figure 3 and within-cancer refits share their inputs when selected together. Set
  `FIGURE_RENDER_JOBS` above 1 to render independent R scripts in parallel after the initial cleanup.
  The default is 1. For the optional encoder rebuild, `V2_PROFILE_TRANSFERS=1` times copies from
  GPU to CPU with explicit synchronization.

## Figures

| Figure | Content | Prep | Plot |
|---|---|---|---|
| 1 | Workflow schematic | `figures/render_workflow.py` | `R/plot_figure_1.R` |
| 2 | Text versus base discrimination, survival stratification, published scores | `figure2`, `published_scores` | `R/plot_figure_2.R` |
| 3 | Modalities compared, from sequencing date | `figure3` | `R/plot_figure_3.R` |
| 4 | Mortality-risk dynamics across stages | `figure4` | `R/plot_figure_4.R` |
| 5 | Note transformer | `figure5` | `R/plot_figure_5.R` |

Figures 1–4 keep the v1 panels and layout. Figure 5:

- **a** hold-out C-index of the transformer versus the mean-pooled Cox text model, one point per
  endpoint (same training patients, same 20% test patients);
- **b** attention by note type: share of attention divided by share of notes, for death and the
  seven metastasis endpoints;
- **c** attention versus occlusion versus note timing: share of notes, of attention and of note
  effect (|change in log-risk when the note is removed|) by days before first treatment;
- **d** sample patient timelines: each note a patient's model read, placed by time and by its effect
  on the predicted risk, sized by attention and coloured by note type. Patients are numbered; no
  identifiers or dates reach the figure data.

Captions are in [figures/manuscript_captions.json](figures/manuscript_captions.json) (rendered next
to each compiled figure) and [figures/figure_captions.md](figures/figure_captions.md).

## Layout

```
config.py, anchors.py, schemes.py   paths, time zeros, endpoint schemes and result routing
run_pipeline.py, run_pipeline.ipynb staged driver; notebook for its non-Slurm stages
cox_os_testing.ipynb                checks of the Cox engine on overall survival (writes to cox_testing/)
pipelines/preprocessing/            cohort, covariates, embeddings, endpoint datasets
pipelines/training/                 Cox runners, shared output contract, Slurm manifests
pipelines/trajectories/             landmark mortality trajectories
pipelines/note_transformer/         transformer inputs, runs, comparison, attention
survival/                           Cox engine, pooling, evaluation
figures/prep/, R/                   figure-data tables and the ggplot scripts that draw them
slurm/                              launchers and array scripts
tests/                              pytest suite and R test scripts
```

Result files per endpoint, under `<data>/time-to-event_analysis/results/[anchor_sequencing/]<scheme>/`:

```
full_cohort/<event>/{text,base}_{test,val}.csv, {text,base}_ipcw_reference.csv.gz
full_cohort_risk_scores/<event>/{text,base}_risk_scores.csv, {text,base}_outer_folds.csv
feature_comps/<event>/<modality>_{test,val}.csv
held_out_risk_scores/<event>/<modality>_risk_scores.csv
```

`outer_fold == 0` in a risk-score file marks the hold-out patients of the matching `_test.csv`.

## Tests

```bash
python -m pytest tests -q
for t in tests/*.R; do Rscript "$t"; done
```

The suite runs on synthetic data and needs no patient data. `pipelines/note_transformer/note_survival_transformer/`
is adapted from a private package with no license; do not redistribute it outside the project.
