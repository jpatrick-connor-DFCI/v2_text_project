# Manuscript workflow schematic

- `clinical_text_workflow.pdf`: vector artwork with embedded Nimbus Sans fonts.
- `clinical_text_workflow.svg`: editable vector artwork; labels remain editable text.
- `clinical_text_workflow.png`: 600-dpi raster artwork.
- `clinical_text_workflow_preview.png`: lightweight preview.
- `caption.md`: standalone manuscript legend.

The canvas is 180 × 158.55 mm. This is main Figure 1: a conceptual schematic generated without patient data or estimated results. Its embedded panels cover patient representation, endpoint prediction, and the main manuscript analyses (predictive performance and published scores, modality comparisons, and mortality trajectories). The artwork retains the a/b/c panel letters; the figure title and descriptive panel headings belong in the caption.

Regenerate from the repository root with:

```sh
python3 figures/render_workflow.py
```

The renderer requires matplotlib and numpy, and checks that all text stays within the canvas. Text uses Nimbus Sans regular and bold to match the other manuscript figures. `figures/manuscript_fonts.py` resolves the installed font or prepares the local Ghostscript font for Matplotlib. SVG labels remain editable; install Nimbus Sans when editing on another machine or use the PDF with embedded fonts for submission. The default output directory is adjacent to the renderer under `figures/workflow/`. `R/plot_figure_1.R` copies the PNG and vector PDF into the manuscript Figure 1 outputs and creates a captioned review copy. The curated manuscript export presents cohort eligibility, data availability, cancer types, and stage distributions in Supplementary Table 1, with endpoint counts in Supplementary Table 2. The earlier overview figures are excluded from the active export. The older `model_schematic` assets are retained as source artwork but are no longer used in the manuscript figure layout.

## Method provenance

The schematic and caption were checked against these repository sources:

| Element | Source |
| --- | --- |
| Clinical ModernBERT; mean over token representations | `pipelines/preprocessing/generate_clinical_embeddings.py` |
| Baseline notes strictly before the anchor; note-type pooling; note-era covariates | `survival/preprocessing.py` |
| Baseline exponential decay λ = 0.01; complete note-type requirement | `pipelines/preprocessing/generate_embedding_prediction_datasets.py` |
| 768-dimensional note-type blocks | `pipelines/preprocessing/knit_embeddings.py` |
| Default first-treatment anchor | `anchors.py` |
| Endpoint scheme definitions | `schemes.py` |
| Text/base Cox models and covariates | `pipelines/training/run_full_cohort_event.py`, `pipelines/training/slurm_array_utils.py` |
| Nested held-out text risk scores | `pipelines/training/run_full_cohort_event.py`, `survival/cox_models/engine.py` |
| Main and supplemental analysis families | `figures/figure_captions.md`, `README.md` |
| Fixed baseline mortality model, repeated pooling, trajectory decay λ = 0.1 | `pipelines/trajectories/generate_mortality_trajectories.py` |
| Comparison-modality colors | `shared/palette.json` |

The study manuscript itself was not present in this checkout; wording follows the project methods and current figure legends.
