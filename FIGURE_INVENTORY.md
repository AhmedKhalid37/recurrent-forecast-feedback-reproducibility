# Figure and table inventory

Run `python replay.py --output reproduced` from the repository root. Paths below are relative to the repository or to the generated directory where indicated. The existing manuscript assets and supplement use the same numeric evidence.

| Figure | Generator | Inputs | Generated files relative to replay directory |
|---|---|---|---|
| Architecture-by-feedback profiles | `study_assets/study_plots.py`, `forecasting/analyze.py` | `evidence/original/manuscript_data/factorial.csv`, fit records in `evidence/original/run/fits` | `manuscript/figures/feedback.pdf`, `analysis/feedback.png` |
| Original paired comparisons | Same plotting modules | `evidence/original/manuscript_data/paired.csv`, original follow-up records and `validation_choices.json` | `manuscript/figures/paired.pdf`, `analysis/paired.png` |
| ESN size sweep | Same plotting modules | `evidence/original/manuscript_data/factorial.csv`, original factorial fit records | `manuscript/figures/esn.pdf`, `analysis/esn.png` |
| Error by forecast lead | Same plotting modules | `evidence/original/manuscript_data/leads.csv`, original fit forecasts, dataset arrays and training scaling | `manuscript/figures/lead_errors.pdf`, `analysis/lead_errors.png` |
| Mackey–Glass residual diagnostics | `study_assets/architecture_sensitivity.py` | `evidence/original/manuscript_data/factorial.csv` | `architecture_exclusions/residuals_mg.png` |
| Electricity residual diagnostics | Same statistical refit module | Same original factorial summary | `architecture_exclusions/residuals_electricity.png` |
| New reference comparisons | `bonus_forecast/assets.py` | Replayed `bonus_statistics/new_comparisons.csv` | `manuscript/figures/new_baseline_comparisons.pdf`, `manuscript/figures/new_baseline_comparisons.png` |

The four original TeX tables come from `study_assets/build_assets.py` and the files in `evidence/original/manuscript_data`. The original supplement tables come from `forecasting/analyze.py`, `forecasting/extension_sensitivity.py`, `study_assets/architecture_sensitivity.py` and the source-unit lead aggregation in `replay.py`. The new numeric tables come from `bonus_forecast/statistics.py`. The new TeX tables come from `bonus_forecast/assets.py`, the generated numeric tables and the frozen selections.
