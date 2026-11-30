# Recurrent forecasting and published baseline comparisons

Two univariate forecasting tasks use a 100-observation input and a 100-step output. This repository provides the original recurrent architecture-by-feedback analyses, the architecture exclusions, and the add-on N-BEATS and TimeMixer++ comparisons.

## Setup

The recorded training machine ran Windows x64, CPython 3.12.10, PyTorch 2.9.1 with CUDA 12.8, NVIDIA driver 595.79 and a GeForce RTX 5070 Ti. The cached replay uses CPU and the pinned environment below.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

## Replay every figure and table

```powershell
.\.venv\Scripts\python.exe replay.py --output reproduced
.\.venv\Scripts\python.exe verify_replay.py --replayed reproduced
```

This reads cached fit records and predictions, refits statistical models and regenerates figure and table files. See [the figure and table inventory](FIGURE_INVENTORY.md) for inputs and output names. Replayed evidence and final released numbers can be compared with the checked-in tables. The command also independently recomputes the new metrics and verifies test origins and targets against the original archive.

## Download data and model source

```powershell
.\.venv\Scripts\python.exe -m bonus_forecast.prepare
```

This fetches Git commits and applies the recorded TimeMixer++ patch. It downloads verified Monash data, generates the Mackey–Glass sequence, and verifies both NPY hashes. The Electricity Hourly data are from Rakshitha Godahewa, Christoph Bergmeir, Geoff Webb, Rob Hyndman and Pablo Montero-Manso (DOI 10.5281/zenodo.4656140), based on the UCI ElectricityLoadDiagrams20112014 data from Artur Trindade (DOI 10.24432/C58C86). Both records use CC BY 4.0. This study sums 321 aligned client series into one hourly aggregate.

## Mechanics smoke tests

```powershell
.\.venv\Scripts\python.exe -m bonus_forecast.smoke --checkout .upstream/nbeats --series local_runs/data/mg.npy
.\.venv\Scripts\python.exe -m bonus_forecast.electricity_smoke --checkout .upstream/pypots --series local_runs/data/electricity.npy
.\.venv\Scripts\python.exe -m bai301_run.retrain --smoke --output local_runs/original_smoke --electricity-archive local_runs/data/electricity_hourly_dataset.zip
```

These use CUDA. The new-baseline checks exercise output shape and parity, lead alignment, future-data isolation and overfitting a small training batch. The last command fits the original study's reduced smoke configuration.

## Retrain the original study

```powershell
.\.venv\Scripts\python.exe -m bai301_run.retrain --output local_runs/original_full --electricity-archive local_runs/data/electricity_hourly_dataset.zip
```

The training engine, original analysis module and HC3 implementation are byte-identical to the frozen original commit `2f38eb363aeaad616dbf47a9afff0b3677ad76d4`. The reproducibility launcher retains the original fitting, validation and selection rules. It removes the original time-based launch guard and local time stamps. It runs the base factorial, the five-seed follow-ups and the factorial extension in sequence. The original study used seeds 42, 123, 2026, 1701 and 3255. The first three drove the factorial recipe choice.

## Tune and retrain the new baselines

The released `selections/` contains the original frozen new-baseline choices. To repeat the search, use a separate worktree or clone, run validation tuning to a fresh output directory, move the two released selection files out of that worktree's `selections/`, run selection, and commit the two resulting settings before final evaluation. To retrain the released choices, use the evaluation commands directly from a clean clone.

```powershell
.\.venv\Scripts\python.exe -m bonus_forecast.run tune mg --checkout .upstream/nbeats --series local_runs/data/mg.npy --output local_runs/tuning/mg
.\.venv\Scripts\python.exe -m bonus_forecast.run tune electricity --checkout .upstream/pypots --series local_runs/data/electricity.npy --output local_runs/tuning/electricity
New-Item -ItemType Directory -Path local_runs/released_selections -Force | Out-Null
Move-Item -LiteralPath selections/mg.json,selections/electricity.json -Destination local_runs/released_selections
.\.venv\Scripts\python.exe -m bonus_forecast.run select mg --output local_runs/tuning/mg
.\.venv\Scripts\python.exe -m bonus_forecast.run select electricity --output local_runs/tuning/electricity
git add selections/mg.json selections/electricity.json
git -c user.name="Reproduction run" -c user.email="reproduction-run" commit -m "Freeze validation selections"
.\.venv\Scripts\python.exe -m bonus_forecast.run evaluate mg --checkout .upstream/nbeats --series local_runs/data/mg.npy --output local_runs/final/mg
.\.venv\Scripts\python.exe -m bonus_forecast.run evaluate electricity --checkout .upstream/pypots --series local_runs/data/electricity.npy --output local_runs/final/electricity
```

Both tunings use seed 42, 24 settings and all fixed validation origins. The final fits use five seeds and one separate seed-42 repeat per task. Recorded wall and training times, peak memory and configuration are in the evidence records. The model comparisons are post hoc on previously inspected test periods. The new tuning budgets are larger than the original model budgets. The seed intervals describe variation conditional on the fitted task and its windows.

## Measured baseline runtimes

| Task | 24 successful tuning fits, summed | Six final fits including the repeat | Median final fit |
|---|---:|---:|---:|
| Mackey-Glass | 752.5 s | 270.7 s | 45.0 s |
| Electricity | 2430.5 s | 842.5 s | 129.9 s |

Each recorded wall duration includes that attempt's validation and checkpoint writes. Final fits include test scoring. The original models and grid search use different budgets, and the two baseline runs overlapped for part of the measured execution.

## Code, licence and AI attribution

N-BEATS uses the ServiceNow/Element AI implementation at `c746a4f13ffc957487e0c3279b182c3030836053` under CC BY-NC 4.0. TimeMixer++ uses the third-party PyPOTS implementation at `dfe19c2cda2f479105b38f499e837cdbd0abe55a` under BSD 3-Clause, with the included forecasting patch. Their source is fetched at the pinned commits. The upstream notices remain with those checkouts. See [the protocol](BASELINE_PROTOCOL.md) and [deviations](DEVIATIONS.md).

OpenAI ChatGPT/Codex assisted with code drafting and editing, manuscript organization, figure-generation scripts, archive checks, analysis and LaTeX preparation. Codex searched for research papers, read and summarized source texts, and revised the bonus manuscript’s related work. Anthropic Claude assisted with draft reviews, verification, the Type II HC3 implementation, revision instructions, drafting some related-work wording, suggested results and discussion wording, and an independent check of the leave-one-architecture-out analysis. Anthropic Claude searched baseline literature using web search and automated page extracts, recommended N-BEATS and TimeMixer, and drafted the selection rationale and experiment instructions. Claude first recommended TimeMixer and, after the Codex evidence check, recommended the implementation decision rule for TimeMixer++. Codex verified research and source code, implemented and tested the adapters and patch, ran the experiments, analyzed and checked the results, and edited the manuscript and reproducibility materials. The authors are responsible for the scientific claims, results and presentation.

## Final coursework and research release

The consolidated release extends the original experimental
archive with the executed coursework notebook, additional
forecasting references, portable verification routines and
direct feedback-response contrasts.

### Experimental scope

| Component | Configuration |
|---|---|
| Tasks | Mackey–Glass and aggregated hourly electricity |
| Context / forecast horizon | 100 / 100 observations |
| Recurrent factorial | 540 fits across two tasks |
| Reservoir size sweep | 30 fits |
| Random seeds | 42, 123, 2026, 1701, 3255 |
| Recurrent architectures | RNN, LSTM, GRU |
| Additional references | ESN, N-HiTS, PatchTST, N-BEATS, TimeMixer++, NVAR, Chronos-2 |

### Coursework materials

- [Coursework reproduction instructions](final_submission/Coursework/Code/README.md)
- [Executed coursework notebook](final_submission/Coursework/Code/BAI301_Final_Submission_EXECUTED.ipynb)
- [Experimental results](final_submission/Coursework/Code/analysis_outputs/)
- [Run protocol](final_submission/Coursework/Code/RUN_PROTOCOL.md)
- [Claim-to-evidence mapping](final_submission/Coursework/Code/CLAIM_TO_EVIDENCE.csv)
- [Validation record](final_submission/Coursework/Code/FINAL_VALIDATION_RECEIPT.md)

### Supplementary research materials

- [Reproduction instructions](final_submission/Research_Bonus/Online_Resource_1/README.md)
- [Literature verification](final_submission/Research_Bonus/Online_Resource_1/LITERATURE_VERIFICATION.md)
- [Direct feedback contrast analysis](final_submission/Research_Bonus/Online_Resource_1/scripts/feedback_contrasts.py)
- [Exploratory forecasting references](final_submission/Research_Bonus/Online_Resource_1/exploratory/)
- [RTX 50-series execution evidence](final_submission/Coursework/Code/Additional_RTX50_Evidence/)

### Direct feedback contrast reproduction

From the repository root:

    cd final_submission/Research_Bonus/Online_Resource_1
    python scripts/feedback_contrasts.py . --output reproduced_contrasts

This analysis recomputes twelve feedback-response contrasts
from the 540 archived recurrent fits. It distinguishes
between-seed variability from sensitivity to evaluation
origins. No additional model training is performed.

### Interpretation and limitations

The recurrent factorial and subsequent baseline comparisons
use previously inspected test periods. The additional
analyses are descriptive rather than prospectively confirmatory.

The polynomial NVAR and pretrained Chronos-2 experiments
are separate exploratory references, not matched-budget
members of the recurrent factorial. The Chronos-2 point
forecast corresponds to the median in the recorded API version.

The supplied evidence supports numerical replay and verification.
Full independent GPU retraining and generalization to untouched
evaluation periods have not been established.

### Authors

Muhammed Nehan Poovan Kulathil and Ahmed Nagi.

College of Engineering and Information Technology,
Ajman University, United Arab Emirates.

