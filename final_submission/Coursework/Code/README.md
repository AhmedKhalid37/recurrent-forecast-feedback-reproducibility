# Coursework code and evidence

Authors: Muhammed Nehan Poovan Kulathil and Ahmed Nagi, Ajman University.
Public repository: https://github.com/AhmedKhalid37/recurrent-forecast (audited commit `725ba444fe090f359776a028e484a0cccb1a51b0`). This local handoff includes later analysis not yet pushed to the repository.

## Run from a clean kernel
Use Windows x64 CPython 3.12.10. Open a terminal **in this Code directory**:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-lock.txt
& .\.venv\Scripts\python.exe -m bai301_run.execute_notebook BAI301_Final_Submission_EXECUTED.ipynb BAI301_Reproduced_EXECUTED.ipynb
```

Or open `BAI301_Final_Submission_EXECUTED.ipynb` from this directory in Jupyter and select Restart Kernel and Run All. The provided notebook already has saved outputs. The cached replay was previously measured at about 20 seconds on the original Windows host, excluding setup; runtime varies. It verifies original data and fit evidence and recreates `reproduced_analysis/`. It does not retrain models. The original full training run took about 5 h 15 min on an RTX 5070 Ti. `RUN_SELECTION.json` identifies the locked evidence. The primary recurrent factorial includes 540 fits, and the reservoir sweep includes 30 fits. Original tuning, follow-ups and additional diagnostics are separately preserved.

## Independent training
The exact frozen training source is in `Frozen_Training_Source/` (historical commit noted there). For a clean standalone training smoke test or full retraining, follow `../../Research_Bonus/Online_Resource_1/README.md` from that directory; its `bai301_run.retrain` launcher does not require the original git bundle. The raw source dataset is available at https://doi.org/10.5281/zenodo.4656140; processed data and verification hashes are included. Do not overwrite the original evidence. This submission does not claim an independent full GPU retrain.

## Additional evidence
`Additional_RTX50_Evidence/` contains Ahmed's executed GPU notebook and all returned results as ordinary files. The journal supplement contains the independently tuned N-BEATS and TimeMixer++ experiments, direct feedback contrasts, and separate exploratory NVAR and Chronos-2 references. See its README for replay, verification, published code pins and licenses. The course and anonymous supplement retain separate evidence layouts so both entry points run independently.

## Attribution and scope
OpenAI ChatGPT/Codex and Anthropic Claude assisted with code, statistics, literature search/summaries, plots, and editing. Source comments identify assistance and external methods; see the course report, `CHANGE_LOG.md`, `RUN_PROTOCOL.md`, and journal supplement for details. The authors are responsible for the work. Five seeds measure initialization/training variability; the two test periods were previously inspected and the added comparisons are descriptive. The deterministic polynomial and pretrained references are separate from the matched factorial. Do not interpret the Chronos-2 API `mean` label as the arithmetic mean; the saved forecasts equal the median.
