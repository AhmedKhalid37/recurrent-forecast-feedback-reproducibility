# Separate exploratory references

These are post hoc, not part of the five-seed matched recurrent factorial. The raw API columns named `mean` and `median` are exactly equal in all saved forecasts; Chronos-2 2.3.2 returned the 0.5 quantile under the API name mean. Interpret the point forecast as the median. The raw exports are retained unchanged. Model revision and environment are recorded. Pretraining overlap is unknown.

`python exploratory/verify_exploratory.py --output reproduced/manuscript/tables/exploratory.tex` verifies the saved forecasts and regenerates the table. `python exploratory/nvar_baseline.py --output recomputed_nvar` repeats all 40 polynomial validation fits and both selected test evaluations without overwriting the archived data. The selected electricity candidate diverges; do not reselect based on test outcomes. Five artificial seeds would not constitute independent deterministic fits.

Source: Gauthier et al. (2021), DOI 10.1038/s41467-021-25801-2; independently implemented polynomial NVAR. Chronos-2 model: https://huggingface.co/amazon/chronos-2, pinned in provenance JSON. OpenAI ChatGPT assisted with the independent implementation, verification and documentation.

For an independent polynomial rerun in the recorded Windows environment, install `python -m pip install -r exploratory/requirements-nvar.txt` in addition to the replay dependencies. The local independent CPU check used scikit-learn 1.8.0. The archived Chronos-2 evaluation can be checked without installing Chronos.
