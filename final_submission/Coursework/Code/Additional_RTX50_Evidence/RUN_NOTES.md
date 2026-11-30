# RTX 50 notebook run

Completed on 29 November 2026 at 23:22 UAE time. All eight code cells ran in the requested PyTorch 2.8.0+cu128 environment on the NVIDIA GeForce RTX 5070 Ti. Chronos-2 used CUDA 12.8, float32, TF32 disabled and cross-learning disabled, with the Amazon model revision recorded in chronos2_provenance.json.

The executed notebook includes one display fix. Cell 6 preserves the literal spelling of the full-model exclusion label "None" when reading the leave-one-out CSV so the figure shows the full-model points. This does not change the statistical calculation or the CSV. All input archive members were verified byte for byte.

Chronos-2 version 2.3.2 uses the median (0.5 quantile) for the value returned under the API name "mean". The exported columns and the original "official mean" label were kept as generated. Interpret the point forecast as the median. The two forecast columns were checked for exact equality across all 17,200 predictions. See the installed library's chronos/chronos2/pipeline.py, lines 817–820.

The validation-selected electricity NVAR candidate had an unstable test rollout and returned infinite test NRMSE. The notebook kept that result and did not select a replacement from test results.

The original 540 recurrent and 30 reservoir fits were used as archived evidence. The notebook ran 40 NVAR candidate fits and the Chronos-2 zero-shot evaluation. It did not retrain the original models or update the existing submission packages.
