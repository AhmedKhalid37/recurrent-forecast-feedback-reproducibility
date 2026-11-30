# Deviations

The original test periods had been inspected. The new baseline comparison and original architecture exclusions are post hoc. The original extra-seed inclusion rule changed after three-seed results had been reviewed and before anyone examined extension performance. Five-seed results use the disclosed amended rule.

The first attempt at each Mackey-Glass tuning configuration failed before model construction. PyTorch on this Windows system required explicit CUDA initialization before resetting peak memory statistics. The runner now initializes CUDA before collecting memory statistics. Every original failed attempt is preserved, and the same grid is retried in a separate directory per configuration. No validation or test forecast was produced by the failed attempts.

The original CUDA N-HiTS run used deterministic algorithms in warn-only mode for linear-interpolation backward, which lacked a deterministic CUDA implementation. Cached replay uses the saved predictions. A full retrain may differ for this reason.

The public retraining launcher removes the historical time gate and local completion stamps. The original frozen model, training logic, statistics module and fixed seeds are retained. Archived three-seed tables omit three identity fields retained by the regeneration command. All recorded values of the shared columns match. Failed new-baseline attempt records are copied with local absolute paths removed from traceback text. The unmodified records are retained locally.

Fresh-clone verification exposed a Git display difference in shortened blob hashes when comparing the PyPOTS patch. Patch validation now uses full blob hashes. The context around the patch was shortened to avoid carrying an upstream email address. Neither change alters the patched Python source.

After test scoring, the detection-ledger table generator was adjusted to fit the manuscript margins. The first rendered output was retained locally. The fit, metric, interval and decision code stayed unchanged, and the released numeric CSVs matched the first replay byte for byte.

- Added separately labeled post hoc NVAR and Chronos-2 references; no original fit, selection or prediction changed. NVAR divergence is retained. Corrected point-forecast interpretation (median). Added portable verifier, explicit normalization comparison, training-cap limitation and ledger layout.
- Local replay uses documented diagnostic tolerances; non-identical graphics require visual review rather than a byte-level pass. No new GPU retraining is claimed.
