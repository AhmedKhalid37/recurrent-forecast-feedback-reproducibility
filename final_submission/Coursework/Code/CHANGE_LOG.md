# Change log and evidence decisions

## Frozen plan and deadline

- Protocol committed as `0591d56` before any new measurements. Training source tagged locally as `bai301-rtx-rerun-code` at `2f38eb363aeaad616dbf47a9afff0b3677ad76d4`. The runner began at 14:55 UAE time.
- The author specified a five-hour delivery window at the 15:06 update. The initial reporting cutoff was 19:35 UAE time. After timing the machinery and verifying a complete package from a fresh ZIP extraction, the 16:35 scheduling update set the final extension cutoff to 19:48 UAE time. The base package can be verified independently before that. This decision used execution and packaging times before inspecting any new fitted-model scores. If the five-seed extension is incomplete at 19:48, report the complete three-seed factorial and all five-seed follow-ups. A base or follow-up failure invokes the verified integrated archive as the fallback.
- **19:45 UAE time, author-directed reporting amendment.** The 19:48 cutoff is superseded. If all 228 extension fits finish and the separate five-seed package passes verification by 21:15, use the full five-seed factorial, regardless of performance. Otherwise use the byte-identical tested three-seed package. Lock reportable results by 22:00. This additional time lets the already-queued extension finish and be verified without risking the tested backup. The three-seed factorial and five-seed follow-ups were already available and inspected. No extension forecast scores, rankings, figures, model comparisons or statistical analyses had been viewed. Fit counts, elapsed times and success statuses had been viewed. Automated package rehearsals also checked hashes and recomputed metrics for partial output files, including extension fits. Their displayed receipts contained counts and pooled numerical-agreement diagnostics without showing extension performance values or comparisons. Original selections remain fixed. See REPORTING_AMENDMENT.md.
- The main run retains the original methods and tuning grids. Optional 144-setting reservoir stability and 64-setting NVAR replays were described in the reviewed versions. The exact grids, replay inputs and code were absent. Both analyses are excluded from deliverable claims.

## Implemented changes and invalidations

- `3325715` extracted RTX notebook definitions into an importable runner and added SHA checks, deterministic seeding, a smoke mode, per-fit cache keys, compressed predictions and targets, validation/tuning logs, checkpoint weights, and additional evaluation metrics.
- Smoke attempt 1 stopped before fitting because the gradient clipping assertion called a cuDNN model in evaluation mode. `be74ea4` placed the assertion model into training mode. No study fits were invalidated.
- Smoke attempt 2 successfully reached the direct-model stage. CUDA's linear-interpolation backward operation in N-HiTS had no deterministic implementation under strict mode. `2f38eb3` enabled deterministic algorithms with warnings for N-HiTS fits only, then restores the strict setting. This preserves the original model and operator. The test did not change any reported run.
- Smoke attempt 3 passed in a fresh kernel, including the six-family repeats and independent prediction checks. Every repeat had a maximum forecast difference of zero on its smoke validation and test windows. This does not prove universal determinism. Sparse CSR support emitted PyTorch's beta-state warning. The smoke N-HiTS exception and the Jupyter loopback transport warnings are documented separately from study results.
- A supplemental CPU check during the queue traced a boundary in TBPTT and confirmed that both the hidden state and generated input had detached there. A forced ARPACK non-convergence exercised the seeded fallback twice with exactly matching scaled matrices. These were mechanics checks, separate from the forecast evidence.
- The exact Mackey–Glass array was rebuilt byte-for-byte on this Windows environment. This matches the archived test persistence value. A different platform's mismatch was reported during earlier review, and its cause remains unresolved.
- A separate checkout verified the original integrated archive against its raw tables and the 342/60 rendered notebook exports. HC3 uses the same Type II tested contrasts as ordinary F. Preliminary *archival* corrected q values are logged separately and never substitute for rerun scores.
- The 10-page reviewed PDF, 11-page Springer PDF and new Overleaf project arrived after the initial folder scan. The revised course source is a separate LaTeX derivative. The anonymous article uses the supplied class and new evidence-driven prose and figures. Historical external numbers are excluded.
- The project brief's six-page report body governs over the research-project example's six-to-eight-page target. The instructor approved this topic. Prior test exposure and provenance uncertainty are acknowledged.
- The original 62-package lock was captured after the previous run. The incompatible freeze was checked into public history at `b7af666`; its capture origin is unknown. It sits outside the current install instructions. The archived Kaggle test exposure is documented. Its influence on study decisions remains unknown.
- The new fit records show run identity and artifacts rather than results inherited from earlier caches. Post hoc work includes MAE, mean signed error, daily seasonal naive, the additional seeds and diagnostics. No original was edited. No remote repository, venue or Moodle upload was made.

## Post-lock presentation and packaging revision

- The authors requested a separate revision of the 20:14 five-seed package. The source assigns the same model colours and line styles in both lead-error panels. The course report, deck, bonus manuscript, notebooks and packaging instructions were rebuilt. The locked package and all fit records, selection files, results CSVs and statistics are preserved. The revision uses cached replay and makes no new fits. The authors confirmed that Moodle can accept the ZIP.

## Round two

- V3 adds a post hoc audit of saved pre-clip gradient histories, with counts for strict norm thresholds above 1 and 10, and reports diverged runs separately from finite ESN errors. The audit was completed at 21:05 UAE time on 29 November 2026. No fit, selection or existing result changed.
- The course report adds the Option B rationale, study contributions, related work, discussion and checked hardware details. The bonus paper supplies the three missing author subjects. The deck needed no statement changes.

## Round three

- The report answers the Option B comparisons by architecture with the saved interaction tests and matched clipping contrasts. Appendix H adds a post hoc training-time summary generated from locked records at 21:25 UAE time. The citations use IEEE style. Prior fit records, selections, analysis tables, figures, deck and bonus materials remain as verified in V3.

## Final consistency pass (30 November 2026)
- Presentation slide 8 now shows only the methods reported in the six-page course report; N-BEATS and TimeMixer++ remain on backup slide 11. Slide PDF regenerated from the PPTX.
- The Additional_RTX50_Evidence notebook's project link now points to https://github.com/AhmedKhalid37/recurrent-forecast. Only that markdown link changed; code cells and outputs are untouched.
- Removed an obsolete administrative item from the handoff notes. The report's disclosure that the added metrics were chosen post hoc is unchanged.
- Removed a personal name from a comment in the anonymous journal supplement's requirements-nvar.txt.
