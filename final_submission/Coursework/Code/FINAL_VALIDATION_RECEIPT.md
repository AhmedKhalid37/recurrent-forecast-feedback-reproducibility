# Historical coursework validation receipt (before official Springer revision)

# Local validation receipt

- All three incoming archive manifests and ZIP CRCs matched (32, 5,958 and 2,477 manifest members respectively).
- Final local CPU replay: 57 artifacts checked; numerical and TeX content checks pass. 12 graphics require visual review across environments (no byte-level claim).
- The replay itself independently verified 12 new-baseline prediction files and recomputed paired/Welch intervals, raw tests and Holm corrections.
- The fresh course notebook ran all 3 code cells with 34 saved outputs and zero error outputs after fixing its line-ending comparisons.
- Ahmed's supplied RTX notebook has 8 executed cells and no error outputs; this environment did not rerun the GPU inference. The 17,200 Chronos-2 target/prediction rows, target alignment, pinned revision, median equality and NRMSE were independently checked.
- The independent CPU polynomial rerun selected the same candidates 7 and 12, validation/test NRMSE agreed within 1e-6 relative tolerance; electricity divergence was preserved.
- Revised review PDF compiled locally without undefined references or overfull boxes. It is not Springer typesetting. Official source still requires a publisher-template compile.
- Course report: repository link only. Original data and evidence untouched. No live GitHub changes, Moodle upload, author reading, or full independent GPU retraining was performed.

The current Springer PDF and source are in Research_Bonus; the official template compilation was subsequently completed.
