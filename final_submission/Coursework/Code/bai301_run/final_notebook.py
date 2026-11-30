# OpenAI Codex: create a clean-kernel, one-evidence-run submission notebook.
import argparse
import json
from pathlib import Path

INTRO = """# BAI301 forecast evaluation

The datasets are a synthetic Mackey–Glass sequence and the [Monash Electricity Hourly archive](https://doi.org/10.5281/zenodo.4656140). Set up the pinned environment as described in the README and open this notebook from the extracted archive. Restart the kernel and run every cell to verify the cached evidence, regenerate the figures and reproduce the displayed analyses in `reproduced_analysis`.

OpenAI ChatGPT/Codex assisted with code drafting and editing, manuscript organization, figure-generation scripts, archive checks, analysis and LaTeX preparation. Anthropic Claude assisted with draft reviews, verification, the Type II HC3 implementation, revision instructions, suggested results and discussion wording, and an independent check of the leave-one-architecture-out analysis. The authors are responsible for the claims, results and presentation. The illustrations and plots are derived from study code and data. No generative-AI imagery is included. Compact N-HiTS and PatchTST implementations follow Challu et al. and Nie et al.

A fresh-extraction cached replay of the previous revision took about 20 seconds on the original Windows 11 host. The original full training run took about 5 h 15 min wall time on an RTX 5070 Ti. This notebook uses the saved five-seed results, regenerates the post hoc gradient audit and summarizes saved training times. See the README for the frozen training-source bundle. Both reused test periods had been seen before the revision.
"""

SETUP = """import json
from pathlib import Path
from datetime import time
import pandas as pd
from IPython.display import Image, display

selection = json.loads(Path("RUN_SELECTION.json").read_text(encoding="utf-8"))
evidence = Path(selection["evidence"])
analysis = Path("reproduced_analysis")
archived = selection["archived"]
mode = "historical archive reanalysis" if archived else "verified CUDA evidence replay"
print(mode)
"""

AUDIT = """if archived:
    from bai301_run.archive import build
    verified = build(evidence, Path("archive_display_exports"), analysis)
    from shutil import copy2
    copy2(evidence / "data/data_audit.json", analysis / "data_audit.json")
    display(verified)
    recorded = pd.read_csv(analysis / "factorial.csv")
    display(recorded[["compute_device", "gpu_name"]].drop_duplicates().reset_index(drop=True))
    print("Archival training time reported by the integrated notebook: approximately 2 h 8 min.")
    print("Historical fit records verify the saved NRMSE exports. Full model predictions were unavailable for retrospective MAE or signed-error recomputation.")
else:
    from bai301_run.analyze import analyze
    from bai301_run.verify import audit
    limit = time.fromisoformat(selection["freeze_uae"])
    verified = audit(evidence, freeze=limit)
    assert verified["run_id"] == selection["run_id"]
    assert verified["run_code_commit"] == selection["run_code_commit"]
    seeds = len(verified["reported_factorial_seeds"])
    assert seeds == selection["reported_factorial_seeds"]
    display({key: value for key, value in verified.items() if not key.startswith("freeze")})
    results = analyze(evidence, analysis, seeds)
    from shutil import copy2
    copy2(evidence / "data/data_audit.json", analysis / "data_audit.json")
    from bai301_run.supplement import supplement
    supplement(evidence, analysis)
    if seeds == 5:
        from bai301_run.extension_sensitivity import rebuild
        rebuild(analysis)
        from bai301_run.posthoc_gradients import summarize
        from contextlib import redirect_stdout
        from io import StringIO
        with redirect_stdout(StringIO()):
            summarize(evidence, analysis)
        for name in ("posthoc_gradient_norms.csv", "posthoc_gradient_audit.json"):
            shipped = Path("analysis_outputs") / name
            if shipped.is_file():
                assert (analysis / name).read_text().replace("\r\n", "\n") == shipped.read_text().replace("\r\n", "\n")
        from bai301_run.posthoc_timing import summarize as summarize_timing
        name = "posthoc_training_timing.csv"
        shipped_analysis = Path("analysis_outputs")
        source = shipped_analysis / "factorial.csv"
        with redirect_stdout(StringIO()):
            summarize_timing(source if source.is_file() else analysis / "factorial.csv", analysis / name)
        if (shipped_analysis / name).is_file():
            pd.testing.assert_frame_equal(pd.read_csv(analysis / name), pd.read_csv(shipped_analysis / name), check_dtype=False, rtol=1e-10, atol=1e-12)
    runtime = json.loads((evidence / "environment/runtime.json").read_text())
    display({key: value for key, value in runtime.items() if not key.startswith("captured")})
    fit_seconds = [json.loads(p.read_text())["elapsed_wall_s"] for p in evidence.glob("fits/*/*/record.json")]
    print(f"Measured sum of elapsed fit times: {sum(fit_seconds)/3600:.3f} hours ({len(fit_seconds)} attempts).")
"""

VIEWS = """for label in ("baseline", "selected", "followup_summary", "anova", "anova_without_lstm", "contrasts",
              "paired", "residuals", "electricity_lstm_validation", "extension_sensitivity", "posthoc_gradient_norms", "posthoc_training_timing"):
    p = analysis / (label + ".csv")
    if p.is_file() and p.stat().st_size > 2:
        print(label.replace("_", " ").title())
        display(pd.read_csv(p))
for img in ("feedback", "esn", "lead_errors", "paired", "example", "training"):
    p = analysis / (img + ".png")
    if p.is_file():
        display(Image(filename=str(p)))
"""

END = """### Interpreting the evidence

Validation determines tuning, checkpoint selection, and the original recurrent/ESN reference family. The test results are descriptive because the test period was seen before this revision. Mean absolute error, signed error, the daily seasonal naive, added seeds, and new diagnostics are post hoc. The paired intervals summarize seed variation. They do not represent variation across time periods. Wide intervals and extreme finite ESN values are retained.

The rule for including the two additional seeds was changed after the three-seed results had been reviewed and before any extension performance results were examined. The complete verified five-seed factorial is the primary analysis. Original validation selections were retained.

The detected Mackey–Glass interaction therefore depends on including the LSTM, which responds differently: its mean test error is lowest with scheduled feedback (0.649) and highest with self-fed training (0.758), whereas self-fed training is best on average for the RNN and GRU. On this task the LSTM is not a weak learner by validation error: its mean validation NRMSE across 90 factorial fits (0.734) is close to those of the GRU (0.740) and RNN (0.742). Excluding a family also changes the set of conditions compared. Weak LSTM learning was observed on electricity.
"""

def write(path):
    cells=[]
    for i,(kind,source) in enumerate([("markdown",INTRO),("code",SETUP),("code",AUDIT),("code",VIEWS),("markdown",END)],1):
        c=dict(id=f"bai301-final-{i}",cell_type=kind,metadata={},source=source.splitlines(keepends=True))
        if kind=="code":
            c.update(execution_count=None,outputs=[])
        cells.append(c)
    nb=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(
        name="python3",language="python",display_name="Python 3")))
    Path(path).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    write(p.parse_args().path)
