# OpenAI Codex generated the notebook wrapper for the committed BAI301 run code.
import json
from pathlib import Path

cells = [
    ("markdown", """# BAI301 forecasting submission

The recorded datasets are synthetic Mackey–Glass and [Monash Electricity Hourly version 3](https://doi.org/10.5281/zenodo.4656140). The experiment compares three recurrent architectures, a fixed reservoir and two compact direct methods. The Windows timing and RTX 5070 Ti device are printed from the saved run metadata below.

OpenAI ChatGPT/Codex assisted with implementation, analysis, figures, writing and this revision. Anthropic Claude assisted with draft reviews, verification, the fixed-hypothesis HC3 implementation and revision instructions. The direct architectures follow Challu et al. (N-HiTS) and Nie et al. (PatchTST). The authors must verify all statements and acknowledge any further assistance.

Use the pinned environment from the repository and open this notebook from its root. This notebook defaults to auditing a verified cache. Set BAI301_MODE to smoke for a fresh reduced pipeline check, or retrain for the full GPU protocol. Smoke outcomes are never reportable. Earlier test outcomes were visible, so the test period is a reused holdout.
"""),
    ("code", """import os
from pathlib import Path
from bai301_run.run import run

mode = os.environ.get("BAI301_MODE", "cache")
archive = os.environ.get("BAI301_ELECTRICITY_ARCHIVE")
archive = Path(archive) if archive else None
if mode == "smoke":
    run_path = run(Path("outputs/smoke"), archive, True, "extension")
elif mode == "retrain":
    run_path = run(Path("outputs/full"), archive, False, "extension")
elif mode == "cache":
    run_path = Path(os.environ.get("BAI301_CACHE", "evidence"))
else:
    raise ValueError(mode)
print("Mode:", mode)
"""),
    ("code", """import hashlib
import json
import math
import numpy as np
import pandas as pd
from IPython.display import display

config = json.loads((run_path / "config.json").read_text())
runtime = json.loads((run_path / "environment/runtime.json").read_text())
assert (mode == "smoke") == (config["PRESET"] == "smoke")
display(runtime)
fit_records = []
for path in sorted(run_path.glob("fits/*/*/record.json")):
    row = json.loads(path.read_text())
    assert row["identity"]["run_commit"] == config["CODE_COMMIT"]
    assert row["identity"]["config_id"] == run_path.name or mode == "cache"
    assert row["identity"]["data"] == [config["MG_SHA256"], config["ELECTRICITY_SHA256"]]
    for name, expected in row["files"].items():
        assert hashlib.sha256((path.parent / name).read_bytes()).hexdigest() == expected
    for name, prefix in (("validation.npz", "val_"), ("test.npz", "test_")):
        if name not in row["files"] or row["status"] != "ok":
            continue
        with np.load(path.parent / name) as values:
            residual = values["predictions"].astype("d") - values["targets"].astype("d")
            nrmse = math.sqrt(float(np.square(residual).sum()) / residual.size)
            mae = float(np.abs(residual).sum()) / residual.size * float(values["train_std"])
            bias = float(residual.sum()) / residual.size * float(values["train_std"])
            np.testing.assert_allclose([nrmse, mae, bias],
                [row[prefix+"rmse_rollout_norm"], row[prefix+"mae"], row[prefix+"signed_error"]],
                rtol=1e-10, atol=1e-10)
    fit_records.append({**row, "stage": row["identity"]["group"]})
assert fit_records, "The requested evidence directory does not contain fit records."
results = pd.DataFrame(fit_records)
display(results.groupby(["stage", "status"]).size().rename("Recorded fits"))
print("Recorded fit wall seconds, summed:", round(results.elapsed_wall_s.sum(), 2))
"""),
    ("code", """from bai301_run.analyze import analyze
data = analyze(run_path, run_path / "analysis")
display(data["baseline"])
display(data["followup_summary"])
if "anova" in data:
    display(data["anova"])
"""),
]
nb = {
    "cells": [],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4, "nbformat_minor": 5,
}
for index, (kind, source) in enumerate(cells,1):
    cell = {"cell_type":kind, "metadata":{}, "id":f"bai301-{index}", "source":source.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
Path("BAI301_Final_Submission.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")

