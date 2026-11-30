"""Match original refits by experimental identity and compare saved prediction arrays."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("factorial-base", "factorial-extension", "followup")
RTOL = 1e-5
ATOL = 1e-6


def catalog(root):
    data = {}
    for group in GROUPS:
        for path in sorted((root / "fits" / group).glob("*/record.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            keys = row["identity"]
            key = (group, json.dumps(keys["spec"], sort_keys=True), json.dumps(keys["hyper"], sort_keys=True))
            if key in data:
                raise ValueError(f"Multiple fit records for {key}")
            data[key] = (path.parent, row)
    return data


def compare(archived, rerun, output):
    source, current = catalog(archived), catalog(rerun)
    rows = []
    for key, (folder, old) in source.items():
        spec = old["identity"]["spec"]
        values = {"group": key[0], "dataset": spec["dataset"], "architecture": spec["architecture"],
                  "seed": spec["seed"], "spec": key[1], "archive_fit": folder.name}
        if key not in current:
            values["status"] = "missing"
        else:
            new_folder, new = current[key]
            values["retrained_fit"] = new_folder.name
            if old["status"] != "ok" or new["status"] != "ok":
                values["status"] = "fit failed"
            else:
                matches = []
                for name in ("validation", "test"):
                    with np.load(folder / f"{name}.npz", allow_pickle=False) as a, np.load(
                        new_folder / f"{name}.npz", allow_pickle=False
                    ) as b:
                        for field in ("origins", "targets", "train_mean", "train_std"):
                            np.testing.assert_array_equal(a[field], b[field])
                        x, y = a["predictions"], b["predictions"]
                        values[f"{name}_max_abs_difference"] = float(np.max(np.abs(x - y)))
                        matches.append(np.allclose(x, y, rtol=RTOL, atol=ATOL))
                values["test_nrmse_difference"] = new["test_rmse_rollout_norm"] - old["test_rmse_rollout_norm"]
                values["status"] = "within tolerance" if all(matches) else "outside tolerance"
        rows.append(values)
    result = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Checked {len(source)} archived identities against {len(current)} refits with rtol={RTOL}, atol={ATOL}.")
    print(result.status.value_counts().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archived", "rerun", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    compare(a.archived, a.rerun, a.output)
