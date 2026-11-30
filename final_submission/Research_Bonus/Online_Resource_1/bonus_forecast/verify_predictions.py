"""Independently recompute the reported test scores from the saved forecast arrays."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(final, original_run, new_summary):
    listed = pd.read_csv(new_summary).set_index(["dataset", "seed"])
    checked = 0
    for task, count in (("mg", 48), ("electricity", 38)):
        # Match the test origins and targets in an original study prediction.
        for path in (original_run / "fits" / "followup").glob("*/record.json"):
            if json.loads(path.read_text(encoding="utf-8"))["dataset"] == task:
                old_path = path.parent / "test.npz"
                break
        else:
            raise ValueError(f"No original forecast for {task}")
        with np.load(old_path, allow_pickle=False) as old:
            for folder in sorted((final / task).glob("seed-*")):
                r = json.loads((folder / "record.json").read_text(encoding="utf-8"))
                path = folder / "test.npz"
                assert digest(path) == r["predictions_sha256"]
                if (folder / "weights.pt").exists():
                    assert digest(folder / "weights.pt") == r["weights_sha256"]
                with np.load(path, allow_pickle=False) as archive:
                    assert archive["predictions"].shape == (count, 100)
                    for key in ("targets", "origins", "train_mean", "train_std"):
                        np.testing.assert_array_equal(archive[key], old[key])
                    delta = archive["predictions"].astype("float64") - archive["targets"]
                    scale = float(archive["train_std"])
                values = delta.ravel().tolist()
                scores = {
                    "rmse_rollout_norm": math.sqrt(math.fsum(x*x for x in values) / len(values)),
                    "mae": scale * math.fsum(map(abs, values)) / len(values),
                    "signed_error": scale * math.fsum(values) / len(values),
                }
                scores["rmse_rollout"] = scale * scores["rmse_rollout_norm"]
                for lead in (1, 20, 50, 100):
                    errors = delta[:, lead-1].tolist()
                    scores[f"nrmse_{lead}"] = math.sqrt(math.fsum(e*e for e in errors) / len(errors))
                    scores[f"rmse_{lead}"] = scale * scores[f"nrmse_{lead}"]
                for key, value in scores.items():
                    assert math.isclose(value, r["test"][key], rel_tol=1e-12, abs_tol=1e-10), (folder, key)
                    if folder.name != "seed-42-repeat":
                        assert math.isclose(value, float(listed.loc[(task, r["seed"]), key]),
                                            rel_tol=1e-12, abs_tol=1e-10), (folder, key)
                checked += 1
    if checked != 12:
        raise AssertionError(f"Expected 12 final prediction files, checked {checked}")
    print("12 final prediction files, original origins and targets, hashes, records and CSV metrics verified.")



def verify_intervals(new_fits, original_analysis, comparisons):
    """Cross-check comparisons with SciPy's public confidence-interval APIs."""
    from scipy import stats

    seeds = [42, 123, 2026, 1701, 3255]
    new = pd.read_csv(new_fits).set_index(["dataset", "seed"])
    old = pd.read_csv(original_analysis / "followup.csv").set_index(["dataset", "architecture", "seed"])
    pairs = pd.read_csv(comparisons)
    for task, table in pairs.groupby("dataset"):
        fresh = np.array([new.loc[(task, seed), "rmse_rollout_norm"] for seed in seeds])
        assert len(table) == 6
        adjusted_raw = {"paired": [], "welch": []}
        for row in table.itertuples():
            reference = np.array([old.loc[(task, row.reference, seed), "test_rmse_rollout_norm"] for seed in seeds])
            diff = fresh - reference
            for seed, difference in zip(seeds, diff):
                np.testing.assert_allclose(difference, getattr(row, f"delta_seed_{seed}"), rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(diff.mean(), row.mean_difference, rtol=1e-11, atol=1e-12)
            for label, result in (("paired", stats.ttest_rel(fresh, reference)),
                                  ("welch", stats.ttest_ind(fresh, reference, equal_var=False))):
                low, high = result.confidence_interval(.95)
                expected = [getattr(row, f"{label}_{name}") for name in ("low", "high", "p")]
                np.testing.assert_allclose([low, high, result.pvalue], expected, rtol=1e-10, atol=1e-12)
                adjusted_raw[label].append(result.pvalue)
        for label, p_values in adjusted_raw.items():
            rank = np.argsort(p_values)
            holm = np.empty(len(rank))
            holm[rank] = np.minimum(1, np.maximum.accumulate(np.asarray(p_values)[rank] * np.arange(len(rank), 0, -1)))
            np.testing.assert_allclose(holm, table[f"{label}_holm"], rtol=1e-10, atol=1e-12)
    print("Paired and Welch intervals, seed differences, raw tests and Holm corrections independently verified.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("final", "original_run", "new_summary"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    verify(a.final, a.original_run, a.new_summary)
