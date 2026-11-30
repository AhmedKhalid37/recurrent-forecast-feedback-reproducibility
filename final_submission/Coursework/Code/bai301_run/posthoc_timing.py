"""Summarize recorded recurrent-factorial timing without changing the locked evidence."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


TASKS = ("mg", "electricity")
MODELS = ("RNN", "LSTM", "GRU")
EPOCH = "mean_epoch_seconds_excluding_first"
TARGET = "time_to_train_mse_0_1"


def summarize(source, output):
    groups = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["architecture"] in MODELS:
                groups[row["dataset"], row["architecture"]].append(row)
    assert set(groups) == set(product(TASKS, MODELS))
    summary = []
    for key in product(TASKS, MODELS):
        rows = groups[key]
        assert len(rows) == len({r["fit_id"] for r in rows}) == 90 and all(r["status"] == "ok" for r in rows)
        epochs = [float(r[EPOCH]) for r in rows]
        attained = [float(r[TARGET]) for r in rows if r[TARGET]]
        assert all(isfinite(s) and s > 0 for s in [*epochs, *attained])
        summary.append(dict(dataset=key[0], architecture=key[1], fits=len(rows),
                            mean_epoch_seconds_excluding_first=mean(epochs), sd_epoch_seconds_excluding_first=stdev(epochs),
                            fits_reaching_train_mse_le_0_1=len(attained),
                            mean_seconds_to_train_mse_le_0_1=mean(attained) if attained else None,
                            sd_seconds_to_train_mse_le_0_1=stdev(attained) if len(attained) > 1 else None))
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(f"Post hoc timing summary completed {datetime.now().astimezone().isoformat()}.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factorial_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    summarize(args.factorial_csv, args.output_csv)
