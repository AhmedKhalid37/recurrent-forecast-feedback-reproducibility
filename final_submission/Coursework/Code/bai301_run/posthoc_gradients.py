"""Post hoc description of pre-clip gradient histories in the locked factorial."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, quantiles


ARCHITECTURES = ("RNN", "LSTM", "GRU")
TASKS = ("mg", "electricity")
SEEDS = (42, 123, 2026, 1701, 3255)
GROUPS = ("factorial-base", "factorial-extension")


def summarize(evidence, output):
    by_condition = defaultdict(list)
    fits = Counter()
    seen = set()
    run_statuses = defaultdict(Counter)
    for group in GROUPS:
        for record_path in sorted((evidence / "fits" / group).glob("*/record.json")):
            record = json.loads(record_path.read_bytes())
            identity = record["identity"]
            assert identity["config_id"] == evidence.name and identity["group"] == group
            task, model, seed = (record[name] for name in ("dataset", "architecture", "seed"))
            assert task in TASKS and seed in (SEEDS[:3] if group == GROUPS[0] else SEEDS[3:])
            run_statuses[model]["fits"] += 1
            run_statuses[model]["status_" + record["status"]] += 1
            run_statuses[model]["flagged_diverged"] += int(record["diverged"])
            if model == "ESN":
                continue
            assert model in ARCHITECTURES
            clipping = record["clip"]
            span, feedback = record["tbptt"], record["forcing"]
            spec = (task, model, seed, span, clipping, feedback)
            assert type(clipping) is bool and spec not in seen
            seen.add(spec)
            history_bytes = record_path.with_name("history.json").read_bytes()
            assert sha256(history_bytes).hexdigest() == record["files"]["history.json"]
            history = json.loads(history_bytes)
            assert [epoch["epoch"] for epoch in history] == list(range(1, 31))
            norms = [norm for epoch in history for norm in epoch["grad_norms_preclip"]]
            assert len(norms) == record["optimizer_updates"] == 240
            assert all(isfinite(norm) and norm >= 0.0 for norm in norms)
            assert isclose(mean(norms), record["gradient_norm_mean"], rel_tol=1e-12, abs_tol=1e-12)
            if clipping:
                rate = sum(norm > 1.0 for norm in norms) / len(norms)
                assert isclose(rate, record["clipping_fraction"], rel_tol=1e-12, abs_tol=1e-12)
            key = task, model, clipping
            fits[key] += 1
            by_condition[key].extend(norms)

    expected = set(product(TASKS, ARCHITECTURES, SEEDS, (20, 50, "full"), (False, True),
                           ("always", "scheduled", "never")))
    assert seen == expected and run_statuses["ESN"]["fits"] == 30
    rows = []
    for task, model, clipping in product(TASKS, ARCHITECTURES, (False, True)):
        key = task, model, clipping
        norms = by_condition[key]
        assert fits[key] == 45 and len(norms) == 10800
        rows.append({"dataset": task, "architecture": model, "clipping": "1.0" if clipping else "off",
                     "fits": fits[key], "updates": len(norms), "median_preclip_norm": median(norms),
                     "p95_preclip_norm": quantiles(norms, n=100, method="inclusive")[94],
                     "updates_norm_gt_1": sum(norm > 1.0 for norm in norms),
                     "updates_norm_gt_10": sum(norm > 10.0 for norm in norms)})
    summary = {"post_hoc": True, "strict_thresholds": [1.0, 10.0], "recurrent_fits": len(seen),
               "recurrent_updates": sum(row["updates"] for row in rows),
               "recurrent_diverged": sum(run_statuses[model]["flagged_diverged"] for model in ARCHITECTURES),
               "reservoir_fits": run_statuses["ESN"]["fits"], "run_statuses": run_statuses}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "posthoc_gradient_norms.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "posthoc_gradient_audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print(json.dumps({"completed": datetime.now().astimezone().isoformat(), **summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.evidence, args.output)
