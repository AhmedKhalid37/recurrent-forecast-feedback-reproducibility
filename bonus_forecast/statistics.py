"""Generate descriptive five-seed results, paired tests and Welch sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SEEDS = (42, 123, 2026, 1701, 3255)
TASKS = {"mg": "Mackey–Glass", "electricity": "Electricity"}
BASELINES = {"mg": "N-BEATS", "electricity": "TimeMixer++"}
REFERENCES = ("RNN", "LSTM", "GRU", "ESN", "N-HiTS", "PatchTST")
METRICS = ("rmse_rollout_norm", "mae", "signed_error", "nrmse_1", "nrmse_20", "nrmse_50", "nrmse_100")
DETECTED = "detected"
WITHIN = "within seed noise / inconclusive at five seeds"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interval(mean, se, df):
    if se == 0.0:
        return mean, mean, 1.0 if mean == 0.0 else 0.0
    half_width = stats.t.ppf(.975, df) * se
    return mean - half_width, mean + half_width, 2 * stats.t.sf(abs(mean / se), df)


def seed_summary(values):
    if len(values) != 5 or not np.isfinite(values).all():
        raise ValueError("Each learned result must have five finite values")
    n = len(values)
    mean = values.mean()
    sd = values.std(ddof=1)
    lower, upper, _ = interval(mean, sd / np.sqrt(n), n - 1)
    return {"n": n, "mean": mean, "sd": sd, "ci_low": lower, "ci_high": upper}


def comparison(values, other):
    differences = values - other
    mean = differences.mean()
    sd = differences.std(ddof=1)
    paired = interval(mean, sd / np.sqrt(len(SEEDS)), len(SEEDS) - 1)
    variances = np.array((values.var(ddof=1) / len(values), other.var(ddof=1) / len(other)))
    denominator = (variances**2 / (len(SEEDS) - 1)).sum()
    df = variances.sum()**2 / denominator if denominator else np.inf
    welch = interval(mean, np.sqrt(variances.sum()), df)
    return {
        **dict(zip((f"delta_seed_{seed}" for seed in SEEDS), differences)),
        "mean_difference": mean, "sd_difference": sd,
        "paired_low": paired[0], "paired_high": paired[1], "paired_p": paired[2],
        "welch_df": df, "welch_low": welch[0], "welch_high": welch[1], "welch_p": welch[2],
    }


def fit_rows(final):
    observations, repeats = [], []
    for dataset, model in BASELINES.items():
        def load_run(label, seed):
            record = load(final / dataset / label / "record.json")
            if record["status"] != "ok" or record["seed"] != seed or record["task"] != dataset:
                raise ValueError(f"Invalid final record for {dataset}/{label}")
            return record
        fits = [load_run(f"seed-{seed}", seed) for seed in SEEDS]
        for record in fits:
            observations.append({"dataset": dataset, "method": model, "seed": record["seed"],
                                 "best_epoch": record["best_epoch"], "parameters": record["parameters"],
                                 "train_seconds": record["train_seconds"],
                                 "peak_gpu_memory_mib": record["peak_gpu_memory_mib"], **record["test"]})
        repeat = load_run("seed-42-repeat", 42)
        if repeat["configuration"] != fits[0]["configuration"]:
            raise ValueError("Reproduction fit uses a different configuration")
        archive = final / dataset
        a, b = archive / "seed-42" / "test.npz", archive / "seed-42-repeat" / "test.npz"
        with np.load(a, allow_pickle=False) as first, np.load(b, allow_pickle=False) as second:
            for key in ("targets", "origins", "train_mean", "train_std"):
                np.testing.assert_array_equal(first[key], second[key])
            maximum_error = np.max(np.abs(first["predictions"] - second["predictions"]))
        first_metric, second_metric = (r["test"]["rmse_rollout_norm"] for r in (fits[0], repeat))
        repeats.append({"dataset": dataset, "method": model, "first_nrmse": first_metric,
                        "repeat_nrmse": second_metric, "repeat_minus_first": second_metric - first_metric,
                        "predictions_max_abs_difference": maximum_error, "exact_predictions": bool(maximum_error == 0)})
    return pd.DataFrame(observations), pd.DataFrame(repeats)


def original_observations(data, deviations):
    followup = pd.read_csv(data / "followup.csv")
    names = {"architecture": "method", **{f"test_{m}": m for m in METRICS[:3]}}
    for lead in (1, 20, 50, 100):
        followup[f"nrmse_{lead}"] = followup[f"test_rmse_{lead}"] / followup.dataset.map(deviations)
    return followup.rename(columns=names)[["dataset", "method", "seed", *METRICS]]


def noise_ledger(analysis, exclusions, comparisons):
    rows = []
    terms = {
        "C(architecture)": "Architecture",
        "C(tbptt)": "Gradient span",
        "C(clip)": "Clipping",
        "C(forcing)": "Training feedback",
    }
    full = pd.read_csv(analysis / "anova.csv")
    exclusions = pd.read_csv(exclusions / "architecture_exclusion_interaction.csv")
    current = full[full.term.isin(terms)].assign(design=lambda x: x.term.map(terms), residual_df=212)
    restrictions = exclusions.assign(design=lambda x: np.where(x.excluded == "none", "Full interaction", "Omit " + x.excluded))
    for r in pd.concat((current, restrictions), ignore_index=True).itertuples():
        for estimator, estimate, q in (("OLS", r.F, r.BH_q), ("HC3", r.F_HC3, r.BH_q_HC3)):
            rows.append(dict(dataset=r.dataset, claim=r.design, method=estimator, estimate=estimate,
                             numerator_df=int(r.numerator_df), residual_df=int(r.residual_df),
                             low=np.nan, high=np.nan, adjusted_p=q, adjustment="BH",
                             decision=DETECTED if q < .05 else WITHIN))
    prior = pd.read_csv(analysis / "paired.csv")
    for r in prior.itertuples():
        rows.append(dict(dataset=r.dataset, claim=f"{r.architecture} minus {r.reference}",
                         method="Original paired t", estimate=r.mean, low=r.t_low, high=r.t_high,
                         adjusted_p=r.p_holm, adjustment="Holm", decision=DETECTED if r.p_holm < .05 else WITHIN))
    for r in comparisons.itertuples():
        for method, low, high, p in (("New paired t", r.paired_low, r.paired_high, r.paired_holm),
                                     ("New Welch t", r.welch_low, r.welch_high, r.welch_holm)):
            rows.append(dict(dataset=r.dataset, claim=f"{r.baseline} minus {r.reference}", method=method,
                             estimate=r.mean_difference, low=low, high=high, adjusted_p=p, adjustment="Holm",
                             decision=DETECTED if p < .05 else WITHIN))
    return pd.DataFrame(rows)


def build(final, analysis, exclusions, data_audit, output):
    output.mkdir(parents=True, exist_ok=True)
    audit = load(data_audit)
    deviations = {task: audit["splits"][task]["train"]["sd"] for task in TASKS}
    fits, repeats = fit_rows(final)
    original = original_observations(analysis, deviations)
    baseline = pd.read_csv(analysis / "baseline.csv")
    baseline = baseline[baseline.split.eq("test")].rename(columns={"architecture": "method"}).copy()
    for lead in (1, 20, 50, 100):
        baseline[f"nrmse_{lead}"] = baseline[f"rmse_{lead}"] / baseline.dataset.map(deviations)
    observations = pd.concat((original, fits[["dataset", "method", "seed", *METRICS]]), ignore_index=True)
    summary = []
    for (task, method), rows in observations.groupby(["dataset", "method"]):
        if set(rows.seed) != set(SEEDS):
            raise ValueError(f"Invalid seed set for {task}/{method}")
        for metric in METRICS:
            summary.append({"dataset": task, "method": method, "metric": metric, **seed_summary(rows[metric])})
    for row in baseline.to_dict(orient="records"):
        for metric in METRICS:
            summary.append({"dataset": row["dataset"], "method": row["method"], "metric": metric,
                            "n": 0, "mean": row[metric], "sd": np.nan, "ci_low": np.nan, "ci_high": np.nan})
    comparisons = []
    for task, new in BASELINES.items():
        aligned = observations[observations.dataset.eq(task)].pivot(index="seed", columns="method", values=METRICS[0]).loc[list(SEEDS)]
        rows = pd.DataFrame([{"dataset": task, "baseline": new, "reference": ref,
                              **comparison(aligned[new].to_numpy(), aligned[ref].to_numpy())} for ref in REFERENCES])
        rows["paired_holm"] = multipletests(rows.paired_p, method="holm")[1]
        rows["welch_holm"] = multipletests(rows.welch_p, method="holm")[1]
        rows["paired_decision"] = np.where(rows.paired_holm < .05, DETECTED, WITHIN)
        rows["welch_decision"] = np.where(rows.welch_holm < .05, DETECTED, WITHIN)
        rows["sensitive"] = rows.paired_decision.ne(rows.welch_decision)
        comparisons.append(rows)
    comparisons = pd.concat(comparisons, ignore_index=True)
    outputs = {
        "new_final_fits": fits, "seed42_reproduction": repeats, "test_metrics_by_seed": observations,
        "method_summary": pd.DataFrame(summary), "new_comparisons": comparisons,
        "claim_noise_ledger": noise_ledger(analysis, exclusions, comparisons),
    }
    for name, frame in outputs.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("final", "analysis", "exclusions", "data_audit", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.final, args.analysis, args.exclusions, args.data_audit, args.output)


if __name__ == "__main__":
    main()
