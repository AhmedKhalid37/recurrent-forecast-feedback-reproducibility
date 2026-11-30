"""Build the new comparison figure and TeX tables from the final numeric evidence."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .statistics import BASELINES, DETECTED, REFERENCES, TASKS


def num(value, digits=4):
    if pd.isna(value):
        return "--"
    return f"{value:.{digits}f}"


def prob(value):
    return r"\(<10^{-6}\)" if value < 1e-6 else f"{value:.6f}".rstrip("0").rstrip(".")


def bounds(low, high):
    return "--" if pd.isna(low) else f"[{num(low)}, {num(high)}]"


def tex_table(path, order, header, rows):
    lines = [r"\begin{tabular}{" + order + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_noise(path, ledger):
    layout = r"@{}p{.20\linewidth}llrrl@{}"
    header = r"Claim & Method & Estimate & 95\% interval & Adj. \(p/q\) & Decision \\"
    lines = [
        r"\begingroup\scriptsize\setlength{\tabcolsep}{2pt}",
        r"\begin{longtable}{" + layout + "}",
        r"\caption{Detection ledger for the existing factorial, exclusions and follow-up analyses and the new baseline comparisons. W denotes inconclusive at five seeds (not evidence of equality).}\label{tab:claimnoise}\\",
        r"\toprule", header, r"\midrule", r"\endfirsthead",
        r"\toprule", header, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]
    for task, name in TASKS.items():
        lines.append(r"\multicolumn{6}{@{}l}{\textit{" + name.replace("–", "--") + r"}}\\")
        for r in ledger[ledger.dataset.eq(task)].itertuples():
            estimate = num(r.estimate)
            if r.method in ("OLS", "HC3"):
                estimate = rf"\(F_{{{int(r.numerator_df)},{int(r.residual_df)}}}={num(r.estimate, 3)}\)"
            decision = "Detected" if r.decision == DETECTED else "W"
            lines.append(" & ".join((r.claim.replace(" minus ", " -- "), r.method.replace("Original paired t", "Orig. paired t"), estimate,
                                     bounds(r.low, r.high), prob(r.adjusted_p), decision)) + r" \\")
    lines.extend((r"\end{longtable}", r"\endgroup"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def comparison_plot(comparisons, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1), layout="constrained")
    vertical = np.arange(len(REFERENCES))
    styles = (("paired", "Paired by seed", "#136890", "o", -.11),
              ("welch", "Welch", "#ad4b22", "s", .11))
    for ax, (task, name) in zip(axes, TASKS.items()):
        rows = comparisons[comparisons.dataset.eq(task)].set_index("reference").loc[list(REFERENCES)]
        ax.axvline(0, color="#636870", lw=1, zorder=0)
        for method, label, color, marker, offset in styles:
            mean = rows.mean_difference.to_numpy()
            low = rows[f"{method}_low"].to_numpy()
            high = rows[f"{method}_high"].to_numpy()
            ax.errorbar(mean, vertical + offset, xerr=np.vstack((mean-low, high-mean)), label=label,
                        color=color, fmt=marker, capsize=3, markersize=4, linewidth=1.2)
        ax.set_yticks(vertical, REFERENCES)
        ax.invert_yaxis()
        ax.set_title(f"{name} · {BASELINES[task]}")
        ax.set_xlabel("Test NRMSE difference (new baseline − reference)")
        ax.xaxis.grid(True, color="#e4e7ea")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(output / "new_baseline_comparisons.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / "new_baseline_comparisons.png", dpi=180)
    plt.close(fig)


def build(csv_dir, selections, project):
    tables, figures = project / "tables", project / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summaries = pd.read_csv(csv_dir / "method_summary.csv")
    ledger = pd.read_csv(csv_dir / "claim_noise_ledger.csv")
    comparisons = pd.read_csv(csv_dir / "new_comparisons.csv")
    repeats = pd.read_csv(csv_dir / "seed42_reproduction.csv").set_index("dataset")
    selection_rows, metric_rows, repeat_rows = [], [], []
    for task, name in TASKS.items():
        summary = summaries[summaries.dataset.eq(task)]
        means = summary[summary.metric.eq("rmse_rollout_norm")].sort_values("mean")
        tex_table(tables / f"mean_{task}.tex", "@{}lrrrr@{}",
                  ("Method", "Seeds", "Mean NRMSE", "SD", r"95\% interval"),
                  [(r.method, str(r.n) if r.n else "--", num(r.mean), num(r.sd), bounds(r.ci_low,r.ci_high))
                   for r in means.itertuples()])
        pair = comparisons[comparisons.dataset.eq(task)]
        tex_table(tables / f"diff_{task}.tex", "@{}lrrrrr@{}",
                  ("Reference", r"\(\Delta\)", r"Paired 95\% interval", r"Paired \(p\)", r"Paired Holm \(p\)",
                   r"Welch Holm \(p\)"),
                  [(r.reference, num(r.mean_difference), bounds(r.paired_low, r.paired_high), prob(r.paired_p),
                    prob(r.paired_holm), prob(r.welch_holm)) for r in pair.itertuples()])
        rec = json.loads((selections / f"{task}.json").read_text(encoding="utf-8"))
        c, method = rec["configuration"], BASELINES[task]
        if task == "mg":
            settings = f"{c['variant'].capitalize()}, {c['size']}, {c['loss'].upper()}, LR {c['lr']:g}"
        else:
            settings = f"Width {c['d_model']}, {c['layers']} block(s), K={c['top_k']}, LR {c['lr']:g}"
        selection_rows.append((method, settings, f"{rec['parameters']:,}", str(rec["best_epoch"]), num(rec["validation_nrmse"])))
        metrics = summary[summary.method.eq(method)].set_index("metric")["mean"]
        metric_rows.append((method, f"{metrics['mae']:.5g}", f"{metrics['signed_error']:.5g}",
                            *(num(metrics[f"nrmse_{lead}"]) for lead in (1,20,50,100))))
        repeat = repeats.loc[task]
        repeat_rows.append((method, num(repeat.first_nrmse, 8), num(repeat.repeat_nrmse, 8),
                            f"{repeat.repeat_minus_first:.3g}", f"{repeat.predictions_max_abs_difference:.3g}"))
    tex_table(tables / "new_selection.tex", "@{}llrrr@{}",
              ("Baseline", "Setting", "Parameters", "Epoch", "Val. NRMSE"), selection_rows)
    tex_table(tables / "new_metrics.tex", "@{}lrrrrrr@{}",
              ("Baseline","MAE","Signed error","Lead 1","Lead 20","Lead 50","Lead 100"), metric_rows)
    tex_table(tables / "new_repeats.tex", "@{}lrrrr@{}",
              ("Baseline","Initial NRMSE","Repeat NRMSE",r"\(\Delta\) NRMSE",r"Max. \(|\Delta\) prediction\(|\)"), repeat_rows)
    write_noise(tables / "claim_noise.tex", ledger)
    comparison_plot(comparisons, figures)
