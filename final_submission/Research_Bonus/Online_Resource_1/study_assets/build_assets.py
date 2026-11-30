"""Regenerate the manuscript tables and vector figures from cached results.

The manuscript text in main.tex is edited separately. This script never fits a
forecast model. Run it with the locked scientific Python environment.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from architecture_sensitivity import run
from study_plots import figures

TASKS = {"mg": "Mackey--Glass", "electricity": "Electricity"}
MODELS = ("RNN", "LSTM", "GRU", "ESN", "N-HiTS", "PatchTST")
MAIN_TERMS = {
    "C(architecture)": "Architecture",
    "C(tbptt)": "Gradient span",
    "C(clip)": "Clipping",
    "C(forcing)": "Training feedback",
    "C(architecture):C(forcing)": r"Architecture $\times$ feedback",
}


def number(value, digits=3):
    return f"{value:.{digits}f}"


def probability(value, digits=3):
    if value == 0:
        return "0"
    if value < .001:
        mantissa, exp = f"{value:.{digits - 1}e}".split("e")
        return rf"\({mantissa}\times10^{{{int(exp)}}}\)"
    return f"{value:.{digits}g}"


def table(path, columns, header, groups):
    lines = [r"\begin{tabular}{" + columns + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for name, rows in groups:
        if name:
            lines.append(rf"\multicolumn{{{len(header)}}}{{@{{}}l}}{{\textit{{{name}}}}} \\")
        lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tuning_table(source, output):
    tuning = json.loads((source / "tuning_choices.json").read_text(encoding="utf-8"))
    groups = []
    for task, title in TASKS.items():
        rows = []
        for model in MODELS:
            c = tuning[task][model]
            if model == "ESN":
                setting = rf"$\rho={c['rho']:g}$, leak {c['leak']:g}, ridge {c['ridge']:g}"
            elif model == "N-HiTS":
                setting = f"Width {c['width']}, dropout {c['dropout']:g}, learning rate {c['lr']:g}"
            elif model == "PatchTST":
                setting = f"Patch {c['patch']}, width {c['width']}, learning rate {c['lr']:g}"
            else:
                setting = f"Learning rate {c:g}"
            rows.append((model, setting))
        groups.append((title, rows))
    table(output / "tuning.tex", "@{}ll@{}", ["Model", "Selected setting"], groups)


def factorial_table(source, output):
    full = pd.read_csv(source / "anova.csv").set_index(["dataset", "term"])
    groups = []
    for task, title in TASKS.items():
        rows = []
        for term, label in MAIN_TERMS.items():
            r = full.loc[task, term]
            rows.append((label, str(int(r.numerator_df)), number(r.F), probability(r.BH_q),
                         number(r.F_HC3), probability(r.BH_q_HC3)))
        groups.append((title, rows))
    table(output / "factorial.tex", "@{}lrrrrr@{}", ["Effect", "df", r"OLS $F$", r"OLS $q$", r"HC3 $F$", r"HC3 $q$"], groups)


def exclusion_table(results, output):
    results = results[results.term.eq("C(architecture):C(forcing)")].set_index(["dataset", "excluded"])
    groups = []
    for task, title in TASKS.items():
        rows = []
        for excluded in ("none", "RNN", "LSTM", "GRU"):
            r = results.loc[task, excluded]
            rows.append((excluded.capitalize() if excluded == "none" else excluded,
                         f"{int(r.numerator_df)}, {int(r.residual_df)}", number(r.F), probability(r.BH_q),
                         number(r.F_HC3), probability(r.BH_q_HC3)))
        groups.append((title, rows))
    table(output / "exclusions.tex", "@{}lrrrrr@{}", ["Omitted", "df", r"OLS $F$", r"OLS $q$", r"HC3 $F$", r"HC3 $q$"], groups)


def followup_table(source, output):
    summary = pd.read_csv(source / "followup_summary.csv")
    summary = summary[(summary.split == "test") & (summary.metric == "rmse_rollout_norm")].set_index(["dataset", "architecture"])
    pairs = pd.read_csv(source / "paired.csv")
    groups = []
    for task, title in TASKS.items():
        group = pairs[pairs.dataset == task].set_index("architecture")
        assert group.reference.nunique() == 1
        ref = group.reference.iloc[0]
        rows = []
        for model in MODELS:
            value = summary.loc[(task, model)]
            assert value.n == 5
            if model == ref:
                difference, bounds, p = "--", "--", "--"
            else:
                row = group.loc[model]
                difference = number(row["mean"])
                bounds = f"[{number(row.t_low)}, {number(row.t_high)}]"
                p = probability(row.p_holm)
            rows.append((model, number(value["mean"]), number(value.sd), difference, bounds, p))
        groups.append((f"{title} (reference: {ref})", rows))
    table(output / "followup.tex", "@{}lrrrrr@{}", ["Model", "Mean", "SD", r"$\Delta$", r"95\% interval", r"Holm $p$"], groups)


def build(source, project, diagnostics):
    tables_dir, figures_dir = project / "tables", project / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results = run(source / "factorial.csv", diagnostics)
    tuning_table(source, tables_dir)
    factorial_table(source, tables_dir)
    exclusion_table(results, tables_dir)
    followup_table(source, tables_dir)
    factorial = pd.read_csv(source / "factorial.csv")
    leads = pd.read_csv(source / "leads.csv")
    pairs = pd.read_csv(source / "paired.csv")
    figures(figures_dir, factorial, leads, pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("diagnostics", type=Path)
    args = parser.parse_args()
    build(args.data, args.project, args.diagnostics)

