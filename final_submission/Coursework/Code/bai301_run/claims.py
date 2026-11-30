# OpenAI Codex: a source-line claim index for the generated LaTeX files.
import argparse
import csv
from pathlib import Path
import re

NUMBERS=re.compile(r"(?<![A-Za-z\\])[+-]?\d+(?:[,.]\d+)*(?:e[+-]?\d+)?",re.I)


def source_for(section,block,line):
    l=line.lower()
    if section=="References" or "\\bibitem" in line or "\\url{" in line:
        return ("Primary-source bibliography","Linked articles and dataset")
    if section.casefold()=="related work":
        return ("LITERATURE_VERIFICATION.md","Primary-source readings and comparison")
    if block=="Evidence":
        return ("RUN_SELECTION.json plus verification.json or archive-verification.json","Run and source identity")
    if "Appendix G" in section or block=="Gradient behaviour":
        return ("posthoc_gradient_norms.csv; posthoc_gradient_audit.json; saved history.json and record.json","Post hoc pre-clip thresholds and diverged-fit counts")
    if "Appendix H" in section or block=="Training time":
        return ("posthoc_training_timing.csv; factorial.csv; bai301_run/engine.py","Post hoc recurrent timing and observed threshold attainment")
    if block=="Hardware verification":
        return ("hardware_verification.json; saved runtime.json and GPU driver capture","Current host details and matching run-time GPU and driver")
    if "analysis change" in l or "rule for including the two additional seeds" in l:
        return ("REPORTING_AMENDMENT.md; CHANGE_LOG.md","Reporting amendment and disclosed prior access")
    if "Appendix F" in section or "extension sensitivity" in l or "from three to five factorial seeds" in l:
        return ("extension_sensitivity.csv; three_seed_reference/; anova.csv; anova_without_lstm.csv","Same-run subset and complete extension comparison")
    if block in ("Abstract","Conclusion") or "\\abstract{" in l:
        return ("baseline.csv; followup_summary.csv; anova.csv; anova_without_lstm.csv; verification.json","Conditional comparisons and fit counts")
    if block=="Data":
        return ("data_audit.json; RUN_PROTOCOL.md","Preprocessing, distribution and windows")
    if "method" in section.lower() and ("\\cite" not in l):
        return ("RUN_PROTOCOL.md; tuning_choices.json; bai301_run/engine.py; selected.csv","Fixed controls and selected hyperparameters")
    if "Table 1." in block:
        return ("baseline.csv","Exact deterministic validation/test scores")
    if "Table 2." in block:
        return ("selected.csv","Three original-seed validation-selected model fit records")
    if "Table 3." in block:
        return ("selected.csv","Fit-seconds definition and peak MiB by fit")
    if "Table 4." in block:
        return ("anova.csv; anova_without_lstm.csv","Type II fixed-design F values and adjusted p values")
    if "Table 5." in block:
        return ("factorial.csv; contrasts.csv; clipping.csv","Paired contrasts, memory and preclip norms")
    if "Table 6." in block:
        return ("followup.csv; followup_summary.csv","Five-seed split-level estimates")
    if "Table 7." in block:
        return ("leads.csv","Four stated test leads")
    if "C1." in block or "fig:pair" in l or "holm" in l:
        return ("paired.csv","Within-seed paired differences and adjustments")
    if "C2." in block:
        return ("residuals.csv","Residual and constant variance diagnostic tests")
    if "A1." in block:
        return ("data_audit.json","Per-split indexes, sizes and statistics")
    if "A2." in block or "hyperparameters selected on validation" in block.lower():
        return ("tuning_choices.json; selected.csv; followup.csv","Validation recipe selection")
    if "E1." in block or ("follow-up test nrmse by seed" in block.lower()):
        return ("followup.csv","Per-seed validation/test metrics")
    if "rq1" in l or "rq2" in l or block in ("Truncation","Clipping"):
        return ("anova.csv; contrasts.csv; factorial.csv","Architecture interactions, matched spans and clipping, uncertainty")
    if "learned weakly" in l or "interaction therefore depends" in l or "interaction is no longer detected" in l or "rq3" in l or "without lstm" in l or block=="Feedback" or "epoch-1 checkpoint" in l:
        return ("anova.csv; anova_without_lstm.csv; factorial.csv; baseline.csv","Architecture-by-feedback sensitivity and electricity LSTM learning")
    if "rq4" in l or "esn test nrmse" in l or "size sweep" in l or block=="Reservoir accuracy and cost":
        return ("factorial.csv; selected.csv; followup_summary.csv; paired.csv","ESN failures, timing and uncertainty")
    if "rq5" in l or "fig:leads" in l or block=="Forecast horizon" or ("test nrmse" in l and "lead 100" in l):
        return ("leads.csv; baseline.csv; followup_summary.csv","Lead and baseline comparisons")
    if "failure analysis" in l or "l2 displacement" in l:
        return ("mg_validation_phase.csv; electricity_lstm_validation.csv; electricity_diagnostics.csv; gru_lag.csv; baseline.csv; followup_summary.csv","Error breakdowns")
    if "figure b1" in l or "fig:feedback" in l or "always:" in l:
        return ("factorial.csv; feedback.png","Factorial feedback summaries")
    if "figure b2" in l or "fig:esn" in l:
        return ("factorial.csv; esn.png","All size-sweep observations")
    if "figure 1." in l:
        return ("leads.csv; lead_errors.png","Lead curves")
    if "figure c1." in l:
        return ("example_forecasts.csv; example.png","First evaluated test origin, seed 42")
    if "figure c2." in l:
        return ("Fit history.json files; training.png","Epoch traces")
    if "validation" in l and any(word in l for word in ("daily","constant","range","training mean","shapiro","t interval")):
        return ("baseline.csv; factorial.csv; followup_summary.csv; residuals.csv; paired.csv","Validation baselines, diagnostics and conditional comparisons")
    return ("RUN_PROTOCOL.md; data_audit.json; analysis tables and linked references","Protocol constants or generated summary")


def build(paths, output):
    table_types={"document","fontspec","geometry","includegraphics","setlength","vspace","hypersetup","documentclass",
                 "usepackage","end{tabular","bottomrule","toprule","midrule","clearpage"}
    rows=[]
    for path in paths:
        section,block="Front matter",""
        for i,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
            line=line.strip()
            if r"\par\small " in line and r"\includegraphics" in line:
                line=line.split(r"\par\small ",1)[1]
            section_heading=re.fullmatch(r"\\section\*?\{(.+)\}",line)
            if section_heading:
                section=section_heading.group(1)
                block=""
            if r"\begin{thebibliography}" in line:
                section="References"
                block=""
                continue
            label=re.search(r"\\label\{tab:(\d+)\}",line)
            if label:
                block=f"Table {label[1]}."
            elif r"\textbf{Table " in line:
                block=line.split(r"\textbf{",1)[1].split("}",1)[0]
            elif r"\caption{Table " in line:
                block=line.split(r"\caption{",1)[1].split("}",1)[0]
            elif r"\textbf{Evidence" in line:
                block="Evidence"
            elif r"\textbf{" in line and line.startswith(r"\noindent"):
                block=line.split(r"\textbf{",1)[1].split(".",1)[0]
            if line.startswith(r"\bottomrule"):
                block=""
            if any(line.startswith("\\"+x) for x in table_types):
                continue
            numbers=NUMBERS.findall(line)
            if not numbers:
                continue
            source,transform=source_for(section,block,line)
            rows.append(dict(document=path.name,source_line=i,section=section,
                             numbers="; ".join(numbers),claim=line,evidence=source,derivation=transform))
    with output.open("w",encoding="utf-8-sig",newline="") as f:
        fieldnames=list(rows[0])
        w=csv.DictWriter(f,fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("source",type=Path,nargs="+")
    args=p.parse_args()
    print(f"{build(args.source,args.output)} indexed lines")
