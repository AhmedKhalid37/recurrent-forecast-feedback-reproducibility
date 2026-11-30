# OpenAI Codex: anonymized Springer-format manuscript built from the matching course evidence.
import argparse
from pathlib import Path
import re
import shutil

from .engine import FULL_CONFIG, GRIDS
from .write_report import (AI, AUTHOR_NAMES, CONCLUSION, CONTRIBUTIONS, FEEDBACK_INTERPRETATION,
                           FEEDBACK_PATTERNS, HORIZON, RQ1, RQ2, RQ4, Evidence, MODELS, TASKS,
                           block, grid_text, heading, num, table, text, tx)

PAPERS = [
    ("pascanu","Pascanu R, Mikolov T, Bengio Y (2013) On the difficulty of training recurrent neural networks. Proc ICML, PMLR 28:1310–1318.", "https://proceedings.mlr.press/v28/pascanu13.html"),
    ("aicher","Aicher C, Foti NJ, Fox EB (2020) Adaptively truncating backpropagation through time to control gradient bias. Proc UAI, PMLR 115:799–808.", "https://proceedings.mlr.press/v115/aicher20a.html"),
    ("bengio","Bengio S, Vinyals O, Jaitly N, Shazeer N (2015) Scheduled sampling for sequence prediction with recurrent neural networks. NeurIPS 28.", "https://proceedings.neurips.cc/paper/2015/hash/e995f98d56967d946471af29d7bf99f1-Abstract.html"),
    ("lamb","Lamb AM, Goyal A, Zhang Y, Zhang S, Courville AC, Bengio Y (2016) Professor forcing: a new algorithm for training recurrent networks. NeurIPS 29.", "https://proceedings.neurips.cc/paper/2016/hash/16026d60ff9b54410b3435b403afd226-Abstract.html"),
    ("greff","Greff K, Srivastava RK, Koutník J, Steunebrink BR, Schmidhuber J (2017) LSTM: a search space odyssey. IEEE Trans Neural Netw Learn Syst 28:2222–2232.", "https://doi.org/10.1109/TNNLS.2016.2582924"),
    ("vlachas","Vlachas PR, Koumoutsakos P (2024) Learning on predictions: fusing training and autoregressive inference for long-term spatiotemporal forecasts. Physica D 470:134371.", "https://doi.org/10.1016/j.physd.2024.134371"),
    ("johnston","Johnston L, Patel V, Cui Y, Balaprakash P (2025) Revisiting the problem of learning long-term dependencies in recurrent neural networks. Neural Netw 183:106887.", "https://www.sciencedirect.com/science/article/pii/S0893608024008165"),
    ("schiller","Schiller JD, Heinrich M, Lopez VG, Müller M (2026) Tuning the burn-in phase in training recurrent neural networks improves their performance. ICLR.", "https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac65e8b9360bca31d52656fa3f9693eb-Abstract-Conference.html"),
    ("iacob","Iacob S, Dambre J (2024) Exploiting signal propagation delays to match task memory requirements in reservoir computing. Biomimetics 9:355.", "https://doi.org/10.3390/biomimetics9060355"),
    ("gauthier","Gauthier DJ, Bollt E, Griffith A, Barbosa W (2021) Next generation reservoir computing. Nat Commun 12:5564.", "https://doi.org/10.1038/s41467-021-25801-2"),
    ("shahi","Shahi S, Fenton FH, Cherry EM (2022) Prediction of chaotic time series using recurrent neural networks and reservoir computing techniques: a comparative study. Mach Learn Appl 8:100300.", "https://doi.org/10.1016/j.mlwa.2022.100300"),
    ("challu","Challu C et al (2023) N-HiTS: neural hierarchical interpolation for time series forecasting. Proc AAAI 37:6989–6997.", "https://doi.org/10.1609/aaai.v37i6.25854"),
    ("nie","Nie Y, Nguyen NH, Sinthong P, Kalagnanam J (2023) A time series is worth 64 words: long-term forecasting with transformers. ICLR.", "https://arxiv.org/abs/2211.14730"),
    ("zeng","Zeng A, Chen M, Zhang L, Xu Q (2023) Are transformers effective for time series forecasting? Proc AAAI 37:11121–11128.", "https://doi.org/10.1609/aaai.v37i9.26317"),
    ("wang","Wang S et al (2024) TimeMixer: decomposable multiscale mixing for time series forecasting. ICLR.", "https://proceedings.iclr.cc/paper_files/paper/2024/file/a7ac8a21e5a27e7ab31a5f42a0117bdb-Paper-Conference.pdf"),
    ("monash","Godahewa R et al. Electricity Hourly Dataset version 3. Monash Time Series Forecasting Repository.", "https://doi.org/10.5281/zenodo.4656140"),
    ("glass","Mackey MC, Glass L (1977) Oscillation and chaos in physiological control systems. Science 197:287–289.", "https://doi.org/10.1126/science.267326"),
]

TITLE="Sensitivity of recurrent forecast comparisons to the inclusion of LSTM"

HEADER=r"""\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\usepackage{amsmath,amssymb,xcolor,booktabs,longtable,graphicx,xurl,fontspec}
\setmainfont{Times New Roman}
\hypersetup{hidelinks,pdfauthor={},pdfsubject={}}
\setlength{\tabcolsep}{4pt}
\begin{document}
"""


def figure(out,name,caption,label,width="0.98"):
    if not (out/name).exists():
        return ""
    return ("\\begin{figure}[htbp]\\centering\\includegraphics[width="+width+
            "\\linewidth]{"+name+"}\\caption{"+tx(caption)+"}\\label{"+label+"}\\end{figure}\n")


def bounded_table(caption, headers, rows, spec):
    return (r"\par\noindent\begin{minipage}{\linewidth}" + "\n"
            + table(caption, headers, rows, spec=spec) + r"\end{minipage}\par" + "\n")


def related(path):
    items=[line.strip("| ").split(" | ")
           for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("| ")][1:]
    subjects=("Pascanu et al.", "Aicher et al.", "Bengio et al.", "Lamb et al.", "Greff et al.",
              "Vlachas and Koumoutsakos", "Johnston et al.", "Schiller et al.", "Iacob and Dambre",
              "Gauthier et al.", "Shahi et al.", "Challu et al.", "Nie et al.", "Zeng et al.", "Wang et al.")
    assert len(items)==len(subjects)==15
    s=heading("Related work")
    for i,(paper,(citation,_,finding,gap),subject) in enumerate(zip(PAPERS,items,subjects)):
        assert citation.split()[0].rstrip(",")==subject.split()[0]==paper[1].split()[0]
        if i in (0,8,11):
            s+="\\subsection{"+{0:"Recurrent optimization and feedback",8:"Fixed reservoirs and explicit delays",11:"Direct multi-step forecasts"}[i]+"}\n"
        if paper[0] in {"greff", "nie", "wang"}:
            verb = "Found" if paper[0] == "greff" else "Reported"
            assert f". {verb} " in finding
            finding = finding.replace(f". {verb} ", f". {subject} {verb.lower()} ", 1)
        # Keep multiword model abbreviations as written and add the authors as the grammatical subject.
        s+=tx(subject+" "+finding[0].lower()+finding[1:])+r" \cite{"+paper[0]+"} "+text(gap)
    return s


def manuscript(e,out,literature):
    abstract=("Architectural comparisons of recurrent forecasters can depend on the quality of the training recipe assigned to each architecture. "
        "We ask how sensitive the estimated association between architecture and training feedback is to excluding the LSTM. "
        "A fixed factorial experiment compares a vanilla recurrent network, long short-term memory and gated recurrent units on simulated Mackey–Glass "
        "and on a single hourly electricity-load aggregate. Forecasts use a 100-observation context and 100-step lead range. "
        f"The factorial uses {e.nf} seeds per setting. Five-seed follow-ups compare the recurrent models with an echo state network (ESN) and two direct forecasters. "
        +e.anova_text()+" On Mackey–Glass the ESN has the lowest test NRMSE (0.019, followed by PatchTST at 0.124). "+e.electricity_daily()+" "
        "The test periods had already been examined, so the comparisons are descriptive and do not establish future-period generalization.")
    assert 150<=len(abstract.split())<=250
    s=HEADER+"\\title{"+tx(TITLE)+"}\n\\abstract{"+tx(abstract)+"}\n"
    s+=r"\keywords{Recurrent forecasting, Feedback policy, Error propagation, Sensitivity analysis, Electricity demand}"+"\n\\maketitle\n"
    s+=heading("Introduction")+text("Recurrent forecasts typically condition on observed inputs at the forecast origin and can then depend on their own previous predictions. "
      "An omnibus interaction can depend on the feedback response of any one of the included architectures. "
      "We ask whether the estimated architecture-by-feedback association is sensitive to omitting the LSTM and how practical reference forecasts affect its interpretation. "
      "The objective is a controlled case study in interpreting an interaction, with sensitivity to the set of recipes explicitly examined.")
    s+=related(literature)
    s+=heading("Methods")
    s+=text("The synthetic series uses the Mackey–Glass delay equation. The real series is the time-aligned sum of the client series in the hourly Monash archive. ").strip()+r" \cite{glass,monash}"+"\n\n"
    s+=text("Chronological blocks use 70%, 15%, 15% for training, validation and test. The training block supplies normalization statistics. "
        "Origins are evenly capped at 512 training and 48 evaluation windows, using strides 25 and 100. "
        "The evaluation uses no future truth as an input. We report pooled normalized root mean squared error "
        "and describe lead-specific errors and source-unit absolute and signed errors where prediction evidence is available. "
        "Persistence, the training mean and a post hoc daily seasonal naive provide deterministic references.")
    s+=text(e.method_text())+text(e.controls_text())
    s+=text("One training recipe per recurrent family and one reservoir size are selected using the original three-seed validation mean. "
       "The recurrent learning rates span 0.0001 to 0.01 with candidates 0.0001, 0.0003, 0.001, 0.003 and 0.01. "
       "The five ESN settings, tuned at size 200, are " + grid_text("ESN",FULL_CONFIG["ESN_CANDIDATES"]) + ". The size sweep uses 200, 500 and 1,000 units. "
       "The reservoir is 1% dense with input scale 0.5, 100-step washout and up to 6,000 readout states. "
       +("The archived ARPACK start was not fully controlled." if e.archived else "The ARPACK starting vector and fallback are seeded."))
    s+=block("N-HiTS grid",grid_text("N-HiTS",GRIDS["N-HiTS"])+".")
    s+=block("PatchTST grid",grid_text("PatchTST",GRIDS["PatchTST"])+". PatchTST uses context-only reversible normalization, two Transformer layers and four heads. "
             "The tuning fits use three epochs and only validation determines the settings.")
    s+=bounded_table("Hyperparameters selected on validation.",["Task","Model","Selection"],e.tuning_rows(),spec="lll")
    s+=text("The factorial test analysis is a seed-blocked ordinary least squares regression of log(1 + test NRMSE), "
        "crossing architecture, span, clipping and feedback. The ordinary Type II hypotheses are also tested with HC3 covariance. "
        "Benjamini–Hochberg adjustment covers the 16 terms per task. The post hoc LSTM sensitivity refit uses 15 non-seed terms per task. "
        "The follow-up uses five seeds and compares paired differences against the task's original validation reference. "
        "The intervals are unadjusted 95% paired t intervals and p values use within-task Holm adjustment. "
        "An interval covering zero leaves the direction unresolved. The two extra factorial seeds and added error diagnostics are post hoc.")
    s+=block("AI assistance",AI)
    s+=heading("Results")
    if e.nf==5:
        s+=block("Truncation",RQ1)+block("Clipping",RQ2)
    s+=block("Feedback",(FEEDBACK_PATTERNS+" " if e.nf==5 else "")+e.anova_text()+" "+FEEDBACK_INTERPRETATION)
    s+=text(e.weak_text())
    if e.nf==5:
        s+=text("The rule for including the two additional seeds was changed after the three-seed results had been reviewed and before any extension performance results were examined. The complete verified five-seed factorial is the primary analysis. The first three seeds still set the original validation choices. "
                +e.extension_text()+" The anonymous supplement provides the affected comparisons and original three-seed analysis.")
    s+=r"Figure~\ref{fig:feedback} shows the feedback-pattern means and between-seed standard deviations."+"\n"
    s+=figure(out,"feedback.png",f"Test NRMSE across observed, scheduled and self-fed feedback policies. Each seed equally averages span and clipping before aggregation. Whiskers show seed SD across {e.nf} seeds.","fig:feedback")
    s+=text("The seed intervals describe variation across fits. The independent uncertainty introduced by selecting a new period remains open.")
    s+=bounded_table("Follow-up test NRMSE by seed and validation mean.",
       ["Task","Architecture","Val. mean","42","123","2026","1701","3255"],
       [(TASKS[task],m,num(g.val_rmse_rollout_norm.mean(),4),*[num(g.loc[k].test_rmse_rollout_norm,4) for k in (42,123,2026,1701,3255)])
        for task in TASKS for m in MODELS[3:] for g in [e.values(e.follow,task,m).set_index("seed")]],spec="llrrrrrr")
    s+=text(e.pairs_text("mg")+" "+e.pairs_text("electricity"))
    s+=r"Figure~\ref{fig:pair} shows the paired differences, and Fig.~\ref{fig:esn} shows the size sweep."+"\n"
    s+=figure(out,"paired.png","Test NRMSE difference, method minus validation-selected reference. Positive values indicate a higher error than the reference. Points are five-seed means with unadjusted paired 95% t intervals.","fig:pair")
    s+=block("Reservoir accuracy and cost",RQ4 if e.nf==5 else e.esn_text())
    s+=figure(out,"esn.png",f"All reservoir sizes and {e.nf} factorial seeds on the reused test split. Colours denote seeds. Points are offset horizontally for legibility. Vertical axis is logarithmic.","fig:esn")
    s+=r"Figure~\ref{fig:leads} places the near-term and long lead errors on the same scale."+"\n"
    s+=figure(out,"lead_errors.png","Test NRMSE versus lead, averaged across five seeds for fitted methods. Deterministic baselines have no seed variation.","fig:leads")
    s+=block("Forecast horizon",HORIZON)
    s+=block("Failure analysis",e.failure_analysis())
    s+=heading("Discussion")
    s+=text("The full and restricted factorial fits answer different questions. Excluding LSTM removes the interactions particular to its recipe. "
       "A lower interaction statistic therefore indicates sensitivity to the included architectures. A non-significant restricted result does not demonstrate absence of a true interaction. "
       "Conversely, a remaining difference can be specific to this training budget and time period.")
    s+=text("A daily cycle offers a strong reference for aggregate load. A useful operational forecaster should improve on a seasonal reference in "
       "fresh periods and should be judged for errors during rising load or high-demand hours. Underforecasting and overforecasting can have different "
       "implications for reserves and procurement, and the symmetric error metrics do not model those differences. "
       "The synthetic benchmark shows how a fixed observation can vary in usefulness with the phase of the series.")
    s+=heading("Limitations and conclusion")
    s+=text("The final test periods had already been seen. The eligibility of any advance metric declaration beyond the original workflow is not established. "
       "Serial dependence means consecutive time points and forecast origins cannot be treated as independent draws. "
       "More seeds address instability to initialization and training order, but leave uncertainty across horizons, seasons and datasets. "
       "The learning-rate grid can constrain optimization and the electricity LSTM result is conditional on this recipe. "
       "A later time period and an expanded validation-only matched budget could change model ordering. The benchmark evidence does not establish the strongest "
       "published comparator for either exact task or a general mechanism for reservoir instabilities.")
    s+=block("Conclusion",CONCLUSION)
    s+=heading("Data availability")
    s+=text("The Monash archive is available from the data citation. The anonymous supplement includes preprocessing, the synthetic series, "
        "the frozen configuration and the available records used to regenerate the figures. Student identities and identifying repository links are omitted for peer review.")
    s+=r"\begin{thebibliography}{99}"+"\n"
    for key,citation,url in PAPERS:
        s+=r"\bibitem{"+key+"} "+tx(citation)+r" \url{"+url+"}\n"
    return s+r"\end{thebibliography}"+"\n\\end{document}\n"


def title_page(out,decl):
    header=r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\setlength{\parindent}{0pt}
\begin{document}
"""
    source=header+r"{\LARGE\bfseries "+tx(TITLE)+r"}\par\bigskip"+"\n"
    source+=text(AUTHOR_NAMES)+text("College of Engineering and Information Technology, Ajman University, Ajman, United Arab Emirates.")
    source+=text("Identifying title page. Keep this file separate from the reviewer materials.")
    source+=heading("Statements and declarations")+text(decl)+block("AI use",AI)+"\\end{document}\n"
    (out/"BONUS_Identifying_Title_Page.tex").write_text(source,encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("tables","output","template","literature"):
        p.add_argument(name,type=Path)
    p.add_argument("--verification",type=Path)
    p.add_argument("--archived",action="store_true")
    p.add_argument("--declarations",type=Path)
    args=p.parse_args()
    out=args.output
    review=out/"review"
    review.mkdir(parents=True,exist_ok=True)
    for name in ("sn-jnl.cls",):
        shutil.copy2(args.template/name,review/name)
    for name in ("feedback.png","esn.png","paired.png","lead_errors.png"):
        shutil.copy2(args.tables/name,review/name)
    e=Evidence(args.tables,args.verification,args.archived)
    (review/"BONUS_NCA_Anonymous.tex").write_text(manuscript(e,review,args.literature),encoding="utf-8")
    decl=(args.declarations.read_text(encoding="utf-8").strip() if args.declarations else
          CONTRIBUTIONS+"\n\nFunding: none. Competing interests: none.")
    title_page(out,decl)


if __name__=="__main__":
    main()
