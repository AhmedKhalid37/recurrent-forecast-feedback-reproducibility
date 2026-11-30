# OpenAI Codex: editable LaTeX generated from the measured BAI301 evidence tables.
import argparse
import ast
from functools import partial
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd

from .engine import FULL_CONFIG, GRIDS
from .course_references import REFERENCES

TASKS={"mg":"Mackey–Glass","electricity":"Electricity"}
MODELS=("Persistence","Daily seasonal naive","Training mean","RNN","LSTM","GRU","ESN","N-HiTS","PatchTST")
TASK_MODEL_KEYS=("dataset","architecture")
AI=("OpenAI ChatGPT/Codex assisted with code drafting and editing, manuscript organization, figure-generation scripts, archive checks, analysis and LaTeX preparation. Codex searched for research papers, read and summarized source texts, and revised the bonus manuscript’s related work. "
    "Anthropic Claude assisted with draft reviews, verification, the Type II HC3 implementation, revision instructions, drafting some related-work wording, suggested results and discussion wording, and an independent check of the leave-one-architecture-out analysis. "
    "The authors are responsible for the claims, results and presentation. The illustrations and plots are derived from study code and data. No generative-AI imagery is included.")
AUTHOR_NAMES="Muhammed Nehan Poovan Kulathil and Ahmed Nagi"
CONTRIBUTIONS=("Muhammed Nehan Poovan Kulathil led the study design, model setup and initial draft. "
               "Ahmed Nagi led the GPU experiments, results analysis and final manuscript and figure revisions.")
MISSING="—"
RQ1 = ("We find no clear accuracy effect. All 12 paired 95% intervals for span 20 or 50 minus full include zero. "
       "The span main effect is not significant (HC3 q = 0.813 on Mackey–Glass and 0.078 on electricity). Five seeds and wide intervals do not establish equivalence. "
       "Span 20 lowers mean peak allocation from 95–100 MiB to 80–86 MiB.")
RQ2 = ("The clipping main effect is not significant in either task (HC3 q = 0.303 and 0.819). Only the Mackey–Glass GRU interval excludes zero "
       "(−0.050 [−0.091, −0.010]). It is one of six unadjusted intervals, so we treat it as suggestive. Among clip-on fits, the mean share of updates clipped was "
       "30–45% on Mackey–Glass, and 54%, 36% and 0.1% for the electricity RNN, GRU and LSTM, respectively. The same threshold intervened differently across models.")
FEEDBACK_PATTERNS = ("On electricity, mean GRU test error rises from 0.375 with observed feedback to 0.570 with scheduled and 0.697 with self-fed training. "
    "The RNN is worst when self-fed (0.737, against 0.643 observed and 0.633 scheduled), and the LSTM stays near 1.05. "
    "On Mackey–Glass the direction reverses for RNN and GRU. Self-fed is best (0.649, 0.589) and observed is worst (0.823, 0.761).")
FEEDBACK_INTERPRETATION = ("Without the LSTM we detect no Mackey–Glass difference in how RNN and GRU respond to feedback, whereas on electricity their responses still differ. "
    "The detected Mackey–Glass interaction therefore depends on including the LSTM, which responds differently: its mean test error is lowest with scheduled feedback (0.649) and highest with self-fed training (0.758), whereas self-fed training is best on average for the RNN and GRU. On this task the LSTM is not a weak learner by validation error: its mean validation NRMSE across 90 factorial fits (0.734) is close to those of the GRU (0.740) and RNN (0.742). Excluding a family also changes the set of conditions compared.")
RQ4 = ("On Mackey–Glass the ESN is more accurate than the gated models (five-seed NRMSE 0.019, against 0.458 for GRU and 0.612 for LSTM) and faster to fit "
    "(about 7 s against 26–29 s over the three timed seeds). On electricity it also fits faster (about 4 s against 28–29 s) but is unreliable. "
    "Five-seed error is 0.574 ± 0.405 against 0.337 ± 0.049 for the GRU. The paired difference, 0.238 [−0.250, 0.725], is inconclusive. In the size sweep, "
    "7 of 15 electricity fits exceed the post hoc NRMSE threshold of 5 (maximum 1.03e+17), while 0 of 15 Mackey–Glass fits do (maximum 0.069). "
    "All 15 electricity sweep fits have an absolute direct-input readout coefficient above 1, including those below the threshold, so that coefficient alone does not explain the failures. "
    "Fit times vary widely across seeds, and the methods use different objectives and data exposure, so the timings are indicative.")
HORIZON = ("On Mackey–Glass the three best methods at lead 1 (ESN, PatchTST, N-HiTS) remain the best three at leads 20, 50 and 100. The GRU, nearly tied "
    "with N-HiTS at lead 1 (0.078 against 0.077), is far behind by lead 20 (0.328 against 0.103). On electricity the one-step ranking does not persist. "
    "ESN and GRU lead at step 1 (0.080, 0.081). PatchTST is lowest at leads 20 and 100 (0.177, 0.278), the daily seasonal naive is lowest at lead 50 (0.190), "
    "and the ESN error rises to 0.607, 0.393 and 0.718 at leads 20, 50 and 100.")
CONCLUSION = ("The preferred method depends on the series. The ESN has the lowest error on the synthetic series and is unreliable on load. Only the two direct "
    "forecasters beat a daily repeat on test, and no learned follow-up model does on validation. These results do not justify replacing the daily seasonal naive forecast "
    "without testing on a new load period. On Mackey–Glass, the architecture-by-feedback interaction is no longer detected once the LSTM is excluded, so we do not read it as a general difference among all three architectures.")


def tx(value):
    special={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","$":r"\$","#":r"\#",
             "_":r"\_","{":r"\{","}":r"\}","~":r"\textasciitilde{}","^":r"\textasciicircum{}"}
    return "".join(special.get(c,c) for c in str(value))


def num(value, digits=3, compact=False):
    if value is None or pd.isna(value):
        return MISSING
    return f"{value:.{digits}g}" if compact or abs(value)>=1e4 else f"{value:.{digits}f}"


def avg(values,digits=3):
    return f"{num(values.mean(),digits)} ± {num(values.std(),digits)}"


def heading(s, numbered=True):
    command = r"\section{" if numbered else r"\section*{"
    return command + tx(s) + "}\n"


def text(s):
    return tx(s)+"\n\n"


def block(label, s):
    terminal="" if label.endswith((".", "?", "!")) else "."
    return "\\noindent\\textbf{"+tx(label)+terminal+"} "+text(s)


def table(caption, headers, rows, long=False, spec=None, ieee=False):
    spec=spec or "l"+"r"*(len(headers)-1)
    body=r"\toprule"+"\n"+" & ".join(map(tx,headers))+r" \\"+"\n"+r"\midrule"+"\n"
    body+="".join(" & ".join(map(tx,row))+r" \\"+"\n" for row in rows)
    if ieee:
        match=re.fullmatch(r"Table (\d+)\. (.*)",caption)
        number,legend=match.groups()
        env="table*" if len(headers)>=6 else "table"
        return (f"\\begin{{{env}}}[!t]\n\\caption{{{tx(legend)}}}\\label{{tab:{number}}}\n"
                f"\\centering\\small\n\\begin{{tabular}}{{{spec}}}\n"
                +body+f"\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n")
    if long:
        head,entries=body.split(r"\midrule"+"\n",1)
        return ("\\begin{center}\\small\\textbf{"+tx(caption)+"}\\end{center}\n"
                "\\begingroup\\footnotesize\n\\begin{longtable}{"+spec+"}\n"+head
                +r"\midrule\endfirsthead"+"\n"+head+r"\midrule\endhead"+"\n"+entries
                +"\\bottomrule\n\\end{longtable}\\endgroup\n")
    return ("\\begin{center}\\small\\textbf{"+tx(caption)+"}\\par\\vspace{2pt}\n\\begin{tabular}{"+spec
            +"}\n"+body+"\\bottomrule\n\\end{tabular}\\end{center}\n")


def img(out, name, caption, height="2.4in"):
    if not (out/name).exists():
        return ""
    return ("\\begin{center}\\includegraphics[width=\\linewidth,height="+height
            +",keepaspectratio]{"+name+"}\\par\\small "+tx(caption)+"\\end{center}\n")


def named_settings(model, settings):
    if model in ("RNN", "LSTM", "GRU"):
        return f"learning rate {settings:g}"
    if model == "ESN":
        return f"radius {settings['rho']:g}, leak {settings['leak']:g}, ridge {settings['ridge']:g}"
    if model == "N-HiTS":
        return (f"width {settings['width']}, dropout {settings['dropout']:g}, "
                f"learning rate {settings['lr']:g}")
    return f"patch length {settings['patch']}, width {settings['width']}, learning rate {settings['lr']:g}"


def grid_text(model, candidates):
    return " / ".join(named_settings(model, candidate) for candidate in candidates)


class Evidence:
    def __init__(self, tables, audit=None, archived=False):
        self.dir=Path(tables)
        self.archived=archived
        self.main=self.csv("factorial")
        self.follow=self.csv("followup")
        self.selected=self.csv("selected")
        self.baseline=self.csv("baseline")
        self.anova=self.csv("anova").set_index(["dataset","term"])
        self.without=self.csv("anova_without_lstm").set_index(["dataset","term"])
        self.contrasts=self.csv("contrasts")
        self.timing=self.csv("posthoc_training_timing",optional=True)
        self.paired=self.csv("paired")
        self.phases=self.csv("mg_validation_phase")
        self.leads=self.csv("leads")
        self.residuals=self.csv("residuals")
        self.diag=self.csv("electricity_lstm_validation",optional=True)
        self.directions=self.csv("electricity_diagnostics",optional=True)
        self.lag=self.csv("gru_lag",optional=True)
        self.extension=self.csv("extension_sensitivity",optional=True)
        self.gradients=self.csv("posthoc_gradient_norms",optional=True)
        gradient_audit=self.dir/"posthoc_gradient_audit.json"
        self.gradient_audit=json.loads(gradient_audit.read_text(encoding="utf-8")) if gradient_audit.is_file() else None
        hardware=self.dir/"hardware_verification.json"
        self.hardware=json.loads(hardware.read_text(encoding="utf-8")) if hardware.is_file() else None
        self.nf=self.main.seed.nunique()
        self.audit=json.loads(Path(audit).read_text(encoding="utf-8")) if audit else {}
        self.closure="exp_8e87a7043b67bc85 (archived RTX run)" if archived else self.audit["run_id"]
        self.commit="" if archived else self.audit["run_code_commit"][:12]
        self.data=json.loads((self.dir/"data_audit.json").read_text(encoding="utf-8"))
        self.tuning=json.loads((self.dir/"tuning_choices.json").read_text(encoding="utf-8")) if (self.dir/"tuning_choices.json").exists() else {}

    def csv(self,name,optional=False):
        p=self.dir/(name+".csv")
        if optional and (not p.exists() or p.stat().st_size<2):
            return pd.DataFrame()
        return pd.read_csv(p)

    def values(self,data,task,model):
        return data[(data.dataset==task)&(data.architecture==model)]

    def base(self,task,model,split):
        return self.values(self.baseline,task,model).query("split == @split").iloc[0]

    def mean(self,task,model,split,data=None):
        return self.values(self.follow if data is None else data,task,model)[split+"_rmse_rollout_norm"].mean()

    def electricity_daily(self):
        task = "electricity"
        val = self.base(task,"Daily seasonal naive","val").rmse_rollout_norm
        test = self.base(task,"Daily seasonal naive","test").rmse_rollout_norm
        patch = self.mean(task,"PatchTST","test")
        nhits = self.mean(task,"N-HiTS","test")
        return (f"On electricity only PatchTST ({num(patch)}) and N-HiTS ({num(nhits)}) beat the daily seasonal naive forecast "
                f"({num(test)}) on test, and no learned follow-up model beats it on validation ({num(val)}).")

    def testing_rows(self, data, models, selected=False):
        for task in TASKS:
            for m in models:
                g=self.values(data,task,m)
                if g.empty:
                    continue
                raw_factor=1e3 if task=="electricity" else 1
                row=[TASKS[task],m]
                if selected:
                    recipe=f"{int(g.esn_size.iloc[0])} units" if m=="ESN" else f"{g.tbptt.iloc[0]} / {g.forcing.iloc[0]} / {('on' if g['clip'].iloc[0] else 'off')}"
                    row.append(recipe)
                for split in ("val","test"):
                    row.append(avg(g[split+"_rmse_rollout_norm"]))
                    for metric in ("mae","signed_error"):
                        col=f"{split}_{metric}"
                        row.append(num(g[col].mean()/raw_factor) if col in g else MISSING)
                yield row

    def average_leads(self,task,split):
        use=self.leads[(self.leads.dataset==task)&(self.leads.split==split)&self.leads.lead.isin((1,20,50,100))]
        return use.groupby(["architecture","lead"]).nrmse.mean().unstack()

    def pairs_text(self,task):
        g=self.paired[self.paired.dataset==task]
        incon=g[(g.t_low<=0)&(g.t_high>=0)].architecture.tolist()
        holm=g[g.p_holm<.05].architecture.tolist()
        ref=g.reference.iloc[0]
        return (f"{TASKS[task]}, reference {ref}: intervals included zero for {', '.join(incon) if incon else 'none'}. "
                f"Holm-adjusted p below 0.05 for {', '.join(holm) if holm else 'none'}. "
                "Intervals containing zero leave the direction inconclusive.")

    def anova_text(self):
        term="C(architecture):C(forcing)"
        parts=[]
        for task in TASKS:
            a=self.anova.loc[(task,term)]
            b=self.without.loc[(task,term)]
            parts.append(f"{TASKS[task]} had ordinary F {num(a.F,2)} and HC3 q {num(a.BH_q_HC3,3,True)}. "
                         f"Without LSTM, ordinary F was {num(b.F,2)} and ordinary q was {num(b.BH_q,3,True)}")
        return ". ".join(parts)+"."

    def extension_text(self):
        if self.nf!=5:
            return ""
        changed=self.extension[self.extension.changed]
        ordinary=changed[changed.measure.eq("BH_q")]
        robust=changed[changed.measure.eq("BH_q_HC3")]
        contrasts=changed[changed.category.eq("matched contrasts")]
        key=self.extension[(self.extension.category=="all recurrent") &
                           (self.extension.measure=="BH_q_HC3") &
                           (self.extension.estimand=="C(architecture):C(forcing)")]
        assert len(key)==2
        p=" ".join(f"{TASKS[r.dataset]} interaction HC3 q moved from {num(float(r.three),3,True)} to {num(float(r.five),3,True)}."
                   for r in key.itertuples())
        mg_arch=robust[(robust.dataset=="mg")&(robust.estimand=="C(architecture)")&(robust.category=="all recurrent")]
        if not mg_arch.empty:
            a=mg_arch.iloc[0]
            p+=f" The Mackey–Glass architecture main effect crossed the HC3 threshold, from q {num(float(a.three),3,True)} to {num(float(a.five),3,True)}."
        assert len(contrasts)==1 and not changed.category.eq("feedback rankings").any()
        return (f"Moving from three to five factorial seeds changed the q = 0.05 decision for {len(ordinary)} ordinary and {len(robust)} HC3 tests "
                "across the full and LSTM-exclusion models. One paired contrast changed direction classification "
                f"(Mackey–Glass GRU clipping, from inconclusive to lower error with clipping). Feedback-policy rankings did not change. {p}")

    def weak_text(self):
        w=self.values(self.main,"electricity","LSTM")
        ref=self.base("electricity","Training mean","val").rmse_rollout_norm
        better=int((w.val_rmse_rollout_norm<ref).sum())
        return (f"Electricity LSTM test NRMSE ranged from {num(w.test_rmse_rollout_norm.min(),4)} to "
                f"{num(w.test_rmse_rollout_norm.max(),4)} across {len(w)} factorial fits. "
                f"Validation NRMSE ranged from {num(w.val_rmse_rollout_norm.min(),4)} to {num(w.val_rmse_rollout_norm.max(),4)}. "
                f"Of the {len(w)} electricity LSTM fits, {int((w.best_epoch==1).sum())} selected the epoch-1 checkpoint, "
                f"and {better} had validation NRMSE below that of the training-mean forecast ({num(ref,4)}). "
                "This comparison characterizes the recipe and data.")

    def architecture_span(self):
        term="C(architecture):C(tbptt)"
        mg,load=(self.anova.loc[task,term] for task in ("mg","electricity"))
        return ("We find no clear evidence that the effect of span differs by architecture. "
                f"The architecture-by-span HC3 q is {mg.BH_q_HC3:.3f} on Mackey–Glass and {load.BH_q_HC3:.3f} on electricity "
                f"(ordinary q {mg.BH_q:.3f} and {load.BH_q:.3f}). "
                "No span below 20 was tested, so these results do not identify a minimum safe length.")

    def architecture_clipping(self):
        term="C(architecture):C(clip)"
        mg,load=(self.anova.loc[task,term] for task in ("mg","electricity"))
        clips=self.contrasts[(self.contrasts.dataset=="mg") & self.contrasts.contrast.eq("clipping on minus off")].set_index("architecture")["mean"]
        return ("We find no evidence that clipping matters more for the vanilla RNN than for the gated models. "
                f"The architecture-by-clipping HC3 q is {mg.BH_q_HC3:.3f} on Mackey–Glass and {load.BH_q_HC3:.3f} on electricity. "
                f"On Mackey–Glass the largest mean error reduction with clipping was for the GRU ({clips['GRU']:.3f}, "
                f"against {clips['RNN']:.3f} for the RNN and {clips['LSTM']:.3f} for the LSTM).")

    def timing_text(self):
        epoch=self.timing.mean_epoch_seconds_excluding_first
        target=self.timing.mean_seconds_to_train_mse_le_0_1
        attained=self.timing.set_index(["dataset","architecture"]).fits_reaching_train_mse_le_0_1
        count=attained.loc["electricity","GRU"]
        assert attained.loc["mg"].eq(count).all() and attained.loc["electricity",["RNN","LSTM"]].eq(0).all()
        assert self.timing.fits.eq(90).all()
        return (f"Mean training time per epoch, excluding epoch 1, was {epoch.min():.2f}–{epoch.max():.2f} s across the six task-architecture groups. "
                f"A training MSE of 0.1 was reached by {count} of 90 fits for every architecture on Mackey–Glass and for the GRU on electricity, "
                f"and by no electricity RNN or LSTM fit. Among fits that reached it, mean cumulative training time was {target.min():.2f}–{target.max():.2f} s. "
                "Training loss depends on the feedback policy and timings vary, so these figures are descriptive. Appendix H gives the full results.")

    def timing_appendix(self):
        rows=[(TASKS[r.dataset],r.architecture,r.fits,f"{r.mean_epoch_seconds_excluding_first:.2f} ± {r.sd_epoch_seconds_excluding_first:.2f}",
               r.fits_reaching_train_mse_le_0_1,
               (f"{r.mean_seconds_to_train_mse_le_0_1:.2f} ± {r.sd_seconds_to_train_mse_le_0_1:.2f}" if r.fits_reaching_train_mse_le_0_1 else MISSING))
              for r in self.timing.itertuples()]
        return (heading("Appendix H. Post hoc training timing",numbered=False)
                +table("Table H1. Per-fit training time by task and recurrent architecture (mean ± sample SD).",
                       ["Task","Model","Fits","Seconds/epoch (2–30)","Reached MSE ≤ 0.1","Seconds to target"],rows,spec="llrrrr")
                +text("The first timing column averages each fit's mean training time over epochs 2–30. Time to target is cumulative training time, "
                      "including epoch 1, through the first epoch with mean training MSE at or below 0.1. Both measures exclude validation and testing. "
                      "The rightmost column summarizes only fits that reached the threshold. An empty group is shown with a dash. All figures are descriptive and post hoc."))

    def gradient_text(self):
        audit=self.gradient_audit
        counts=self.gradients[self.gradients.clipping.eq("1.0")].set_index(["dataset","architecture"])
        ernn=counts.loc[("electricity","RNN")]
        elstm=counts.loc[("electricity","LSTM")]
        mrnn=counts.loc[("mg","RNN")]
        return (f"Appendix G pools {audit['recurrent_updates']:,} pre-clip norms ({ernn.updates:,} updates per group) from "
                f"{audit['recurrent_fits']} recurrent factorial fits, including {audit['recurrent_diverged']} flagged as diverged. "
                f"With clipping enabled, {ernn.updates_norm_gt_1:,} electricity RNN and {elstm.updates_norm_gt_1:,} electricity LSTM updates exceeded norm 1, "
                f"and {mrnn.updates_norm_gt_10:,} Mackey–Glass RNN updates exceeded norm 10. "
                "For RQ2, the post hoc thresholds show how unevenly the optimizer encountered large gradients, and the paired test contrasts provide the evidence on accuracy.")

    def gradient_appendix(self):
        rows=[(TASKS[r.dataset],r.architecture,r.clipping,f"{r.fits:,}",f"{r.updates:,}",
               num(r.median_preclip_norm),num(r.p95_preclip_norm),f"{r.updates_norm_gt_1:,}",f"{r.updates_norm_gt_10:,}")
              for r in self.gradients.itertuples()]
        audit=self.gradient_audit
        return (heading("Appendix G. Post hoc gradient norms and stability",numbered=False)
                +table("Table G1. Pre-clip gradient norm by task, architecture and clipping setting. Threshold columns count updates.",
                       ["Task","Model","Clip","Fits","Updates","Median","95th pct.","Norm > 1","Norm > 10"],rows,spec="lllrrrrrr")
                +text("Each denominator pools all 240 updates from 45 recurrent fits, spanning five seeds, three truncation settings and three feedback policies. "
                      "Norms are recorded before any gradient clipping. Both strict thresholds were chosen after the run as descriptive thresholds. "
                      "For clipping-off fits they indicate how often the norm crossed each threshold. The total number of updates is the denominator for both counts. "
                      "Pooled updates are repeated observations within fits, so these counts are descriptive.")
                +text(f"The recurrent factorial recorded {audit['recurrent_diverged']} diverged fits out of {audit['recurrent_fits']}, with every run marked successful. "
                      f"The {audit['reservoir_fits']} ESN sweep fits have no backpropagation gradient. The extreme finite electricity ESN forecasts are reported in RQ4 and Figure B2."))

    def esn_text(self):
        lines=[]
        for t in TASKS:
            g=self.values(self.follow,t,"ESN").test_rmse_rollout_norm
            z=self.values(self.main,t,"ESN").test_rmse_rollout_norm
            lines.append(f"{TASKS[t]} follow-up ESN test NRMSE mean ± SD {avg(g)}, median {num(g.median())}, "
                         f"range {num(g.min())} to {num(g.max())}. In the size sweep, {int((z>5).sum())}/{len(z)} "
                         f"test outcomes exceeded the post hoc NRMSE threshold of 5, with a maximum of {num(z.max())}.")
        return " ".join(lines)

    def reservoir_diagnostic(self):
        r=self.values(self.main,"electricity","ESN")
        if "esn_input_readout" not in r:
            return ""
        unstable=r.test_rmse_rollout_norm>5
        large=r.esn_input_readout.abs()>1
        return (f"Among electricity sweep fits, {int((large&unstable).sum())} of {int(unstable.sum())} above the test threshold "
                f"and {int((large&~unstable).sum())} of {int((~unstable).sum())} below or at it had an absolute direct-input "
                "readout coefficient above 1. The reservoir state also contributes to the readout. "
                "An association alone cannot identify the source of closed-loop instability.")

    def feedback_order(self):
        n=self.main[self.main.architecture.isin(("RNN","LSTM","GRU"))]
        result=[]
        for task in TASKS:
            a=n[n.dataset==task].groupby(["forcing","architecture"]).test_rmse_rollout_norm.mean()
            parts=[]
            for forcing in ("always","never"):
                ranks=a.loc[forcing].sort_values()
                parts.append(f"{forcing}: "+", ".join(f"{m} {num(x)}" for m,x in ranks.items()))
            result.append(f"{TASKS[task]} test means ({' / '.join(parts)})")
        return ". ".join(result)+"."

    def daily_intervals(self):
        daily=self.base("electricity","Daily seasonal naive","val").rmse_rollout_norm
        g=self.csv("followup_summary")
        out=[]
        for model in ("PatchTST","N-HiTS"):
            r=g[(g.dataset=="electricity")&(g.architecture==model)&(g.split=="val")&
                (g.metric=="rmse_rollout_norm")].iloc[0]
            verdict="includes" if r.t_low<=daily<=r.t_high else "excludes"
            out.append(f"{model}'s interval [{num(r.t_low,4)}, {num(r.t_high,4)}] {verdict} the daily value")
        return ". ".join(out)+"."

    def failure_analysis(self):
        phases = self.phases.nrmse
        phase_text = (f"On Mackey–Glass, persistence error varies strongly across validation windows (per-window NRMSE {num(phases.min())} to "
                      f"{num(phases.max())}) because a repeated last value depends on where the forecast starts in the oscillation.")
        if self.directions.empty or self.diag.empty:
            return phase_text
        high=self.directions[(self.directions.split=="test")&(self.directions.group=="load")&
                             (self.directions.level=="high")].groupby("architecture").signed_error.mean()/1000
        lag=self.lag[self.lag.split=="test"].groupby("forecast_delay").mse.mean()
        target = self.diag.validation_target_sd.median()
        prediction = self.diag.validation_prediction_sd.median()
        lstm = self.mean("electricity", "LSTM", "test")
        baseline = self.base("electricity", "Training mean", "test").rmse_rollout_norm
        max_other = high.drop(["LSTM", "RNN"]).abs().max()
        assert lag.idxmin() == 0
        return ("The electricity LSTM produces nearly flat forecasts. Across validation windows, the median standard deviation of its predictions "
                f"is {num(prediction)} in scaled units, against {num(target)} for the targets. This is consistent with its test error ({num(lstm)}) "
                f"being close to that of the training mean ({num(baseline)}). At high load its mean signed error is {num(high['LSTM'],1)} thousand source units, "
                f"against {num(high['RNN'],1)} for the RNN and at most {num(max_other,1)} in magnitude for the GRU, N-HiTS, PatchTST and ESN. "
                "Underforecasting high load risks too little reserve. In the lag scan, the GRU's lowest error is at zero shift, which gives no sign of a constant timing delay. "
                "These diagnostics do not establish why the LSTM failed. " + phase_text)

    def method_text(self):
        return ("For each origin the tensors are B × 100 × 1 for observations and targets. The three one-layer recurrent models use widths "
                "64, 31 and 36, giving 4,353, 4,248 and 4,249 trainable parameters. Hidden and cell states start at zero for each origin. "
                "For each model the scalar readout forecasts the next step. Every full batch produces one Adam update (batch 64, "
                "default β coefficients and ε, no weight decay), using normalized squared error across all 100 targets. "
                "The recurrent cells use PyTorch's default uniform initialization and the readout uses its default fan-in initialization. "
                "Every condition has 30 epochs and up to 240 optimizer updates. The minimum free-running validation error over epochs "
                "1, 10, 20 and 30 selects the checkpoint. Early stopping does not change the budget.")

    def controls_text(self):
        return ("TBPTT cuts gradient paths at 20 or 50 steps by detaching all recurrent state and the generated feedback value, "
                "or retains all 199 steps. Observed feedback supplies the immediately previous target during training; self-fed training uses "
                "the prediction instead. Scheduled feedback samples a mask per example/step with the observation probability dropping "
                "linearly from 1 to 0. Evaluation never consumes future targets. Norm clipping at 1 limits large updates, while shorter "
                "gradient paths reduce memory with potential bias. Checkpoint selection controls late degradation. The ESN uses ridge "
                "to stabilize its fitted readout, including the intercept and scalar direct-input coefficient. Batch size, training length "
                "and clipping threshold had no independent tuning. Dropout and weight decay were held absent from the recurrent models to "
                "keep the factorial comparison fixed. One direct-model grid includes dropout.")

    def tuning_rows(self):
        if not self.tuning:
            for task in TASKS:
                for m in MODELS[3:]:
                    src=self.selected if m in ("RNN","LSTM","GRU","ESN") else self.follow
                    g=self.values(src,task,m).iloc[0]
                    if m in ("RNN","LSTM","GRU"):
                        settings=float(g.learning_rate)
                    elif m=="ESN":
                        settings=dict(rho=g.esn_spectral_radius_target, leak=g.esn_leak, ridge=g.esn_ridge)
                    else:
                        settings=ast.literal_eval(g["params"])
                    yield TASKS[task],m,named_settings(m,settings)
        else:
            for task in TASKS:
                for m in MODELS[3:]:
                    yield TASKS[task],m,named_settings(m,self.tuning[task][m])


COURSE_HEADER=r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=0.73in]{geometry}
\usepackage{fontspec,booktabs,longtable,graphicx,amsmath,xurl,hyperref}
\setmainfont{Times New Roman}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\tabcolsep}{4pt}
\hypersetup{hidelinks}
\raggedbottom
\begin{document}
"""

IEEE_HEADER=r"""\documentclass[conference,a4paper]{IEEEtran}
\usepackage{fontspec,booktabs,longtable,graphicx,amsmath,xurl,hyperref}
\setmainfont{Times New Roman}
\setlength{\tabcolsep}{4pt}
\hypersetup{hidelinks}
\begin{document}
"""


def course(e,out,contributions,ieee=False):
    intro="Archived RTX evidence and a new analysis of those records." if e.archived else f"RTX rerun {e.closure}, training source {e.commit}."
    abstract=("We compare 100-step forecasts on an hourly electricity-load aggregate and a synthetic Mackey–Glass series. "
              + f"A {('five' if e.nf==5 else 'three')}-seed factorial varies gradient span, clipping and training feedback for RNN, LSTM and GRU. "
              "Five-seed follow-ups add an echo state network (ESN), N-HiTS and PatchTST. On Mackey–Glass the ESN has the lowest test NRMSE (0.019, "
              "against 0.124 for the next best, PatchTST). " + e.electricity_daily() + " Training feedback matters in both tasks, with different best policies. "
              + ("After excluding the LSTM, the Mackey–Glass architecture-by-feedback interaction is no longer detected (F = 0.04, q = 0.963), while the electricity "
                 "interaction remains (F = 23.71, q = 6.8e-09). " if e.nf==5 else e.anova_text()+" ")
              + "The comparison measures accuracy alongside timing and peak allocation under a matched recurrent budget. "
                "The results can inform which training settings deserve further validation on a fresh period. Both test periods had been inspected before this revision, so the results are descriptive.")
    title="Recurrent training protocols for Mackey--Glass and electricity forecasting"
    authors="BAI301 · Deep and Reinforcement Learning · Ajman University"
    if ieee:
        front=(IEEE_HEADER+f"\\title{{{title}}}\n"
               f"\\author{{\\IEEEauthorblockN{{{AUTHOR_NAMES}}}\\IEEEauthorblockA{{{tx(authors)}}}}}\n"
               "\\maketitle\n\\begin{abstract}\n"+text(abstract)+"\\end{abstract}\n"
               "\\begin{IEEEkeywords}Time-series forecasting, recurrent networks, gradient clipping, Mackey--Glass\\end{IEEEkeywords}\n")
    else:
        front=(COURSE_HEADER+r"{\LARGE\bfseries "+title+r"}\par"+"\n"
               +r"\vspace{5pt}{\large "+AUTHOR_NAMES+r"}\par"+"\n"+text(authors)+block("Abstract",abstract))
    body_table=partial(table,ieee=ieee)
    pages=[front+heading("Introduction")
           +block("Problem","Forecast the next 100 values from the last 100. Load predictions can inform procurement and reserve planning. "
                "An underestimate can leave insufficient supply or reserve. An overestimate can lead to unnecessary reserve or procurement. "
                "Their relative costs depend on operating conditions and were not measured. Mackey–Glass is a synthetic delayed dynamical benchmark [1].")
           +block("Research questions","RQ1. How does gradient truncation span affect 100-step error across the recurrent architectures? "
                "RQ2. How does gradient clipping affect it? RQ3. How does training feedback affect it, and does the effect differ by architecture? "
                "RQ4. Can an echo state network match gated models at lower fitting cost? RQ5. Do one-step rankings persist at leads 20, 50 and 100?")
           +r"\noindent\textbf{Study contributions.}\begin{itemize}"+"\n"
           +r"\item Compare RNN [11], LSTM [12] and GRU [13] in a five-seed factorial on two series."+"\n"
           +r"\item Measure fit cost and compare forecasts with an ESN [14] sweep, two direct models and deterministic baselines."+"\n"
           +r"\item Report lead-specific errors and test how the feedback interaction changes when the LSTM, whose electricity recipe learned weakly, is excluded."+"\n"
           +r"\end{itemize}"+"\n"
           +heading("Related Work")
           +block("Architecture comparisons","Chung et al. [8] compared tanh, GRU and LSTM units on music and speech sequences and found an advantage for the gated units. "
                "Greff et al. [9] tuned eight LSTM variants by random search across three sequence tasks and found no significant improvement over standard LSTM. "
                "Those comparisons leave open how rankings change across training protocols on the same forecasting series.")
           +block("Training techniques","Pascanu et al. [3] analysed exploding gradients and tested norm clipping. Aicher et al. [4] evaluated adaptive truncation on synthetic and language data. "
                "Bengio et al. [5] gradually substituted generated tokens during training and reported gains in several sequence tasks. Their experiments motivate these factors. "
                "The joint accuracy and resource costs under a shared 100-step forecast protocol remain an empirical question.")
           +block("Reservoir computing","Iacob and Dambre [10] varied distance-dependent reservoir delays and showed that delay tuning concentrates memory around relevant lags. "
                "Their experiments used a different reservoir design and evaluation protocol. Here we compare a standard ESN with gated models on the same two series, alongside a crossed design for the gradient-trained models. "
                "Among the studies reviewed here, we found none that crosses these three training settings across these architectures while reporting error and resource measures on these two series.")]
    pages.append(heading("Methods")
        +block("Data","The real series sums the included client series in the Monash Electricity Hourly archive [2]. "
                f"The processed aggregate starts at {e.data['electricity']['start_timestamp']} and uses {e.data['electricity']['n_clients']} streams. "
                f"There were {e.data['electricity']['explicit_zeros']:,} explicit zero client observations and {e.data['electricity']['missing']} missing markers, so forward filling changed no entries. "
                "We report source units for the aggregate. Train, validation and test are strictly chronological, 70/15/15. "
                "Scaling uses the training mean and population standard deviation. Both context and targets stay inside their named split.")
           +block("Metrics","Primary normalized root mean squared error (NRMSE) pools squared residuals over complete windows and leads before taking the root "
                "and dividing by training standard deviation. Mean absolute error (MAE) and mean signed error (forecast minus actual) "
                "are post hoc. NRMSE and MAE penalize direction symmetrically. Signed error shows systematic direction but can cancel. "
                "The surviving records do not establish an advance declaration for the added metrics.")
        +block("Software","PyTorch [20] runs the neural models. NumPy [21] handles arrays and SciPy [22] provides sparse linear algebra and statistical functions. "
               "Tables use pandas [24], inference uses statsmodels [23] and plots use Matplotlib [25].")
        +text(e.method_text().replace("Adam update","Adam [16] update",1))
        +text(e.controls_text().replace("TBPTT cuts","Truncated BPTT [15] cuts",1))
        +block("Design rationale","The factorial crosses gradient spans of 20, 50 and the full sequence, clipping off or at norm 1.0, and observed, scheduled or self-fed training feedback. "
            "Adam, batch size 64 and 30 epochs were held fixed across the recurrent conditions to keep them from becoming additional varied factors. "
            "They were not independently tuned. The results therefore apply to this training setup.")
        +block("Tuning","Each recurrent architecture has the same ordered learning-rate grid 0.0001, 0.0003, 0.001, 0.003, 0.01. "
            "This gives the architectures an equal learning-rate tuning budget. "
            "At seed 42 we use three epochs, at most 128 training windows and 12 validation windows, span 50, clipping and observed feedback. "
            "The five ESN triples are tuned by validation on size 200. After tuning, the full recurrent grid and ESN size sweep repeat over fixed seeds. "
            "One setting per architecture is selected by the original three seeds' mean validation NRMSE. Neither additional seeds nor test scores select recipes.")
        +block("Reservoir","A sparse tanh reservoir is fixed after seeded initialization. Density is 0.01, input weights are uniform within ±0.5 and "
            "bias within ±0.1. The fit washes out 100 observations, uses at most 6,000 evenly sampled training states and estimates a one-step ridge readout. "
            "Evaluation resets state for each origin and uses the observed context before autoregressive rollout. "
            +("The archived reservoir spectral initialization was not fully seeded." if e.archived else "Spectral scaling used a seeded starting vector for the sparse eigenvalue solver and a recorded fallback."))
        +block("Direct forecasters","N-HiTS [6] pools the context at several resolutions, predicts residual components and interpolates them. PatchTST [7] patches the context, "
            "applies a two-layer Transformer encoder and restores scale using only context statistics. Both are compact univariate adaptations trained "
            "without pretrained weights. Each has an independent five-candidate tuning grid. Appendix A lists the settings.")
        +block("Budgets and cost","Recurrent and direct fits use matched epoch and window limits. The ESN uses a different one-step objective and more sequential "
            "training exposure, and its ridge computation is double precision. Epoch timing excludes validation, testing, I/O and epoch 1 for the steady-state estimate. "
            "ESN fit timing includes state collection and readout solve but excludes reservoir construction and evaluation. Peak PyTorch allocation excludes "
            "other applications and does not measure energy.")
        +block("Statistics","Type II tests analyze log(1 + test NRMSE) for architecture × span × clipping × feedback with a seed block. Fixed-hypothesis HC3 [19] changes "
            "the covariance used in the Wald test. The hypotheses are held fixed and ordinary F values are checked. Benjamini–Hochberg [17] controls the 16 terms per task. "
            "The post hoc LSTM exclusion repeats the fit with 15 non-seed terms. Contrasts are paired by seed and follow-up p-values use Holm adjustment [18] within task. "
            "The two additional factorial seeds, lead diagnostics and directional error checks are post hoc.")
        +(block("Analysis change","The rule for including the two additional seeds was changed after the three-seed results had been reviewed and before any extension performance results were examined. The complete verified five-seed factorial is the primary analysis. "
              "Original validation selections and all follow-up fits were retained. Appendix F gives the extension sensitivity analysis.") if e.nf==5 else ""))
    pages.append(heading("Results")+r"\subsection{Validation-selected models and resource cost}"+"\n"
        +body_table("Table 1. Deterministic baselines. Pooled NRMSE by split.",["Task","Forecast","Validation","Test"],
                 [(TASKS[t],m,num(e.base(t,m,"val").rmse_rollout_norm,4),num(e.base(t,m,"test").rmse_rollout_norm,4))
                  for t in TASKS for m in MODELS[:3] if not (t=="mg" and m=="Daily seasonal naive")],spec="llrr")
        +text("Persistence repeats the last observation. The post hoc daily forecast repeats the last 24 observed hours for all horizons. "
              "The training mean supplies a fixed diagnostic. None uses future observations.")
        +body_table("Table 2. Originally selected methods. Three seeds. Validation and test model means.",["Task","Model","Span / feedback / clip","Val NRMSE","Val MAE","Val bias","Test NRMSE","Test MAE","Test bias"],
               e.testing_rows(e.selected,MODELS[3:7],True),spec="lllrrrrrr")
        +text("NRMSE entries are seed mean ± SD. MAE and bias are seed means, in thousands of electricity source units or raw Mackey–Glass units.")
        +body_table("Table 3. Fit cost and memory for the Table 2 selections.",["Task","Model","Fit seconds","Peak MiB"],
               [(TASKS[t],m,avg(g.training_seconds if m=="ESN" else 29*g.mean_epoch_seconds_excluding_first,2),avg(g.peak_gpu_memory_mb,1))
                for t in TASKS for m in MODELS[3:7] for g in [e.values(e.selected,t,m)]],spec="llrr")
        +text("Mean ± SD over the same three seeds. Recurrent time is epochs 2–30. ESN time covers the ridge fit and state collection.")
        +(block("Training time",e.timing_text()) if not e.timing.empty else "")
        +block("RQ4 (cost)",RQ4 if e.nf==5 else e.esn_text()+" "+e.reservoir_diagnostic())
        +block("Practical baseline","The recurrent and reservoir comparison answers a training question. Models intended for operational hourly load should "
             "also outperform a daily seasonal baseline across more than one evaluation period and should be checked for directional bias at peaks.")
    )
    neural=e.main[e.main.architecture.isin(MODELS[3:6])]
    q_rows=[]
    for t in TASKS:
        for term,desc in [("C(architecture)","Architecture"),("C(tbptt)","Span"),("C(clip)","Clipping"),
                          ("C(forcing)","Feedback"),("C(architecture):C(forcing)","Architecture × feedback")]:
            r=e.anova.loc[t,term]
            q_rows.append((TASKS[t],desc,num(r.F,2),num(r.BH_q,3,True),num(r.F_HC3,2),num(r.BH_q_HC3,3,True)))
    shrinks=[]
    for t in TASKS:
        for m in MODELS[3:6]:
            g=e.values(neural,t,m)
            c=e.values(e.contrasts,t,m)
            tr=c[c.contrast.eq("20 minus full")].iloc[0]
            clip=c[c.contrast.eq("clipping on minus off")].iloc[0]
            ci=lambda v:f"{num(v['mean'])} [{num(v.t_low)}, {num(v.t_high)}]"
            shrinks.append((TASKS[t],m,f"{g[g.tbptt.eq('20')].peak_gpu_memory_mb.mean():.1f} / {g[g.tbptt.eq('full')].peak_gpu_memory_mb.mean():.1f}",
                            ci(tr),ci(clip),f"{100*g[g['clip']].clipping_fraction.mean():.1f}%"))
    pages.append(r"\subsection{Factorial effects}"+"\n"
        +body_table(f"Table 4. Type II ANOVA on reused test NRMSE. {e.nf} seeds per cell. BH q values within task.",
              ["Task","Term","OLS F","BH q","HC3 F","BH q (HC3)"],q_rows,spec="llrrrr")
        +body_table("Table 5. Matched test NRMSE contrasts and mean peak allocated memory.",
              ["Task","Model","20 / full MiB","20 − full [95% CI]","On − off [95% CI]","Updates clipped"],shrinks,spec="llrrrr")
        +(block("RQ1 (truncation)",RQ1+" Table 5 shows the 20-minus-full intervals and peak allocations. "+e.architecture_span())
          +block("RQ2 (clipping)",RQ2+" "+e.architecture_clipping()) if e.nf==5 else
          block("RQ1 and RQ2","Table 5 gives the matched test contrasts and allocation for the shorter gradient paths and clipping."))
        +(block("Gradient behaviour",e.gradient_text()) if e.gradient_audit else "")
        +block("RQ3 (feedback)",(FEEDBACK_PATTERNS+" " if e.nf==5 else "")+e.anova_text()+" "+FEEDBACK_INTERPRETATION)
        +text(e.weak_text()))
    follow_rows=list(e.testing_rows(e.follow,MODELS[3:]))
    perlead=[]
    for task in TASKS:
        matrix=e.average_leads(task,"test")
        for m in MODELS:
            if m in matrix.index and m!="Training mean":
                perlead.append((TASKS[task],m,*[num(matrix.loc[m,lead]) for lead in (1,20,50,100)]))
    pages.append(r"\subsection{Five-seed comparisons and lead-specific errors}"+"\n"
        +body_table("Table 6. Follow-up. Means over five seeds and NRMSE seed SD.",["Task","Model","Val NRMSE","Val MAE","Val bias","Test NRMSE","Test MAE","Test bias"],
               follow_rows,spec="llrrrrrr")
        +text("Table 6 uses the same MAE and bias units as Table 2. For validation NRMSE, "+e.daily_intervals()+
              " These seed intervals do not measure uncertainty across time periods.")
        +body_table("Table 7. Follow-up test NRMSE by forecast lead. Model means over five seeds.",["Task","Method","Lead 1","Lead 20","Lead 50","Lead 100"],perlead,spec="llrrrr")
        +text("Table 7 shows where lead rankings change. Appendix C gives paired test differences. "+e.pairs_text("mg")+" "+e.pairs_text("electricity")))
    lead_figure=(r"\begin{figure*}[!t]\centering\includegraphics[width=.81\textwidth]{lead_errors.png}"+"\n"
                 r"\caption{Reused test split. Seed-mean NRMSE by lead. Deterministic baselines have no seed interval.}\label{fig:leads}\end{figure*}"+"\n"
                 if ieee else img(out,"lead_errors.png","Figure 1. Reused test split. Seed-mean NRMSE by lead. Deterministic baselines have no seed interval.",height="2.05in"))
    pages.append(heading("Discussion")
        +block("RQ5 (horizon)",HORIZON)
        +lead_figure
        +block("Failure analysis",e.failure_analysis())
        +block("Interpretation","Bengio et al. [5] used generated inputs to narrow the training-to-rollout mismatch. That mechanism might help explain the self-fed Mackey–Glass RNN and GRU results. "
               "The electricity GRU performed best with observed feedback and the study did not isolate the mechanism. Pascanu et al. [3] motivate clipping as a safeguard against large gradients. "
               "In this study the pre-clip counts show where the safeguard acted, and the paired test results show limited accuracy evidence. "
               "With limited GPU memory, span 20 is worth checking on validation. Keep a daily repeat in comparisons on new load periods.")
        +block("Limitations","This revision followed prior inspection of the test periods. There is no unseen holdout. A later unseen time block or prospective "
             "load evaluation could change model or baseline rankings. Seed intervals measure training-seed variation. Serial dependence and time-span uncertainty remain. "
             "Wider validation-only learning-rate and budget checks could change the electricity LSTM comparison. A matched reservoir stability study and "
             "controlled interventions on the readout or radius would be needed to support a mechanism for extreme rollouts. "
             "Any claims of improvement over a seasonally aware system need repeated comparison on fresh load periods.")
        +heading("Conclusion")+text(CONCLUSION)
        +block("Contributions",contributions)+block("AI disclosure",AI))
    references=heading("References",numbered=False)+"\n\n".join(f"[{number}] {entry}" for number,(entry,_) in REFERENCES.items())+"\n"
    appendix=heading("Appendix A. Data and implementation details",numbered=False)+block("Evidence",intro)
    appendix+=table("Table A1. Split sizes and source-unit distribution.",["Task","Split","Start","End excl.","N","Mean","SD","Min","Max","Used / eligible"],
        [(TASKS[t],p,d["a"],d["b"],d["n"],num(d["mean"],4,True),num(d["sd"],4,True),num(d["minimum"],4,True),num(d["maximum"],4,True),
          f"{d['origins']} / {d['eligible_origins']}") for t,b in e.data["splits"].items() for p,d in b.items()],spec="llrrrrrrrr")
    appendix+=text("Training origin stride is 25 and evaluation origin stride is 100. If eligible origins exceed the caps, linspace integer indices cover the span "
        "including the first and last eligible origins. Mackey–Glass uses forward Euler with step 0.1, delay 17, coefficients 0.2 and 0.1, exponent 10, initial history 1.2, "
        "a 2,000-unit transient, and then samples once per simulated unit. The full archived series and each regenerated value agreed on this Windows machine.")
    appendix+=text("Windows 11, Python 3.12.10, RTX 5070 Ti, PyTorch 2.9.1 with CUDA 12.8, SciPy 1.18.1. Seeds 42, 123, 2026, 1701 and 3255. "
        "PyTorch CPU/CUDA, Python and NumPy seeds are set for each fit. Minibatch order uses seed plus epoch. The revised runner enforces deterministic routines "
        "except for N-HiTS CUDA interpolation backward and explicitly seeds the ARPACK starting vector.")
    if e.hardware:
        hw=e.hardware
        appendix+=block("Hardware verification",f"The run capture and a current query agree on the {hw['gpu']} and NVIDIA driver {hw['driver']}. "
                        f"The current run host reports an {hw['cpu']} and {hw['ram_gib']} GiB installed RAM. The run-time logs did not record the CPU and RAM separately.")
    appendix+=table("Table A2. Selected validation-tuned hyperparameters.",["Task","Model","Selection"],e.tuning_rows(),spec="lll")
    appendix+=block("ESN grid at 200 units",grid_text("ESN",FULL_CONFIG["ESN_CANDIDATES"])+". The size sweep uses 200, 500 and 1,000 units.")
    appendix+=block("N-HiTS grid",grid_text("N-HiTS",GRIDS["N-HiTS"])+". Its three stacks use pooling kernels 8/4/1 and downsample factors 24/5/1.")
    appendix+=block("PatchTST grid",grid_text("PatchTST",GRIDS["PatchTST"])+". Four attention heads, patch stride half the patch length and dropout 0.1. "
                   "The direct tuning uses the same reduced origin budgets and last checkpoint at three epochs.")
    regression=e.csv("archived_regression",optional=True)
    if not regression.empty:
        nr=regression[regression.architecture.ne("ESN")].groupby("split").within_tolerance.sum()
        esn=regression[regression.architecture.eq("ESN")].groupby("split").within_tolerance.sum()
        appendix+=text(f"The regression audit used relative tolerance 0.00001 and absolute tolerance 0.000001. "
            f"Of 324 recurrent records, {int(nr['val'])} validation and {int(nr['test'])} test NRMSE scores matched the archival precision check. "
            f"Of 18 reservoir records, {int(esn['val'])} validation and {int(esn['test'])} test scores matched. All estimates above use the verified rerun.")
    appendix2=heading("Appendix B. Inference and supplementary figures",numbered=False)
    appendix2+=text(e.feedback_order())
    appendix2+=img(out,"feedback.png",f"Figure B1. Reused test NRMSE by feedback. Span and clipping averaged within seed. Points show {e.nf}-seed means, whiskers SD.")
    appendix2+=img(out,"esn.png","Figure B2. Reused test NRMSE by reservoir size. Colours denote seeds. Points are offset horizontally for legibility. Log scale.")
    appendix2+=img(out,"paired.png","Figure B3. Reused test NRMSE difference, method minus validation-selected reference. Points show five-seed mean and unadjusted 95% paired t intervals.")
    inference=heading("Appendix C. Per-seed results and paired inference",numbered=False)
    inference+=table("Table C1. Paired follow-up differences in test NRMSE, method minus validation reference.",["Task","Method","Ref.","Mean","95% CI","p","Holm p"],
        [(TASKS[r.dataset],r.architecture,r.reference,num(r["mean"]),f"[{num(r.t_low)}, {num(r.t_high)}]",num(r.p,3,True),num(r.p_holm,3,True))
         for _,r in e.paired.iterrows()],spec="lllrrrr")
    inference+=table("Table C2. Residual diagnostics on log(1 + test NRMSE).",["Task","Specification","Shapiro p","Breusch–Pagan p"],
        [(TASKS[r.dataset],r.specification,num(r.shapiro_p,3,True),num(r.breusch_pagan_p,3,True)) for _,r in e.residuals.iterrows()],spec="llrr")
    inference+=text("The tests do not account for serial dependence of validation or test windows. HC3 addresses heteroscedasticity within the model's working covariance assumptions.")
    inference+=img(out,"example.png","Figure C1. First retained test window at seed 42. Illustrative traces can vary from the pooled rankings.",height="3.15in")
    if (out/"training.png").exists():
        inference+="\n\\clearpage\n"+heading("Appendix C continued. Training curves and load error diagnostics",numbered=False)
        inference+=img(out,"training.png","Figure C2. Seed 42 validation-selected recurrent recipes. Train loss at each epoch and free-running validation at candidate checkpoints.",height="3.1in")
    leads_appendix=heading("Appendix D. Validation and test performance by lead",numbered=False)
    for task in TASKS:
        for split in ("val","test"):
            matrix=e.average_leads(task,split)
            leads_appendix+=table(f"{TASKS[task]} {split} NRMSE at the stated lead. Five fitted seeds.",
                ["Forecast","Lead 1","Lead 20","Lead 50","Lead 100"],
                [(model,*[num(matrix.reindex(columns=(1,20,50,100)).loc[model,lead],4) for lead in (1,20,50,100)])
                 for model in MODELS if model in matrix.index],spec="lrrrr")
    leads_appendix+=text("In each block a lead pools squared residuals across the eligible origins at that lead and divides the square root by training SD. "
                         "Fitted rows average those per-seed results. The source-unit tables are in the results folder.")
    if not e.directions.empty:
        ramps=e.directions[(e.directions.group=="direction")&(e.directions.split=="test")]
        ramps=ramps.groupby(["architecture","level"])[["nrmse","signed_error"]].mean()
        inference+=table("Table C3. Electricity test. Error by realized direction, averaged over five seeds.",
            ["Method","Rise NRMSE","Fall NRMSE","Rise bias","Fall bias"],
            [(model, num(ramps.loc[(model,"rising"),"nrmse"]),num(ramps.loc[(model,"falling"),"nrmse"]),
              num(ramps.loc[(model,"rising"),"signed_error"]/1000),num(ramps.loc[(model,"falling"),"signed_error"]/1000))
             for model in MODELS[3:]],spec="lrrrr")
        inference+=text("Signed error is in thousands of electricity source units. Direction uses the realized step-to-step change. High load means at or above "
            "the training 90th percentile. Hour-of-day cells use the source clock. The lag check subtracts each window's mean separately from forecast and observed values "
            "and compares normalized squared errors over overlap for integer shifts from −12 to 12. These are descriptive reused-test checks.")
    if not e.diag.empty:
        inference+=text(f"Across the electricity LSTM fits, the median L2 displacement from initialization to the selected checkpoint was "
                        f"{num(e.diag.parameter_displacement_l2.median())}.")
    perseed=[]
    for _,r in e.follow.sort_values(["dataset","architecture","seed"]).iterrows():
        factor=1e3 if r.dataset=="electricity" else 1
        vals=[]
        for p in ("val_","test_"):
            vals += [num(r[p+"rmse_rollout_norm"],4),num(r.get(p+"mae",np.nan)/factor),num(r.get(p+"signed_error",np.nan)/factor)]
        perseed.append((TASKS[r.dataset],r.architecture,int(r.seed),*vals))
    seeds=heading("Appendix E. Individual follow-up fits",numbered=False)+table("Table E1. Both splits for every follow-up fit. Units as in Table 2.",
        ["Task","Model","Seed","Val NRMSE","Val MAE","Val bias","Test NRMSE","Test MAE","Test bias"],perseed,long=True,spec="llrrrrrrr")
    appendices=[appendix,appendix2,inference,leads_appendix,seeds]
    if e.nf==5:
        appendices+=extension_appendix(e)
    if e.gradient_audit:
        appendices.append(e.gradient_appendix())
    if not e.timing.empty:
        appendices.append(e.timing_appendix())
    page_break="\n\\clearpage\n"
    if ieee:
        main,refs=ieee_references("\n".join(pages),references)
        document=main+"\n"+refs+"\n\\onecolumn\n"+page_break.join(appendices)
        document=re.sub(r"\bTable ([1-7])\b",lambda m:"Table "+("I","II","III","IV","V","VI","VII")[int(m[1])-1],document)
    else:
        document=page_break.join(pages+[references]+appendices)
    return document+"\n\\end{document}\n"


def ieee_references(main,references):
    entries=dict(re.findall(r"^\[(\d+)\] (.+)$",references,re.MULTILINE))
    pattern=re.compile(r"\[(\d+)\]")
    order=list(dict.fromkeys(pattern.findall(main)))
    assert set(entries)==set(order)
    main=pattern.sub(lambda m:r"\cite{ref"+m[1]+"}",main)
    bibliography="\n".join(r"\bibitem{ref"+number+"} "+entries[number] for number in order)
    return main,"\\begin{thebibliography}{00}\n"+bibliography+"\n\\end{thebibliography}\n"


def extension_appendix(e):
    folder=e.dir/"three_seed_reference"
    a=pd.read_csv(folder/"anova.csv")
    b=pd.read_csv(folder/"anova_without_lstm.csv")
    def short(term):
        for old,new in {"C(architecture)":"Arch","C(tbptt)":"Span","C(clip)":"Clip",
                        "C(forcing)":"Feedback","C(seed)":"Seed"}.items():
            term=term.replace(old,new)
        return term.replace(":"," × ")
    grouped=[]
    for task in TASKS:
        s=heading("Appendix F. Original three-seed factorial" if task=="mg" else "Appendix F continued. Original electricity factorial",numbered=False)
        if task=="mg":
            s+=text("This appendix uses the original three seeds from the same final RTX run. It is a sensitivity comparison with the complete five-seed primary analysis. "
                    "The factorial tests use the reused test split. The original validation-selected recipes and five-seed follow-up stay fixed.")
        for name,frame in (("All recurrent models",a),("Without LSTM",b)):
            rows=frame[frame.dataset==task]
            s+=table(f"{TASKS[task]}. {name}. Type II tests of log(1 + test NRMSE).",["Term","Res. df","OLS F","BH q","HC3 F","BH q (HC3)"],
               [(short(r.term),int(r.residual_df),num(r.F,2),num(r.BH_q,3,True),num(r.F_HC3,2),num(r.BH_q_HC3,3,True))
                for r in rows.itertuples()],spec="lrrrrr")
        grouped.append(s)
    changes=e.extension[e.extension.changed]
    s=heading("Appendix F continued. Interpretation across seed counts",numbered=False)
    s+=text(e.extension_text()+" A threshold crossing or rank change is descriptive and does not establish stability across time periods.")
    def mark(r,which):
        v=getattr(r,which)
        if r.measure in ("BH_q","BH_q_HC3"):
            return num(float(v),3,True)
        return v
    if len(changes):
        s+=table("Changed results between the original three seeds and the full five.",["Task","Scope","Term or comparison","Measure","Three","Five"],
               [(TASKS[r.dataset],r.category,short(r.estimand),
                {"BH_q":"BH q","BH_q_HC3":"BH q (HC3)","95% interval direction":"95% CI direction"}.get(r.measure,r.measure),
                mark(r,"three"),mark(r,"five")) for r in changes.itertuples()],long=True,
               spec="p{.70in}p{.90in}p{1.54in}p{1.00in}p{.84in}p{.84in}")
    reservoirs=e.extension[e.extension.category.eq("reservoir")]
    s+=table("Finite reservoir test failures above post hoc threshold 5.",["Task","Three seeds","Five seeds"],
            [(TASKS[r.dataset],r.three,r.five) for r in reservoirs.itertuples()],spec="llr")
    s+=text("The results folder contains the original per-fit table, three-seed matched contrasts and three-seed residual diagnostics.")
    grouped.append(s)
    return grouped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--verification",type=Path)
    p.add_argument("--archived",action="store_true")
    p.add_argument("--ieee",action="store_true")
    p.add_argument("--contributions",type=Path)
    args=p.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    for path in args.tables.glob("*.png"):
        shutil.copy2(path,out/path.name)
    ev=Evidence(args.tables,args.verification,args.archived)
    contributions=args.contributions.read_text(encoding="utf-8").strip() if args.contributions else CONTRIBUTIONS
    (out/"BAI301_Final_Paper.tex").write_text(course(ev,out,contributions,args.ieee),encoding="utf-8")


if __name__=="__main__":
    main()
