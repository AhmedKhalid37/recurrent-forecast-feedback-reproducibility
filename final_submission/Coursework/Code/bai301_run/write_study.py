# OpenAI Codex: study sheet and presentation data from the same results as the papers.
import argparse
import json
from pathlib import Path

from .write_report import AI, COURSE_HEADER, Evidence, FEEDBACK_INTERPRETATION, MODELS, TASKS, block, heading, num, text


def study(e):
    intro = COURSE_HEADER+r"{\LARGE\bfseries BAI301 study sheet}\par"+"\n"
    a=heading("What we did")
    a+=block("Forecasting task","Take 100 observed points and forecast the next 100. The electricity data are hourly customer load summed into one series. "
        "Mackey–Glass is a synthetic delay equation with a known generator. We use an earlier block for training, the next for selecting settings and a later block for evaluation.")
    a+=block("What we held fixed","Across RNN, LSTM and GRU, we matched the parameter counts and training budget. Then we varied gradient span, clipping and feedback in a factorial. "
        "The reservoir fits a ridge readout on fixed recurrent states. The two direct models output all forecast steps at once.")
    a+=block("How to read the metrics","NRMSE roots the pooled average squared error and divides by the variability in training. "
        "MAE is the average absolute miss in data units. Positive signed error indicates overprediction. Signed error can be small if large positive and negative errors cancel.")
    a+=block("Baselines",e.electricity_daily()+" A simple daily cycle is a strong reference for load. "
        "Persistence uses only the last reading, so it can be reasonable just after the origin and poor when the level changes.")
    a+=block("What can you say about LSTM?",e.weak_text()+" A wider validation-only learning-rate grid or matched longer budget could change the outcome.")
    a+=block("What can you say about ESN?",e.esn_text()+" A finite forecast can be practically unusable. "
        "Ridge fit time and peak GPU allocation measure different aspects of cost. A low time or a short successful segment should never stand in for error over all windows.")
    b=heading("Likely questions")
    b+=block("Why does HC3 change the results?","Ordinary Type II tests specify which linear combinations of coefficients to test. "
        "The earlier library call also used the robust covariance to build the hypothesis, which changed the question. "
        "The corrected analysis constructs the contrast using the design and uses HC3 only to estimate its uncertainty. We check that swapping ordinary covariance back in recovers the ordinary F.")
    b+=block("What happens when you leave out LSTM?",e.anova_text()+" "+FEEDBACK_INTERPRETATION+" The restricted result cannot prove that the remaining models have no interaction.")
    b+=block("Why is the test split still a reused holdout?","It is later in time, and its targets were excluded from fitting. The earlier results were already visible when the revision was designed. "
        "A rerun of the same windows cannot provide new information about future periods. The added metrics were chosen post hoc.")
    b+=block("What does a confidence interval describe?",e.pairs_text("mg")+" "+e.pairs_text("electricity")+" A confidence interval treating seeds as replicates cannot tell us the variation across seasons or datasets.")
    b+=block("What would be the strongest follow-up?","Freeze the metric and matched tuning plan first. Evaluate on a fresh time period and retain a 24-hour seasonal reference. "
        "For a reservoir, change one suspected stability mechanism at a time and collect full forecast traces. For the electricity LSTM, improve validation learning before comparing again.")
    b+=block("12-minute presentation","Muhammed can cover the task, baselines and design. Ahmed can cover evidence, uncertainty and limitations. "
        "Allow about 2 minutes for context, 1 for baselines, 3 for method, 5 for results and 1 for limitations. Both authors should be ready to explain every section.")
    b+=block("AI assistance",AI)
    return intro+a+"\\clearpage\n"+b+"\\end{document}\n"


def slides(e):
    def row(title,body,source=None,fig=None,bullets=False):
        return dict(title=title,body=body,source=source,figure=fig,bullets=bullets)
    f_mg=e.without.loc[("mg","C(architecture):C(forcing)")]
    f_load=e.without.loc[("electricity","C(architecture):C(forcing)")]
    daily_val=num(e.base("electricity","Daily seasonal naive","val").rmse_rollout_norm)
    daily_test=num(e.base("electricity","Daily seasonal naive","test").rmse_rollout_norm)
    return [
        row("Recurrent forecasting over 100 steps",["Muhammed Nehan Poovan Kulathil  ·  Ahmed Nagi","BAI301 · Ajman University"]),
        row("Forecasting task and cost of errors",["Forecast the next 100 values from the last 100.","Hourly aggregate electricity load and simulated Mackey–Glass.","Underforecasting can leave too little reserve. Overforecasting can commit unnecessary capacity.","Primary metric: pooled normalized root mean squared error."],"Monash Electricity Hourly v3, DOI 10.5281/zenodo.4656140. Mackey and Glass, DOI 10.1126/science.267326."),
        row("Persistence and daily seasonality",[
            "Persistence repeats the latest observation.",
            "Daily seasonal naive repeats the last 24 hours of load.",
            f"Daily-repeat NRMSE is {daily_val} on validation and {daily_test} on test."],
            "Deterministic baselines, baseline.csv.",bullets=True),
        row("Controlled factorial and separate reservoir sweep",[
            f"{e.nf} seeds per factorial configuration. Chronological train, validation and test blocks.",
            "Match recurrent parameter counts and 30-epoch training budgets.",
            "Cross gradient span (20 / 50 / full), clipping (off / 1) and training feedback (observed / scheduled / self-fed).",
            "Freeze settings by validation. The ESN instead fits a ridge readout."],"RUN_PROTOCOL.md and validation_choices.json."),
        row("Feedback matters; the Mackey–Glass interaction depends on the LSTM",[
            "Self-fed training is best for the Mackey–Glass RNN and GRU. Observed feedback is best for the electricity GRU.",
            f"After excluding LSTM, Mackey–Glass F = {num(f_mg.F,2)}, q = {num(f_mg.BH_q,3,True)}. Electricity F = {num(f_load.F,2)}, q = {num(f_load.BH_q,2,True)}.",
            "The electricity LSTM struggled under this recipe."],"Test NRMSE. Feedback shown as seed means and SD. anova.csv and anova_without_lstm.csv.","feedback.png"),
        row("Reservoir reliability and fit cost",[
            f"Electricity reservoir runs above test NRMSE 5: {int((e.values(e.main,'electricity','ESN').test_rmse_rollout_norm>5).sum())}/{len(e.values(e.main,'electricity','ESN'))}.",
            "A low training time can coexist with poor autonomous forecasts.",
            "The ridge and gradient fits use different objectives and data exposure."],"Test sweep, factorial.csv. Size offsets separate markers for different seeds.","esn.png"),
        row("Forecast error by lead",[
            "Check the next step and the full 100-step rollout.",
            "ESN, PatchTST and N-HiTS lead at all four reported Mackey–Glass steps.",
            "On electricity, the lowest-error method changes with the lead."],"Test NRMSE by lead. leads.csv. Naive methods are deterministic.","lead_errors.png"),
        row("Results and conclusion",[
            f"Mackey–Glass test NRMSE is {num(e.mean('mg','ESN','test'))} for ESN and {num(e.mean('mg','PatchTST','test'))} for runner-up PatchTST.",
            f"Electricity test NRMSE is {num(e.mean('electricity','PatchTST','test'))} for PatchTST and {num(e.mean('electricity','N-HiTS','test'))} for N-HiTS, below the daily repeat at {daily_test}.",
            f"The daily repeat has the lowest electricity validation NRMSE ({daily_val}).",
            "The test periods had been seen. Use a fresh load period before replacing the daily repeat."],
            "Five-seed follow-up means and deterministic baselines, followup_summary.csv and baseline.csv.",bullets=True),
        row("Uncertainty and limits",[
            "Settings use validation. The reported test periods had already been inspected.",
            "Seed intervals describe fit variation. A fresh time period is needed to assess generalization.",
            "HC3 changes the covariance while holding the Type II hypotheses fixed.",
            "AI use: OpenAI ChatGPT/Codex and Anthropic Claude. Full disclosure in the report."],"anova.csv, paired.csv and BAI301 course report.")
    ]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--verification",type=Path)
    p.add_argument("--archived",action="store_true")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    ev=Evidence(args.tables,args.verification,args.archived)
    (args.output/"BAI301_Study_Sheet.tex").write_text(study(ev),encoding="utf-8")
    (args.output/"presentation_data.json").write_text(json.dumps(slides(ev),ensure_ascii=False,indent=2),encoding="utf-8")
