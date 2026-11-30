"""Post hoc architecture-exclusion analysis of saved five-seed factorial scores.

The fixed Type II/HC3 routine is reused from the study analysis. Anthropic
Claude assisted with that implementation and independently checked this refit.
OpenAI Codex adapted the code to apply the same exclusions and diagnostics to
each architecture. No forecast models are trained here.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests

def type_two(data, excluded=None):
    dataset = data.copy()
    if excluded:
        dataset = dataset[dataset.architecture != excluded].copy()
    dataset["y"] = np.log1p(dataset.test_rmse_rollout_norm)
    formula = "y ~ C(seed) + C(architecture, Sum)*C(tbptt, Sum)*C(clip, Sum)*C(forcing, Sum)"
    fit = smf.ols(formula, data=dataset).fit()
    ordinary = anova_lm(fit, typ=2).drop("Residual")
    spec = getattr(fit.model.data,"design_info",None) or fit.model.data.model_spec
    x = fit.model.exog
    bread = np.linalg.pinv(x.T @ x)
    v_hc3 = np.asarray(fit.get_robustcov_results(cov_type="HC3").cov_params())
    v_ols = np.asarray(fit.cov_params())
    identity = np.eye(x.shape[1])
    terms = [term for term in spec.term_names if term != "Intercept"]
    records = []
    for term in terms:
        if excluded and term=="C(seed)":
            continue
        factors = set(term.split(":"))
        l1 = identity[spec.term_name_slices[term]]
        higher = [t for t in terms if factors < set(t.split(":"))]
        r = l1
        if higher:
            l2 = np.vstack([identity[spec.term_name_slices[t]] for t in higher])
            both = np.vstack((l1,l2))
            _,_,vt = np.linalg.svd(l2 @ bread @ both.T)
            r = vt[len(l2):] @ both
        b = r @ np.asarray(fit.params)
        ordinary_check = b @ np.linalg.solve(r @ v_ols @ r.T,b) / len(r)
        np.testing.assert_allclose(ordinary.loc[term,"F"],ordinary_check,rtol=1e-5,atol=1e-9)
        robust = b @ np.linalg.solve(r @ v_hc3 @ r.T,b) / len(r)
        records.append(dict(term=term.replace(", Sum",""),numerator_df=len(r),residual_df=int(fit.df_resid),
                            F=float(ordinary_check),p=float(ordinary.loc[term,"PR(>F)"]),
                            F_HC3=float(robust),p_HC3=float(stats.f.sf(robust,len(r),fit.df_resid))))
    out = pd.DataFrame(records)
    assert len(out)==(15 if excluded else 16)
    assert fit.df_resid == (140 if excluded else 212)
    out["BH_q"] = multipletests(out.p,method="fdr_bh")[1]
    out["BH_q_HC3"] = multipletests(out.p_HC3,method="fdr_bh")[1]
    resid = fit.resid
    diagnostic = dict(shapiro_p=float(stats.shapiro(resid).pvalue),
                      breusch_pagan_p=float(het_breuschpagan(resid,x)[1]),
                      resid_abs_max=float(np.max(np.abs(resid))))
    return out, diagnostic, fit

ARCHITECTURES = ("RNN", "LSTM", "GRU")
TERM = "C(architecture):C(forcing)"
TASK_NAMES = {"mg": "Mackey–Glass", "electricity": "Electricity"}


def write_diagnostics(refits, output):
    for task, fits in refits.items():
        fig, axes = plt.subplots(2, len(fits), figsize=(12, 5), layout="constrained")
        fig.suptitle(TASK_NAMES[task])
        for position, (excluded, fit) in enumerate(fits):
            upper, lower = axes[:, position]
            title = f"Without {excluded}" if excluded else "All architectures"
            (theoretical, ordered), (slope, intercept, _) = stats.probplot(fit.resid)
            upper.scatter(theoretical, ordered, s=5, alpha=.65)
            upper.plot(theoretical, intercept + slope * theoretical, color="#b3432e")
            upper.set(title=title, xlabel="Normal quantile", ylabel="Residual")
            lower.scatter(fit.fittedvalues, fit.resid, s=5, alpha=.65)
            lower.axhline(0, color="#b3432e", lw=.8)
            lower.set(xlabel="Fitted log error", ylabel="Residual")
        fig.savefig(output / f"residuals_{task}.png", dpi=180)
        plt.close(fig)


def run(source, output, plots=True):
    columns = ["dataset", "architecture", "seed", "tbptt", "clip", "forcing",
               "test_rmse_rollout_norm"]
    data = pd.read_csv(source, usecols=columns)
    data = data[data.architecture.isin(ARCHITECTURES)]
    output.mkdir(parents=True, exist_ok=True)
    tests, diagnostics, residuals, refits = [], [], [], {}
    for task, group in data.groupby("dataset", sort=False):
        assert set(group.seed) == {42, 123, 2026, 1701, 3255}
        cells = group.groupby(["architecture", "seed", "tbptt", "clip", "forcing"]).size()
        assert len(cells) == 270 and cells.eq(1).all()
        assert np.isfinite(group.test_rmse_rollout_norm).all()
        refits[task] = []
        for excluded in (None, *ARCHITECTURES):
            test, diagnostic, fit = type_two(group, excluded=excluded)
            name = excluded or "none"
            test.insert(0, "excluded", name)
            test.insert(0, "dataset", task)
            tests.append(test)
            diagnostics.append(dict(dataset=task, excluded=name, n=int(fit.nobs),
                                    residual_df=int(fit.df_resid), **diagnostic))
            records = group.loc[fit.resid.index, columns[:-1]].copy()
            records.insert(1, "excluded", name)
            records["fitted_log_error"] = fit.fittedvalues
            records["residual"] = fit.resid
            records["leverage"] = fit.get_influence().hat_matrix_diag
            residuals.append(records)
            refits[task].append((excluded, fit))
    tests = pd.concat(tests, ignore_index=True)
    tests.to_csv(output / "architecture_exclusion_terms.csv", index=False)
    tests.loc[tests.term.eq(TERM)].to_csv(output / "architecture_exclusion_interaction.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "architecture_exclusion_diagnostics.csv", index=False)
    pd.concat(residuals, ignore_index=True).to_csv(output / "architecture_exclusion_residuals.csv", index=False)
    if plots:
        write_diagnostics(refits, output)
    return tests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factorial_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.factorial_csv, args.output)
