# Written with AI assistance: Anthropic Claude. Declare this if you use it in the project.
# Type II Wald F tests with HC3 covariance for the 162-fit factorial of each task.
# The hypothesis for each term is built from the design matrix (X'X)^-1, then tested
# with the HC3 covariance. As a check, the same hypotheses tested with the ordinary
# covariance must reproduce the ordinary Type II F values.
#
# Usage: python hc3_type2.py results/final_executed/all_342_fits_display_export.csv
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

data = pd.read_csv(sys.argv[1])
neural = data[data.Model != "ESN"].copy()
neural["y"] = np.log1p(neural["Test NRMSE"])
formula = ("y ~ C(Seed) + C(Model, Sum) * C(Truncation, Sum)"
           " * C(Clipping, Sum) * C(Feedback, Sum)")

for task, group in neural.groupby("Task"):
    fit = smf.ols(formula, data=group).fit()
    ordinary = anova_lm(fit, typ=2).drop("Residual")
    info = getattr(fit.model.data, "design_info", None) or fit.model.data.model_spec
    X = fit.model.exog
    bread = np.linalg.pinv(X.T @ X)
    v_hc3 = np.asarray(fit.get_robustcov_results(cov_type="HC3").cov_params())
    v_ols = np.asarray(fit.cov_params())
    identity = np.eye(X.shape[1])
    terms = [t for t in info.term_names if t != "Intercept"]
    rows = []
    for term in terms:
        factors = set(term.split(":"))
        L1 = identity[info.term_name_slices[term]]
        higher = [t for t in terms if t != term and factors < set(t.split(":"))]
        R = L1
        if higher:
            L2 = np.vstack([identity[info.term_name_slices[t]] for t in higher])
            L12 = np.vstack([L1, L2])
            _, _, vt = np.linalg.svd(L2 @ bread @ L12.T)
            R = vt[len(L2):] @ L12
        b = R @ np.asarray(fit.params)
        f_hc3 = b @ np.linalg.solve(R @ v_hc3 @ R.T, b) / len(R)
        f_check = b @ np.linalg.solve(R @ v_ols @ R.T, b) / len(R)
        assert np.isclose(f_check, ordinary.loc[term, "F"], rtol=1e-5), term
        rows.append((term.replace(", Sum", ""), len(R), f_hc3,
                     stats.f.sf(f_hc3, len(R), fit.df_resid)))
    out = pd.DataFrame(rows, columns=["term", "df", "F_HC3", "p_HC3"])
    out["BH_q_HC3"] = multipletests(out.p_HC3, method="fdr_bh")[1]
    print(f"\n{task} (residual df = {int(fit.df_resid)}, {len(out)} terms)")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
