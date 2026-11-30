"""Post hoc leave-one-architecture-out factorial sensitivity.

Uses only the archived 5-seed recurrent grid. No retraining, no new held-out test.
This is exploratory and may be invalid as an independent confirmatory test because
all candidate decisions were made after examining the test results.
Statistical routine adapted from bai301_run/analyze.py; sources credited therein.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests
BASE=Path(__file__).resolve().parent
IN=BASE/'source'/'analysis_outputs'/'factorial.csv'
OUT=BASE/'leave_one_out_results.csv'
frame=pd.read_csv(IN)
frame=frame[(frame['architecture'].isin(['RNN','LSTM','GRU'])) & (frame['status']=='ok')].copy()
assert len(frame)==540, f'expected 540 complete neural fits, got {len(frame)}'
rows=[]
for task in ['mg','electricity']:
    task_frame=frame[frame.dataset==task]
    assert len(task_frame)==270
    for omitted in ['None','RNN','LSTM','GRU']:
        subset=task_frame if omitted=='None' else task_frame[task_frame.architecture!=omitted]
        assert len(subset)==(270 if omitted=='None' else 180)
        df=subset.copy();df['y']=np.log1p(df.test_rmse_rollout_norm)
        formula='y ~ C(seed) + C(architecture, Sum)*C(tbptt, Sum)*C(clip, Sum)*C(forcing, Sum)'
        fit=smf.ols(formula, data=df).fit()
        ordinary=anova_lm(fit,typ=2).drop('Residual')
        info=getattr(fit.model.data,'design_info',None) or fit.model.data.model_spec
        x=fit.model.exog; bread=np.linalg.pinv(x.T@x)
        v_ols=np.asarray(fit.cov_params());v_hc3=np.asarray(fit.get_robustcov_results(cov_type='HC3').cov_params())
        identity=np.eye(x.shape[1]); terms=[t for t in info.term_names if t != 'Intercept' and (omitted=='None' or t != 'C(seed)')]
        evidence=[]
        for term in terms:
            factors=set(term.split(':'))
            l1=identity[info.term_name_slices[term]]
            higher=[t for t in terms if factors < set(t.split(':'))]
            r=l1
            if higher:
                l2=np.vstack([identity[info.term_name_slices[t]] for t in higher]);both=np.vstack([l1,l2]);_,_,vt=np.linalg.svd(l2@bread@both.T);r=vt[len(l2):]@both
            b=r@np.asarray(fit.params)
            f_ols=float(b@np.linalg.solve(r@v_ols@r.T,b)/len(r))
            assert np.isclose(f_ols,ordinary.loc[term,'F'],rtol=1e-5), (task,omitted,term)
            f_hc3=float(b@np.linalg.solve(r@v_hc3@r.T,b)/len(r))
            evidence.append({'term':term,'F':f_ols,'p':float(stats.f.sf(f_ols,len(r),fit.df_resid)),
                             'F_HC3':f_hc3,'p_HC3':float(stats.f.sf(f_hc3,len(r),fit.df_resid))})
        q=multipletests([r['p'] for r in evidence],method='fdr_bh')[1]
        qh=multipletests([r['p_HC3'] for r in evidence],method='fdr_bh')[1]
        check=next(i for i,v in enumerate(evidence) if v['term']=='C(architecture, Sum):C(forcing, Sum)')
        row={'dataset':task,'excluded_architecture':omitted,'included_models':'+'.join(sorted(subset.architecture.unique())),
             'n_fits':len(subset),'n_terms_in_FDR_family':len(evidence),'resid_df':int(fit.df_resid),
             'interaction_F_OLS':evidence[check]['F'],'interaction_p_OLS':evidence[check]['p'],'interaction_q_OLS':q[check],
             'interaction_F_HC3':evidence[check]['F_HC3'],'interaction_p_HC3':evidence[check]['p_HC3'],'interaction_q_HC3':qh[check],
             'HC3_detected_at_0p05':bool(qh[check]<.05)}
        rows.append(row)
        print(task,omitted,'OLS F/q',f'{row["interaction_F_OLS"]:.3f}',f'{row["interaction_q_OLS"]:.4g}','HC3 F/q',f'{row["interaction_F_HC3"]:.3f}',f'{row["interaction_q_HC3"]:.4g}')
result=pd.DataFrame(rows);result.to_csv(OUT,index=False)
print('Saved',OUT)
