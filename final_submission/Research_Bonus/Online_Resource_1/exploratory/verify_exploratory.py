"""OpenAI ChatGPT: verify the saved Chronos-2 forecasts and selected polynomial rows; no GPU required."""
from pathlib import Path
import argparse, json, numpy as np, pandas as pd
P=Path(__file__).resolve().parent

def build(output):
    pred=pd.read_csv(P/'chronos2_predictions.csv'); summary=pd.read_csv(P/'chronos2_official_results.csv'); grid=pd.read_csv(P/'nvar_results/nvar_20_candidate_validation_only.csv'); selected=pd.read_csv(P/'nvar_results/nvar_selected_evaluations.csv')
    assert len(pred)==17200 and not pred.duplicated(['dataset','split','origin','lead']).any()
    assert np.array_equal(pred.mean_normalized,pred.median_normalized)
    provenance=json.loads((P/'chronos2_provenance.json').read_text())
    assert summary.revision.eq(provenance['revision']).all()
    rows=[]
    for task,label in [('mg','Mackey--Glass'),('electricity','Electricity')]:
        ser=np.load(P.parent/'evidence/original/run/data'/f'{task}.npy').astype(np.float64); n=len(ser); tr=int(n*.7); va=int(n*.85); mean=ser[:tr].mean(); sd=ser[:tr].std()
        for split,lo,hi in [('val',tr,va),('test',va,n)]:
            q=pred[(pred.dataset==task)&(pred.split==split)]; row=summary[(summary.dataset==task)&(summary.split==split)].iloc[0]
            assert len(q)==int(row.n_origins)*100 and q.groupby('origin').size().eq(100).all()
            assert q.origin.min()>=lo and (q.origin+99+q.lead).max()<hi
            target=(ser[q.origin.to_numpy()+99+q.lead.to_numpy()]-mean)/sd
            assert np.allclose(target,q.target_normalized,atol=1e-5,rtol=1e-5)
            err=q.median_normalized-q.target_normalized
            assert np.isclose(np.sqrt(np.mean(err**2)),row.NRMSE,rtol=1e-10)
        g=grid[grid.dataset==task]; x=selected[selected.dataset==task].iloc[0]; assert len(g)==20 and int(g.loc[g.validation_NRMSE.idxmin(),'candidate'])==int(x.candidate)
        rows.append((label,'Polynomial NVAR',x.validation_NRMSE,x.test_NRMSE))
        ss=summary[summary.dataset==task].set_index('split'); rows.append((label,'Chronos-2 (median)',ss.loc['val','NRMSE'],ss.loc['test','NRMSE']))
    output.parent.mkdir(parents=True,exist_ok=True)
    lines=[r'\begin{tabular}{llrr}',r'\toprule',r'Task & Reference & Validation & Test \\',r'\midrule']
    for task,method,v,t in rows: lines.append(f'{task} & {method} & {v:.5f} & '+(f'{t:.5f}' if np.isfinite(t) else 'Diverged')+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}']); output.write_text('\n'.join(lines)+'\n')
    print('Verified 17,200 forecast rows, target alignment, pooled NRMSE, and 40 archived polynomial validation candidates. Polynomial test metrics are archived values, not independently recalculated here.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);build(p.parse_args().output)
