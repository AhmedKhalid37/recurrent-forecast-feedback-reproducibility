# OpenAI Codex: compare the complete factorial with its original same-run three-seed subset.
import argparse
import itertools
from pathlib import Path

import pandas as pd

from .analyze import paired_factors, type_two

TASKS=("mg","electricity")
PRIMARY=(42,123,2026)
MODELS=("RNN","LSTM","GRU")


def fmt_order(group, policy):
    means=group[group.forcing==policy].groupby("architecture").test_rmse_rollout_norm.mean()
    return " < ".join(means.sort_values().index)


def ci_direction(row):
    return "lower" if row.t_high<0 else "higher" if row.t_low>0 else "inconclusive"


def rebuild(analysis):
    analysis=Path(analysis)
    if not (analysis/"factorial.csv").exists():
        raise FileNotFoundError(analysis/"factorial.csv")
    all_rows=pd.read_csv(analysis/"factorial.csv")
    if set(all_rows.seed)==set(PRIMARY):
        return
    assert set(all_rows.seed)=={*PRIMARY,1701,3255} and len(all_rows)==570
    base=all_rows[all_rows.seed.isin(PRIMARY)].copy()
    assert len(base)==342
    folder=analysis/"three_seed_reference"
    folder.mkdir(exist_ok=True)
    base.to_csv(folder/"factorial.csv",index=False)
    base[base.architecture=="ESN"].to_csv(folder/"esn_size_sweep.csv",index=False)
    prior,restricted,assumptions=[],[],[]
    b_neural=base[base.architecture.isin(MODELS)].copy()
    b_neural["tbptt"]=b_neural.tbptt.map(lambda x: "full" if x=="full" else int(x))
    full_neural=all_rows[all_rows.architecture.isin(MODELS)]
    for task in TASKS:
        b=b_neural[b_neural.dataset==task]
        for drop,output in ((False,prior),(True,restricted)):
            frame,metrics=type_two(b,drop)
            output.append(frame.assign(dataset=task))
            assumptions.append(dict(dataset=task,without_lstm=drop,**metrics))
    prior,restricted=pd.concat(prior,ignore_index=True),pd.concat(restricted,ignore_index=True)
    prior.to_csv(folder/"anova.csv",index=False)
    restricted.to_csv(folder/"anova_without_lstm.csv",index=False)
    pd.DataFrame(assumptions).to_csv(folder/"residuals.csv",index=False)
    old_contrasts=paired_factors(b_neural)
    old_contrasts.to_csv(folder/"contrasts.csv",index=False)

    changes=[]
    full_reports=[("all recurrent",prior,"anova.csv"),("without LSTM",restricted,"anova_without_lstm.csv")]
    for specification,old,name in full_reports:
        new=pd.read_csv(analysis/name)
        j=old.merge(new,on=["dataset","term"],suffixes=("_3","_5"),validate="one_to_one")
        assert len(j)==len(old)==len(new)
        for field in ("BH_q","BH_q_HC3"):
            for _,r in j.iterrows():
                a,b=r[field+"_3"],r[field+"_5"]
                changes.append(dict(category=specification,dataset=r.dataset,estimand=r.term,measure=field,
                                    three=a,five=b,changed=bool((a<.05)!=(b<.05))))
    old_keys=old_contrasts.set_index(["dataset","architecture","contrast"])
    new_keys=pd.read_csv(analysis/"contrasts.csv").set_index(old_keys.index.names)
    assert set(old_keys.index)==set(new_keys.index)
    for (task,model,contrast),r in old_keys.iterrows():
        a,b=ci_direction(r),ci_direction(new_keys.loc[(task,model,contrast),:])
        changes.append(dict(category="matched contrasts",dataset=task,estimand=f"{model} {contrast}",
                            measure="95% interval direction",three=a,five=b,changed=a!=b))
    for task,forcing in itertools.product(TASKS,("always","scheduled","never")):
        a=fmt_order(b_neural[b_neural.dataset==task],forcing)
        b=fmt_order(full_neural[full_neural.dataset==task],forcing)
        changes.append(dict(category="feedback rankings",dataset=task,estimand=forcing,measure="mean test error order",
                            three=a,five=b,changed=a!=b))
    for task in TASKS:
        a=base[(base.dataset==task)&(base.architecture=="ESN")]
        b=all_rows[(all_rows.dataset==task)&(all_rows.architecture=="ESN")]
        ac,bc=int((a.test_rmse_rollout_norm>5).sum()),int((b.test_rmse_rollout_norm>5).sum())
        changes.append(dict(category="reservoir",dataset=task,estimand="test NRMSE > 5",measure="count / total",
                            three=f"{ac}/{len(a)}",five=f"{bc}/{len(b)}",changed=(ac>0)!=(bc>0)))
    pd.DataFrame(changes).to_csv(analysis/"extension_sensitivity.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis",type=Path)
    rebuild(p.parse_args().analysis)
