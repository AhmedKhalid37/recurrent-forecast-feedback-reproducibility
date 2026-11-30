# OpenAI Codex: independent comparison of archived raw records and display exports.
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .analyze import baseline_tables, figures, interval, paired, paired_factors, type_two


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def collect(paths):
    return pd.DataFrame([read_json(p) for p in sorted(paths)])


def matches_archive_tables(raw, csv, cols, tol=1e-12):
    expected=raw.copy()
    actual=csv.copy()
    keys=cols["keys"]
    metrics=cols["metrics"]
    for f in (expected,actual):
        f["key"]=list(zip(*(f[c].fillna("").map(str) for c in keys)))
        assert f["key"].is_unique
        assert (f.status=="ok").all()
    both=expected.merge(actual,on="key",suffixes=("_archive","_other"),validate="one_to_one")
    assert len(both)==len(raw)==len(csv)
    worst={}
    for metric in metrics:
        first,second=both[metric+"_archive"],both[metric+"_other"]
        np.testing.assert_allclose(first,second,atol=tol/100,rtol=tol)
        worst[metric]=dict(max_absolute=float((first-second).abs().max()),
                           max_relative=float(((first-second)/first).abs().max()))
    return worst


def normalized(frame):
    data=frame.rename(columns={"Task":"dataset","Model":"architecture","Seed":"seed","Truncation":"tbptt",
        "Clipping":"clip","Feedback":"forcing","Reservoir units":"esn_size","Status":"status",
        "Validation NRMSE":"val_rmse_rollout_norm","Test NRMSE":"test_rmse_rollout_norm"})
    data=data.replace({"dataset":{"Mackey–Glass":"mg","Electricity":"electricity"}})
    if "esn_size" in data:
        for c in ("tbptt","clip","forcing","esn_size"):
            data[c]=data[c].astype("string").replace("—","").fillna("").map(lambda v: str(v).removesuffix(".0"))
    return data


def build(archive,exports,out):
    archive,exports,out=map(Path,(archive,exports,out))
    out.mkdir(parents=True,exist_ok=True)
    main=collect((archive/"runs").glob("*.json"))
    followup=collect((archive/"followup").glob("*/*.json"))
    followup=followup[followup.test_rmse_rollout_norm.notna()].copy()
    assert len(main)==342 and len(followup)==60
    assert set(main.seed)=={42,123,2026} and set(followup.seed)=={42,123,2026,1701,3255}
    assert main.groupby(["dataset","architecture"]).size().sort_values().tolist()==[9,9,54,54,54,54,54,54]
    assert (followup.groupby(["dataset","architecture"]).size()==5).all()
    scores=["val_rmse_rollout_norm","test_rmse_rollout_norm"]
    keys=["dataset","architecture","seed"]
    main_keys=keys+["tbptt","clip","forcing","esn_size"]
    cv=normalized(main)
    checks=dict(
        main_raw_vs_saved_table=matches_archive_tables(cv,normalized(pd.read_csv(archive/"tables/main_runs.csv")),
                          dict(keys=main_keys,metrics=scores)),
        followup_raw_vs_saved_table=matches_archive_tables(followup,pd.read_csv(archive/"tables/five_seed_runs.csv"),
                          dict(keys=keys,metrics=scores)),
        main_raw_vs_notebook_export=matches_archive_tables(cv,normalized(pd.read_csv(exports/"all_342_fits_display_export.csv")),
                          dict(keys=main_keys,metrics=scores),tol=5.1e-6),
        followup_raw_vs_notebook_export=matches_archive_tables(followup,normalized(pd.read_csv(exports/"followup_60_fits_display_export.csv")),
                          dict(keys=keys,metrics=scores),tol=5.1e-6),
        data_sha256={p.name:sha(p) for p in sorted((archive/"data").glob("*.npy"))},
        origin="Raw archived integrated RTX run exp_8e87a7043b67bc85. Derived statistical audit, not new training.")
    neural=main[main.architecture.ne("ESN")].copy()
    for i,r in neural.iterrows():
        hist=read_json(archive/"epochs"/(r.run_key+".json"))
        grad=[v for epoch in hist for v in epoch["grad_norms_preclip"]]
        assert len(grad)==r.optimizer_updates
        neural.loc[i,"clipping_fraction"]=float(np.mean(np.asarray(grad)>1)) if r["clip"] else 0
    main.loc[neural.index,"clipping_fraction"]=neural.clipping_fraction
    summaries,sens,resid=[],[],[]
    for task,d in neural.groupby("dataset"):
        an,diag=type_two(d)
        without,diag_without=type_two(d,True)
        summaries.append(an.assign(dataset=task))
        sens.append(without.assign(dataset=task))
        resid.extend([dict(dataset=task,specification="all",**diag),dict(dataset=task,specification="without LSTM",**diag_without)])
    selected=pd.read_csv(archive/"tables/selected_runs.csv")
    choices={t:{"reference":g.groupby("architecture").val_rmse_rollout_norm.mean().idxmin()} for t,g in selected.groupby("dataset")}
    baseline,phase,curves=baseline_tables(archive,read_json(archive/"config.json"))
    model_leads=[]
    config=read_json(archive/"config.json")
    for task,group in followup.groupby("dataset"):
        series=np.load(archive/"data"/(task+".npy"),allow_pickle=False)
        sd=float(np.std(series[:int(.7*len(series))],dtype="d"))
        for _,r in group.iterrows():
            for split in ("val","test"):
                for lead in (1,20,50,100):
                    val=r.get(f"{split}_rmse_{lead}")
                    if val is not None and pd.notna(val):
                        model_leads.append(dict(dataset=task,split=split,architecture=r.architecture,
                                                lead=lead,seed=r.seed,nrmse=val/sd))
    curves=pd.concat((curves,pd.DataFrame(model_leads)),ignore_index=True)
    fx=pd.DataFrame([dict(dataset=t,architecture=m,split=p[:-1],metric="rmse_rollout_norm",**interval(g[p+"rmse_rollout_norm"]))
                     for (t,m),g in followup.groupby(["dataset","architecture"]) for p in ("val_","test_")])
    result=dict(factorial=main,followup=followup,followup_summary=fx,baseline=baseline,mg_validation_phase=phase,
                anova=pd.concat(summaries),anova_without_lstm=pd.concat(sens),residuals=pd.DataFrame(resid),
                contrasts=paired_factors(neural),paired=paired(followup,choices),selected=selected,leads=curves)
    for name,table in result.items():
        table.to_csv(out/(name+".csv"),index=False)
    figures(out,main,followup,baseline,curves,result["paired"])
    (out/"archive-verification.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
    return checks


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","display_exports","destination"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(build(args.archive,args.display_exports,args.destination),indent=2))
