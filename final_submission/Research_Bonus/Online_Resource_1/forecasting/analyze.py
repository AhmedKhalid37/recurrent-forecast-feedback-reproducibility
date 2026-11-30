# OpenAI Codex statistical audit and figure generation. HC3 core adapted from
# the Anthropic Claude-assisted hc3_type2.py supplied by the students.
import argparse
import itertools
import json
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

from . import engine as e

MODELS = ("RNN", "LSTM", "GRU", "ESN", "N-HiTS", "PatchTST")
LEADS = (1, 20, 50, 100)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def type_two(data, without_lstm=False):
    dataset = data.copy()
    if without_lstm:
        dataset = dataset[dataset.architecture != "LSTM"].copy()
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
        if without_lstm and term=="C(seed)":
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
    assert len(out)==(15 if without_lstm else 16)
    if not without_lstm:
        assert fit.df_resid == {3:106,5:212}[data.seed.nunique()]
    out["BH_q"] = multipletests(out.p,method="fdr_bh")[1]
    out["BH_q_HC3"] = multipletests(out.p_HC3,method="fdr_bh")[1]
    resid = fit.resid
    diagnostic = dict(shapiro_p=float(stats.shapiro(resid).pvalue),
                      breusch_pagan_p=float(het_breuschpagan(resid,x)[1]),
                      resid_abs_max=float(np.max(np.abs(resid))))
    return out,diagnostic


def interval(values):
    values=np.asarray(values,dtype="d")
    mean=float(values.mean())
    out=dict(n=len(values),mean=mean,median=float(np.median(values)),
             minimum=float(values.min()),maximum=float(values.max()))
    if len(values)>1:
        sd=float(values.std(ddof=1))
        se=sd/np.sqrt(len(values))
        half=float(stats.t.ppf(.975,len(values)-1)*se)
        p=2*float(stats.t.sf(abs(mean)/se,len(values)-1)) if se else (1.0 if mean==0 else 0.0)
        out.update(sd=sd,t_low=mean-half,t_high=mean+half,p=p)
    return out


def paired(followup, choices):
    rows=[]
    for task, group in followup.groupby("dataset"):
        ref=choices[task]["reference"]
        by_seed=group.pivot(index="seed",columns="architecture",values="test_rmse_rollout_norm")
        records=[]
        for model in by_seed:
            if model==ref:
                continue
            diff=(by_seed[model]-by_seed[ref]).dropna()
            if diff.empty:
                continue
            records.append(dict(dataset=task,architecture=model,reference=ref,**interval(diff),
                                seed_differences=json.dumps(diff.to_dict())))
        if records and all("p" in row for row in records):
            for row,p in zip(records,multipletests([r["p"] for r in records],method="holm")[1]):
                row["p_holm"]=float(p)
        rows.extend(records)
    return pd.DataFrame(rows)


def baseline_tables(root,cfg):
    rows, phases, curves = [], [], []
    for task in ("mg","electricity"):
        series=np.load(root/"data"/(task+".npy"),allow_pickle=False)
        for split in ("val","test"):
            w=e.SeriesWindows(series,cfg,split,cfg["MAX_EVAL_ORIGINS"],True)
            x,y=next(w.batches(len(w.origins)))
            x,y=x[:,:,0].numpy(),y[:,:,0].numpy()
            preds={"Persistence":np.broadcast_to(x[:,-1:],y.shape),"Training mean":np.zeros_like(y)}
            if task=="electricity" and w.C>=24:
                preds["Daily seasonal naive"]=x[:,w.C-24+np.arange(w.H)%24]
            for model,p in preds.items():
                rows.append(dict(dataset=task,split=split,architecture=model,**e.metrics_from_arrays(p,y,w.std)))
                diff=p.astype("d")-y.astype("d")
                curves+= [dict(dataset=task,split=split,architecture=model,lead=i+1,
                              nrmse=value) for i,value in enumerate(np.sqrt((diff**2).mean(axis=0)))]
            if task=="mg" and split=="val":
                diff=preds["Persistence"].astype("d")-y.astype("d")
                phases += [dict(origin=o,context_last=float(x[i,-1]),
                                local_slope=float(x[i,-1]-x[i,-2]),
                                nrmse=float(np.sqrt((diff[i]**2).mean())))
                           for i,o in enumerate(w.origins)]
    return pd.DataFrame(rows),pd.DataFrame(phases),pd.DataFrame(curves)


def paired_factors(main):
    contrasts=[]
    for (task,model),group in main.groupby(["dataset","architecture"]):
        spans=group.groupby(["seed","tbptt"]).test_rmse_rollout_norm.mean().unstack()
        clips=group.groupby(["seed","clip"]).test_rmse_rollout_norm.mean().unstack()
        for span in (20,50):
            contrasts.append(dict(dataset=task,architecture=model,contrast=f"{span} minus full",
                                  **interval(spans[span]-spans["full"])))
        contrasts.append(dict(dataset=task,architecture=model,contrast="clipping on minus off",
                              **interval(clips[True]-clips[False])))
    return pd.DataFrame(contrasts)


def lead_error_figure(out, curves):
    styles = {
        "RNN": ("#0072B2", "-"), "LSTM": ("#D55E00", "-"), "GRU": ("#009E73", "-"),
        "ESN": ("#CC79A7", "-"), "N-HiTS": ("#E69F00", "--"), "PatchTST": ("#56B4E9", "--"),
        "Persistence": ("#7F7F7F", ":"), "Training mean": ("#8C564B", ":"),
        "Daily seasonal naive": ("#000000", "-."),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    test = curves[curves.split.eq("test")]
    for ax, (dataset, title) in zip(axes, (("electricity", "Electricity"), ("mg", "Mackey–Glass"))):
        for model, group in test[test.dataset.eq(dataset)].groupby("architecture"):
            mean_by_lead = group.groupby("lead").nrmse.mean()
            color, linestyle = styles[model]
            ax.plot(mean_by_lead.index, mean_by_lead.values, color=color, linestyle=linestyle,
                    marker="o", markersize=2, label=model)
        ax.set(title=title, xlabel="Forecast lead", ylabel="Test NRMSE")
    handles = {line.get_label(): line for ax in axes for line in ax.lines}
    ordered = [handles[model] for model in styles if model in handles]
    fig.legend(handles=ordered, loc="outside upper center", ncols=5, frameon=False)
    fig.savefig(out / "lead_errors.png", dpi=180)
    plt.close(fig)


def figures(out, main, followup, baseline, curves, pairs):
    if not main.empty and main.architecture.isin(MODELS[:3]).any():
        sub=main[main.architecture.isin(MODELS[:3])]
        fig, axes=plt.subplots(1,2,figsize=(9,3.4),layout="constrained")
        for ax,(task,group) in zip(axes,sub.groupby("dataset")):
            for model,b in group.groupby("architecture"):
                means=b.groupby(["seed","forcing"]).test_rmse_rollout_norm.mean().unstack().reindex(columns=["always","scheduled","never"])
                ax.errorbar(means.columns,means.mean(),yerr=means.std(ddof=1) if len(means)>1 else None,marker="o",capsize=3,label=model)
            ax.set(title=task,ylabel="Test NRMSE")
            ax.legend(frameon=False)
        fig.savefig(out/"feedback.png",dpi=180)
        plt.close(fig)
        sub=main[main.architecture.eq("ESN")]
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.2),layout="constrained")
        for ax,(task,g) in zip(axes,sub.groupby("dataset")):
            for i,(seed,b) in enumerate(g.groupby("seed")):
                ax.plot(b.esn_size+i*10,b.test_rmse_rollout_norm,"o",label=str(seed),alpha=.8)
            ax.set(title=task,ylabel="Test NRMSE (log)",xlabel="Reservoir units",yscale="log",xticks=sorted(g.esn_size.unique()))
        h,l=axes[-1].get_legend_handles_labels()
        fig.legend(h,l,loc="outside upper center",ncols=len(l),frameon=False)
        fig.savefig(out/"esn.png",dpi=180)
        plt.close(fig)
    lead_error_figure(out, curves)
    if len(pairs) and "t_low" in pairs:
        fig,axes=plt.subplots(1,2,figsize=(9.4,3),layout="constrained")
        for ax,(task,g) in zip(axes,pairs.groupby("dataset")):
            ax.axvline(0,c=".3",lw=.7)
            ax.errorbar(g["mean"],g.architecture,xerr=g["mean"]-g["t_low"],fmt="o",capsize=3)
            ax.set(title=f"{task} vs {g.reference.iloc[0]}",xlabel="Paired test NRMSE difference")
        fig.savefig(out/"paired.png",dpi=180)
        plt.close(fig)


def prediction_diagnostics(root, rows, config):
    leads, diagnostics, lags, examples=[],[],[],[]
    series=np.load(root/"data/electricity.npy",allow_pickle=False)
    threshold=float(np.quantile(series[:int(.7*len(series))],.9))
    timestamp=pd.Timestamp(load(root/"data/data_audit.json")["electricity"]["start_timestamp"])
    for path,row in rows:
        if row["status"]!="ok":
            continue
        model,task,seed=row["architecture"],row["dataset"],row["seed"]
        for name,split in (("validation.npz","val"),("test.npz","test")):
            with np.load(path.parent/name,allow_pickle=False) as values:
                pred=values["predictions"].astype("d")
                target=values["targets"].astype("d")
                idx=values["origins"][:,None]+config["CONTEXT"]+np.arange(pred.shape[1])
                delta=pred-target
                std,mean=float(values["train_std"]),float(values["train_mean"])
                keys=dict(dataset=task,architecture=model,seed=seed,split=split)
                leads += [dict(keys,lead=i+1,nrmse=value) for i,value in enumerate(np.sqrt((delta**2).mean(axis=0)))]
                if split=="test" and seed==42:
                    examples += [dict(keys,origin=int(idx[0,0])-config["CONTEXT"],lead=i+1,
                                      prediction=float(p*std+mean),actual=float(y*std+mean))
                                 for i,(p,y) in enumerate(zip(pred[0],target[0]))]
                if task!="electricity":
                    continue
                hour=(idx+timestamp.hour)%24
                for group,masks in (
                    ("hour",[(i,hour==i) for i in range(24)]),
                    ("direction",[("rising",series[idx]>series[idx-1]),("falling",series[idx]<series[idx-1])]),
                    ("load",[("high",series[idx]>=threshold),("below",series[idx]<threshold)])):
                    for label,mask in masks:
                        if mask.any():
                            v=delta[mask]
                            diagnostics.append(dict(keys,group=group,level=label,n=len(v),
                                                    nrmse=float(np.sqrt((v**2).mean())),mae=float(np.abs(v).mean()*std),
                                                    signed_error=float(v.mean()*std)))
                if model=="GRU" and pred.shape[1]>24:
                    pc=pred-pred.mean(axis=1,keepdims=True)
                    yc=target-target.mean(axis=1,keepdims=True)
                    for shift in range(-12,13):
                        if shift>0:
                            a,b=pc[:,shift:],yc[:,:-shift]
                        elif shift<0:
                            a,b=pc[:,:shift],yc[:,-shift:]
                        else:
                            a,b=pc,yc
                        lags.append(dict(keys,forecast_delay=shift,mse=float(((a-b)**2).mean())))
    return pd.DataFrame(leads),pd.DataFrame(diagnostics),pd.DataFrame(lags),pd.DataFrame(examples)


def analyze(root,out,factorial_seeds=None):
    root,out=Path(root),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    cfg=load(root/"config.json")
    flags=load(root/"validation_choices.json")["recipes"]
    base_paths=sorted(root.glob("fits/factorial-base/*/record.json"))
    followup_paths=sorted(root.glob("fits/followup/*/record.json"))
    extra_paths=sorted(root.glob("fits/factorial-extension/*/record.json"))
    smoke=cfg["PRESET"]=="smoke"
    if len(base_paths)!=(8 if smoke else 342) or len(followup_paths)!=(12 if smoke else 60):
        raise ValueError("The base and follow-up must be complete.")
    records={p:load(p) for p in base_paths+followup_paths+extra_paths}
    if not all(records[p]["status"]=="ok" for p in base_paths+followup_paths):
        raise ValueError("Base or follow-up contains a failed fit. See the evidence records.")
    has_extension=(factorial_seeds!=3 and len(extra_paths)==228
                   and all(records[p]["status"]=="ok" for p in extra_paths))
    if factorial_seeds==5 and not has_extension:
        raise ValueError("The selected five-seed extension is incomplete.")
    main=pd.DataFrame([records[p] for p in base_paths+(extra_paths if has_extension else [])])
    followup=pd.DataFrame([records[p] for p in followup_paths])
    followup_summary=pd.DataFrame([dict(dataset=task,architecture=model,split=prefix[:-1],metric=metric,**interval(b[prefix+metric]))
        for (task,model),b in followup.groupby(["dataset","architecture"])
        for prefix,metric in itertools.product(("val_","test_"),("rmse_rollout_norm","mae","signed_error"))])
    baseline,phases,curves=baseline_tables(root,cfg)
    leads,diagnostics,lags,examples=prediction_diagnostics(root,[(p,records[p]) for p in followup_paths],cfg)
    curves=pd.concat((curves,leads),ignore_index=True)
    pairs=paired(followup,flags)
    result=dict(factorial=main,followup=followup,followup_summary=followup_summary,baseline=baseline,
                mg_validation_phase=phases,leads=curves,electricity_diagnostics=diagnostics,gru_lag=lags,
                example_forecasts=examples,paired=pairs)
    if not smoke:
        neural=main[main.architecture.isin(MODELS[:3])]
        table,sensitivity,residuals=[],[],[]
        for task,b in neural.groupby("dataset"):
            result1,diagnostic=type_two(b)
            result2,diagnostic2=type_two(b,without_lstm=True)
            table.append(result1.assign(dataset=task))
            sensitivity.append(result2.assign(dataset=task))
            residuals.extend([dict(dataset=task,specification="all",**diagnostic),
                              dict(dataset=task,specification="without LSTM",**diagnostic2)])
        result.update(anova=pd.concat(table),anova_without_lstm=pd.concat(sensitivity),
                      residuals=pd.DataFrame(residuals),contrasts=paired_factors(neural))
    for name,frame in result.items():
        frame.to_csv(out/(name+".csv"),index=False)
    figures(out,main,followup,baseline,curves,pairs)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description="Regenerate forecast study analyses and figures from measured records.")
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--factorial-seeds",type=int,choices=(3,5))
    args=p.parse_args()
    analyze(args.run,args.output,args.factorial_seeds)
