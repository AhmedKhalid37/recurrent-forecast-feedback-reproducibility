# OpenAI Codex: supplemental tables, diagnostics, and figures from committed run files.
from collections import defaultdict
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import engine as e


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_old(new_base, old_table):
    old=pd.read_csv(old_table)
    keys=["dataset","architecture","seed","tbptt","clip","forcing","esn_size"]
    new=new_base.copy()
    for frame in (new,old):
        for k in keys:
            frame[k]=frame[k].astype(str)
    both=new.merge(old,on=keys,validate="one_to_one",suffixes=("_new","_old"))
    assert len(both)==len(new)==len(old)==342
    records=[]
    for (task,model),group in both.groupby(keys[:2]):
        for split in ("val","test"):
            key=split+"_rmse_rollout_norm"
            delta=group[key+"_new"]-group[key+"_old"]
            reference=group[key+"_old"].abs()
            records.append(dict(dataset=task,architecture=model,split=split,fits=len(group),
                               within_tolerance=int((delta.abs()<=1e-6+1e-5*reference).sum()),
                               max_abs_delta=float(delta.abs().max()),mean_delta=float(delta.mean()),
                               max_relative_delta=float((delta.abs()/reference).max())))
    return pd.DataFrame(records)


def plot_example(frame, root, out):
    fig,axes=plt.subplots(2,1,figsize=(8.6,5.6),layout="constrained")
    for ax,(task,b) in zip(axes,frame.groupby("dataset")):
        b=b.sort_values("lead")
        actual=b.groupby("lead").actual.first()
        origin=int(b.origin.iloc[0])
        series=np.load(root/"data"/(task+".npy"),allow_pickle=False)
        context=series[origin:origin+100]
        ax.plot(np.arange(-99,1),context,c=".45",lw=1,label="Observed context")
        ax.axvline(0,color=".6",lw=.75)
        ax.plot(actual.index,actual.values,lw=2,c="black",label="Observed")
        for model,g in b.groupby("architecture"):
            ax.plot(g.lead,g.prediction,lw=1,label=model)
        ax.set(title=f"{task} · test seed 42 · origin {b.origin.iloc[0]}",xlabel="Lead",
               ylabel="Hourly load (source units)" if task=="electricity" else "Simulated amplitude")
    h,l=axes[-1].get_legend_handles_labels()
    fig.legend(h,l,loc="outside upper center",ncols=4,frameon=False)
    fig.savefig(out/"example.png",dpi=180)
    plt.close(fig)


def plot_training(main, fits, out):
    fig,axes=plt.subplots(2,2,figsize=(9.5,5.4),layout="constrained")
    for row,task in enumerate(("mg","electricity")):
        for model in ("RNN","LSTM","GRU"):
            fit=main[(main.dataset==task)&(main.architecture==model)&(main.seed==42)].iloc[0]
            history=pd.DataFrame(read(fits[fit.fit_id]/"history.json"))
            axes[row,0].plot(history.epoch,history.mean_train_loss,label=model)
            h=history.dropna(subset="val_rmse_rollout_norm")
            axes[row,1].plot(h.epoch,h.val_rmse_rollout_norm,marker="o",ms=4,label=model)
        axes[row,0].set(title=f"{task} · training",ylabel="Mean scaled MSE",yscale="log",xlabel="Epoch")
        axes[row,1].set(title=f"{task} · free-running validation",ylabel="Validation NRMSE",xlabel="Epoch")
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside upper center",ncols=3,frameon=False)
    fig.savefig(out/"training.png",dpi=180)
    plt.close(fig)


def supplement(root,out,old_table=None):
    root,out=Path(root),Path(out)
    records={p.parent.name:(p.parent,read(p)) for p in sorted(root.glob("fits/*/*/record.json"))}
    main=pd.read_csv(out/"factorial.csv")
    follow=pd.read_csv(out/"followup.csv")
    base=main[main.seed.isin((42,123,2026))]
    choices=read(root/"validation_choices.json")["recipes"]
    selected=[]
    for task in choices:
        for model,option in choices[task].items():
            if model=="reference":
                continue
            mask=(base.dataset==task)&(base.architecture==model)
            for name,value in option["recipe"].items():
                mask &= base[name].astype(str)==str(value)
                if name=="esn_size":
                    mask=(base.dataset==task)&(base.architecture==model)&(base.esn_size==value)
            subgroup=base.loc[mask]
            assert len(subgroup)==3,(task,model,option)
            selected.append(subgroup)
    selected=pd.concat(selected)
    selected.to_csv(out/"selected.csv",index=False)
    available_leads=[f"{s}_rmse_{h}" for s in ("val","test") for h in (1,20,50,100)]
    follow.groupby(["dataset","architecture"])[available_leads].agg(["mean","std"]).to_csv(out/"source_units_at_leads.csv")
    if old_table:
        compare_old(base,old_table).to_csv(out/"archived_regression.csv",index=False)
    weak=main[(main.dataset=="electricity")&(main.architecture=="LSTM")]
    clips=main[main.architecture.isin(("RNN","LSTM","GRU"))]
    clips.groupby(["dataset","architecture","clip"])[["clipping_fraction","gradient_norm_mean","gradient_norm_p95"]].agg(["mean","median","min","max"]).to_csv(out/"clipping.csv")
    rows=[]
    for _,r in weak.iterrows():
        folder,_=records[r.fit_id]
        with np.load(folder/"validation.npz",allow_pickle=False) as z:
            std_pred=float(np.std(z["predictions"],dtype="d"))
            pred_target_std=float(np.std(z["targets"],dtype="d"))
        history=read(folder/"history.json")
        e.seed_all(int(r.seed))
        width=e.match_hidden_sizes(64)["LSTM"]
        initial=e.ForecastNet("LSTM",width).state_dict()
        selected_weights=torch.load(folder/"weights.pt",weights_only=True,map_location="cpu")
        initial_norm=float(torch.sqrt(sum(t.double().square().sum() for t in initial.values())).item())
        update=float(torch.sqrt(sum((selected_weights[k].double()-t.double()).square().sum()
                                    for k,t in initial.items())).item())
        rows.append(dict(fit_id=r.fit_id,seed=r.seed,validation_nrmse=r.val_rmse_rollout_norm,
                         validation_prediction_sd=std_pred,validation_target_sd=pred_target_std,
                         selected_epoch=r.best_epoch,parameter_displacement_l2=update,
                         initial_parameter_l2=initial_norm,
                         mean_preclip_norm=r.gradient_norm_mean,updates=r.optimizer_updates,
                         first_epoch_loss=history[0]["mean_train_loss"],final_epoch_loss=history[-1]["mean_train_loss"]))
    pd.DataFrame(rows).to_csv(out/"electricity_lstm_validation.csv",index=False)
    plot_example(pd.read_csv(out/"example_forecasts.csv"),root,out)
    plot_training(selected,{k:v[0] for k,v in records.items()},out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--archived-table",type=Path)
    cfg=p.parse_args()
    supplement(cfg.run,cfg.output,cfg.archived_table)
