"""Post-hoc direct interaction contrasts; fixed cached fits, not new experiments.
Usage: python scripts/feedback_contrasts.py .  (or an archived supplement ZIP)
"""
from pathlib import Path
import sys, zipfile, json, io
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# OpenAI ChatGPT: directory reader preserves the original ZIP-reader interface.
class DirectoryReader:
    def __init__(self, path):
        self.path = Path(path)
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def namelist(self):
        return sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file())
    def read(self, name):
        return (self.path / name).read_bytes()

def run(archive, out):
    seeds=[42,123,2026,1701,3255]
    arch=["RNN","LSTM","GRU"]
    policies=["always","scheduled","never"]
    groups={}
    alignment={}
    with (DirectoryReader(archive) if Path(archive).is_dir() else zipfile.ZipFile(archive)) as z:
        for path in z.namelist():
            if "/fits/factorial" not in path or not path.endswith("/record.json"):
                continue
            r=json.loads(z.read(path))
            if r["architecture"] not in arch: continue
            k=(r["dataset"],r["architecture"],int(r["seed"]),r["forcing"],str(r["tbptt"]),bool(r["clip"]))
            assert k not in groups, k
            with np.load(io.BytesIO(z.read(path.replace("record.json","test.npz")))) as a:
                p=a["predictions"].astype("float64")
                y=a["targets"].astype("float64")
                orig=a["origins"]
                key=r["dataset"]
                if key in alignment:
                    assert np.array_equal(orig,alignment[key][0]) and np.array_equal(y,alignment[key][1])
                else: alignment[key]=(orig.copy(),y.copy())
                mse=((p-y)**2).mean(axis=1)
                assert np.isclose(np.sqrt(mse.mean()),r["test_rmse_rollout_norm"],rtol=2e-6,atol=1e-8)
                groups[k]=mse
    assert len(groups)==540
    rng=np.random.default_rng(20261130)
    rows=[]
    for ds in ["mg","electricity"]:
        # [architecture, seed, policy, recipe, origin]
        a=np.stack([np.stack([np.stack([np.stack([groups[(ds,m,seed,f,span,c)] for span in ["20","50","full"] for c in [False,True]]) for f in policies]) for seed in seeds]) for m in arch])
        n=a.shape[-1]
        point=np.sqrt(a.mean(-1)).mean(-1) # arch x seed x policy; equal weighting over 6 recipes
        dif=point[:,:,1:]-point[:,:,:1]
        boot={}
        for b in [1,4,8]:
            draws=2000
            ix=(rng.integers(0,n,(draws,int(np.ceil(n/b)),1))+np.arange(b))%n
            ix=ix.reshape(draws,-1)[:,:n]
            w=np.stack([np.bincount(row,minlength=n)/n for row in ix])
            vals=np.sqrt(a@w.T).mean(axis=3) # arch x seed x policy x bootstrap
            boot[b]=(vals[:,:,1:,:]-vals[:,:,:1,:]).mean(axis=1)
        for i,j in [(1,0),(1,2),(2,0)]:
            for q,f in enumerate(policies[1:]):
                x=dif[i,:,q]-dif[j,:,q]
                est=x.mean(); hw=t.ppf(.975,4)*x.std(ddof=1)/np.sqrt(5)
                row=dict(task=ds,contrast=arch[i]+" minus "+arch[j],policy=f,estimate=est,seed_lo=est-hw,seed_hi=est+hw,n_origins=n)
                for b,v in boot.items():
                    lo,hi=np.quantile(v[i,q]-v[j,q],[.025,.975])
                    row.update({f"block{b}_lo":lo,f"block{b}_hi":hi})
                rows.append(row)
    d=pd.DataFrame(rows)
    (out/"data").mkdir(parents=True,exist_ok=True)
    (out/"figures").mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"data/feedback_contrasts.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(8.2,3.65),sharey=True)
    for ax,ds,title in zip(axs,["mg","electricity"],["Mackey–Glass","Electricity"]):
        g=d[d.task==ds].reset_index(drop=True)
        for i,r in g.iterrows():
            ax.plot([r.block4_lo,r.block4_hi],[i+.12,i+.12],color="#117b80",lw=2)
            ax.plot([r.seed_lo,r.seed_hi],[i-.12,i-.12],color="#424242",lw=1.6)
            ax.scatter(r.estimate,i-.12,color="#424242",s=18,zorder=3)
        ax.axvline(0,color=".6",ls="--",lw=1)
        ax.set_yticks(range(len(g)),[v.replace(" minus "," − ")+" / "+("scheduled" if f=="scheduled" else "self-fed") for v,f in zip(g.contrast,g.policy)],fontsize=8)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel("Difference in feedback effects (NRMSE)",fontsize=8)
        ax.grid(axis="x",alpha=.18)
    axs[0].invert_yaxis()
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],color="#424242",marker="o",label="Seed t interval"),Line2D([0],[0],color="#117b80",label="Origin block interval (4)")],loc="lower center",ncol=2,frameon=False,fontsize=8)
    fig.tight_layout(rect=[0,.09,1,1])
    fig.savefig(out/"figures/feedback_contrasts.pdf",bbox_inches="tight")
    return d
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", default=".")
    parser.add_argument("--output", type=Path, default=Path("reproduced_contrasts"))
    args=parser.parse_args()
    print(run(args.archive,args.output).to_string(index=False))
