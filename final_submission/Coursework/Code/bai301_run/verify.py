# OpenAI Codex independent final evidence checks.
import argparse
from datetime import datetime, time
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .run import BASE, EXTRA, MG, POWER, RECURRENT, TASKS, settings
from .engine import digest


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def spec_key(spec):
    return json.dumps(spec,sort_keys=True,separators=(",",":"))


def audit(root, freeze=time(21,15)):
    root=Path(root)
    config=read(root/"config.json")
    assert config["PRESET"]=="full"
    assert sha(root/"data/mg.npy")==MG and sha(root/"data/electricity.npy")==POWER
    data={d:np.load(root/"data"/(d+".npy"),allow_pickle=False).astype("float32") for d in TASKS}
    expected={}
    for group,seeds in (("factorial-base",BASE),("factorial-extension",EXTRA)):
        expected[group]={spec_key(dict(recipe,dataset=d,architecture=m,seed=s))
                         for d,m,s in itertools.product(TASKS,(*RECURRENT,"ESN"),seeds)
                         for recipe in settings(m,False)}
    choices=read(root/"validation_choices.json")["recipes"]
    expected["followup"]={spec_key(dict(choices[d].get(m,{}).get("recipe",{}),dataset=d,architecture=m,seed=s))
                          for d,m,s in itertools.product(TASKS,(*RECURRENT,"ESN","N-HiTS","PatchTST"),BASE+EXTRA)}
    seen={g:set() for g in expected}
    counts={}
    fields_checked=0
    largest=0.
    largest_relative=0.
    complete_extension_cut=True
    for path in sorted(root.glob("fits/*/*/record.json")):
        r=read(path)
        ident=r["identity"]
        group=ident["group"]
        spec=ident["spec"]
        status=r["status"]
        counts.setdefault(group,{}).setdefault(status,0)
        counts[group][status]+=1
        assert ident["run_commit"]==config["CODE_COMMIT"] and ident["config_id"]==root.name
        assert ident["data"]==[MG,POWER] and path.parent.parent.name==group
        assert r["fit_id"]==path.parent.name==digest(ident)
        for name,hash_value in r["files"].items():
            assert sha(path.parent/name)==hash_value, path / name
        if group in expected:
            key=spec_key(spec)
            assert key in expected[group] and key not in seen[group]
            seen[group].add(key)
            if group=="factorial-extension":
                complete_extension_cut &= datetime.fromisoformat(r["completed_uae"]).time()<=freeze
        if status!="ok":
            continue
        test_inspected="test.npz" in r["files"]
        assert test_inspected != ident["tuning"]
        assert {"validation.npz","history.json","weights.pt"} <= set(r["files"])
        ts=data[r["dataset"]]
        t_end,v_end=int(.7*len(ts)),int(.85*len(ts))
        series_train=ts[:t_end].astype("d")
        mean=np.mean(series_train)
        std=np.sqrt(np.mean((series_train-mean)**2))
        norm=(ts-mean.item())/std.item()
        for file,prefix,a,b in (("validation.npz","val_",t_end,v_end),("test.npz","test_",v_end,len(ts))):
            if file not in r["files"]:
                continue
            with np.load(path.parent/file,allow_pickle=False) as z:
                py,y=z["predictions"],z["targets"]
                origins=z["origins"]
                assert py.shape==y.shape==(len(origins),config["HORIZON"])
                assert len(np.unique(origins))==len(origins) and np.all(np.diff(origins)>0)
                assert origins.min()>=a and origins.max()+config["CONTEXT"]+config["HORIZON"]<=b
                assert math.isclose(std,float(z["train_std"]),rel_tol=2e-14)
                assert math.isclose(mean,float(z["train_mean"]),rel_tol=2e-14)
                targets=norm[origins[:,None]+config["CONTEXT"]+np.arange(config["HORIZON"])]
                np.testing.assert_allclose(y,targets,rtol=1e-6,atol=1e-7,err_msg=str(path))
                err=py.astype("d")-y.astype("d")
                pooled=float(np.linalg.norm(err)/math.sqrt(err.size))
                metric={"rmse_rollout_norm":pooled,"rmse_rollout":pooled*std,
                        "mae":float(np.sum(np.abs(err))/err.size*std),
                        "signed_error":float(np.sum(err)/err.size*std)}
                for lead in (1,20,50,100):
                    metric[f"rmse_{lead}"]=float(np.linalg.norm(err[:,lead-1])/math.sqrt(err.shape[0])*std)
                for name,value in metric.items():
                    assert math.isclose(value,r[prefix+name],rel_tol=1e-10,abs_tol=1e-9),(path,name)
                    largest=max(largest,abs(value-r[prefix+name]))
                    if abs(value)>1e-9:
                        largest_relative=max(largest_relative,abs(value-r[prefix+name])/abs(value))
                    fields_checked+=1
    for group in ("factorial-base","followup"):
        assert expected[group]==seen[group], (group,len(seen[group]))
        assert counts[group].get("ok")==len(expected[group])
    assert counts["tuning"].get("ok",0)+counts["tuning"].get("failed",0)==60
    extension=seen["factorial-extension"]==expected["factorial-extension"] and counts.get("factorial-extension",{}).get("ok")==228 and complete_extension_cut
    return dict(run_code_commit=config["CODE_COMMIT"],run_id=root.name,counts=counts,
                metrics_recomputed=fields_checked,max_absolute_difference=largest,
                max_relative_difference_nonzero=largest_relative,
                metric_comparison_tolerances={"rtol":1e-10,"atol":1e-9},
                reported_factorial_seeds=list(BASE+EXTRA if extension else BASE),
                freeze_uae=freeze.isoformat(),
                unity="All reportable records have the same run, configuration and data identities.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--freeze",type=time.fromisoformat,default=time(21,15))
    args=p.parse_args()
    report=audit(args.run,args.freeze)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
