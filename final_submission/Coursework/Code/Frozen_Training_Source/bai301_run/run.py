# OpenAI Codex implementation of the queue and evidence store in RUN_PROTOCOL.md.
import argparse
from copy import deepcopy
import ctypes
from datetime import datetime, time as local_time, timedelta, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

# Required before importing torch or initializing CUDA.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

from . import engine as e

ROOT = Path(__file__).resolve().parents[1]
MG = "f909027843f4c6e996aa563e7bf6ab8114ad7d20bfbf9a82ba7021d68fc0c0da"
POWER = "0ba4c7c1a531d6ca5f1cce7579791245b620362b60b5187365c36ca0307aea19"
BASE = (42, 123, 2026)
EXTRA = (1701, 3255)
TASKS = ("mg", "electricity")
RECURRENT = ("RNN", "LSTM", "GRU")
CUT_NEW = local_time(20, 30)
CUT_FREEZE = local_time(22)
UAE = timezone(timedelta(hours=4))
DEVICE = "cuda:0"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def require_device():
    if not (torch.cuda.is_available() and "RTX 5070 Ti" in torch.cuda.get_device_name(DEVICE)):
        raise RuntimeError("The RTX 5070 Ti must be available to CUDA.")
    torch.use_deterministic_algorithms(True)
    e.seed_all(42, DEVICE)
    if torch.ones(2, device=DEVICE).sum().item() != 2:
        raise RuntimeError("GPU operation failed.")


def make_config(output, smoke, commit):
    cfg = deepcopy(e.FULL_CONFIG)
    cfg.update(OUTPUT_ROOT=str(output), CODE_COMMIT=commit, MG_SHA256=MG,
               ELECTRICITY_SHA256=POWER, ELECTRICITY_MD5=e.EXPECTED_MD5)
    if smoke:
        cfg.update(PRESET="smoke", CONTEXT=30, HORIZON=6, EPOCHS=2, TUNE_EPOCHS=2,
                   BATCH_SIZE=4, MAX_TRAIN_ORIGINS=8, MAX_EVAL_ORIGINS=4,
                   TUNE_TRAIN_ORIGINS=4, TUNE_EVAL_ORIGINS=3, ESN_TUNE_EVAL_ORIGINS=3,
                   ESN_FIT_STATES=120, ESN_WASHOUT=20)
    return cfg


def data_check(cfg, electricity_archive):
    run = e.run_directory(cfg)
    d = run / "data"
    d.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("mg.npy")
    if sha(source) != MG:
        raise RuntimeError("Archived MG reference hash mismatch.")
    mg = np.load(source, allow_pickle=False)
    staged_mg = d/"mg.npy"
    if not staged_mg.exists():
        staged_mg.write_bytes(source.read_bytes())
    if sha(staged_mg) != MG:
        raise RuntimeError("Staged MG hash mismatch.")
    if electricity_archive is None:
        electricity_archive = d / "electricity_hourly_dataset.zip"
        if not electricity_archive.exists():
            e.download_electricity_zip(electricity_archive)
    if e.file_md5(electricity_archive) != e.EXPECTED_MD5:
        raise RuntimeError("Electricity source archive MD5 mismatch.")
    old = d/"data_audit.json"
    if old.exists() and (d/"electricity.npy").exists():
        if sha(d/"electricity.npy") != POWER:
            raise RuntimeError("Staged electricity hash mismatch.")
        return read(old)
    rebuilt = e.generate_mackey_glass(cfg["MG_N"], cfg["MG_TRANSIENT"], cfg["MG_DT"], cfg["MG_DELAY"])
    np.save(d / "mg_regenerated.npy", rebuilt, allow_pickle=False)
    full = e.FULL_CONFIG
    audit = {
        "mg": {"archive_sha256": MG, "regenerated_sha256": sha(d/"mg_regenerated.npy"),
               "array_equal": bool(np.array_equal(mg, rebuilt)),
               "different_elements": int(np.count_nonzero(mg != rebuilt)),
               "max_abs_difference": float(np.max(np.abs(mg.astype("d") - rebuilt.astype("d")))),
               "baseline_archive": {s: e.persistence(e.SeriesWindows(mg, full, s, 48, True))
                                    for s in ("val", "test")},
               "baseline_regenerated": {s: e.persistence(e.SeriesWindows(rebuilt, full, s, 48, True))
                                        for s in ("val", "test")}},
    }
    records = e.parse_tsf_records(e.extract_tsf_text(electricity_archive))
    electricity, meta = e.aggregate_electricity(records)
    np.save(d/"electricity.npy", electricity, allow_pickle=False)
    if sha(d/"electricity.npy") != POWER:
        raise RuntimeError("Rebuilt electricity aggregate hash mismatch.")
    audit["electricity"] = dict(meta, source_md5=e.EXPECTED_MD5, aggregate_sha256=POWER,
        explicit_zeros=sum(int(np.count_nonzero(x[1] == 0)) for x in records),
        missing=sum(int(np.count_nonzero(np.isnan(x[1]))) for x in records))
    audit["splits"] = {}
    for task,data in (("mg", mg), ("electricity", electricity)):
        audit["splits"][task] = {}
        for split in ("train", "val", "test"):
            cap = cfg["MAX_TRAIN_ORIGINS"] if split == "train" else cfg["MAX_EVAL_ORIGINS"]
            windows = e.SeriesWindows(data,cfg,split,cap,split!="train")
            block = data[windows.a:windows.b].astype("d")
            audit["splits"][task][split] = dict(a=windows.a,b=windows.b,n=len(block),
                mean=float(block.mean()),sd=float(block.std()),minimum=float(block.min()),
                maximum=float(block.max()),origins=len(windows.origins),
                eligible_origins=len(e.SeriesWindows(data,cfg,split,None,split!="train").origins))
    e.save_json(old, audit)
    return audit


def check_mechanics(cfg):
    print(e.self_tests(DEVICE), flush=True)
    assert e.match_hidden_sizes(64) == {"RNN":64,"LSTM":31,"GRU":36}
    assert [e.params(e.ForecastNet(a,h)) for a,h in zip(RECURRENT,(64,31,36))] == [4353,4248,4249]
    assert [e.get_teacher_prob("scheduled", n,30) for n in range(30)] == [1-n/29 for n in range(30)]
    for task in TASKS:
        tr, va, te = e.windows_for(cfg,task)
        assert tr.b == va.a and va.b == te.a
        for w in (tr,va,te):
            assert w.mean == tr.mean and w.std == tr.std
            assert w.origins[0] >= w.a and w.origins[-1]+w.C+w.H <= w.b
            ctx,y=next(w.batches(2))
            first=w.origins[0]
            np.testing.assert_array_equal(ctx[0,:,0],w.scaled[first:first+w.C])
            np.testing.assert_array_equal(y[0,:,0],w.scaled[first+w.C:first+w.C+w.H])
    x=torch.as_tensor(ctx,device=DEVICE)
    n=e.ForecastNet("GRU",36).to(DEVICE).eval()
    with torch.no_grad():
        free,_=n(x,torch.as_tensor(y,device=DEVICE),"never")
        changed,_=n(x,torch.as_tensor(y+10000,device=DEVICE),"never")
        torch.testing.assert_close(free,changed,rtol=0,atol=0)
        torch.testing.assert_close(free,e.pred_rollout(n,x,y.shape[1]),rtol=0,atol=0)
        reservoir=e.EchoState(32,42, e.FULL_CONFIG['ESN_CANDIDATES'][1],{**cfg,'ESN_DENSITY':.15},DEVICE)
        reservoir.beta=torch.arange(34,device=DEVICE,dtype=torch.float64)/34
        state=torch.zeros(32,2,device=DEVICE,dtype=torch.float64)
        for v in x[:,:,0].to(torch.float64).T:
            state=reservoir.step(v,state)
        first=reservoir.beta[0]+reservoir.beta[1]*x[:,-1,0]+reservoir.beta[2:]@state
        torch.testing.assert_close(reservoir.predict(x,3)[:,0],first)
        torch.testing.assert_close(reservoir.predict(x,3),reservoir.predict(x,3),rtol=0,atol=0)
    # A direct forward pass receives only the context; assert RevIN statistics and final inversion.
    patch=e.PatchTST(x.shape[1],y.shape[1],16,32).to(DEVICE).eval()
    with torch.no_grad():
        a=patch(x[:,:,0])
        b=patch(x[:,:,0]+5)
    torch.testing.assert_close(b,a+5,rtol=1e-5,atol=1e-5)
    # High-error batch with clipping: post-step gradient remains at or below the strict cap.
    n.train()
    optimizer=torch.optim.SGD(n.parameters(),lr=.001)
    _,pre=e.tbptt_batch(n,x,torch.full_like(torch.as_tensor(y,device=DEVICE),1000.0),
                        optimizer,2,True,"never",0.0,DEVICE)
    post=torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in n.parameters()])).item()
    assert pre > 1 and post <= 1.000001
    print("PASS: aligned, chronological windows; seed schedule; free rollout; ESN readout; RevIN shift; clipping",flush=True)


def capture_environment(root):
    outputs = root/"environment"
    outputs.mkdir(exist_ok=True)
    for name,cmd in (("pip-freeze.txt",[sys.executable,"-m","pip","freeze","--all"]),
                     ("nvidia-smi.txt",["nvidia-smi"])):
        target=outputs/name
        if not target.exists():
            target.write_text(subprocess.check_output(cmd,text=True),encoding="utf-8")
    info=outputs/"runtime.json"
    if not info.exists():
        e.save_json(info, {"python":platform.python_version(),"os":platform.platform(),
            "torch":torch.__version__,"cuda_runtime":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(DEVICE),"cudnn":torch.backends.cudnn.version(),
            "cudnn_deterministic":torch.backends.cudnn.deterministic,
            "cudnn_benchmark":torch.backends.cudnn.benchmark,
            "cublas_workspace":os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "strict_torch_determinism":torch.are_deterministic_algorithms_enabled(),
            "n_hits_exception":"warn_only during N-HiTS fits; CUDA linear-interpolation backward lacks a deterministic implementation",
            "captured_uae":datetime.now(UAE).isoformat()})


def evaluate(cfg, group, spec, hyper, tuning=False):
    signature=dict(run_commit=cfg["CODE_COMMIT"], data=[MG,POWER], config_id=e.run_directory(cfg).name,
                   group=group, spec=spec, hyper=hyper, tuning=tuning)
    item=e.run_directory(cfg)/"fits"/group/e.digest(signature)
    completed=item/"record.json"
    if completed.exists():
        record=read(completed)
        if record["identity"] != signature or not all(sha(item/name)==h for name,h in record["files"].items()):
            raise RuntimeError(f"Corrupt or stale fit cache {item.name}")
        return record
    if cfg["PRESET"]=="full" and datetime.now(UAE).time() >= CUT_NEW:
        raise RuntimeError("Reached the cutoff for starting fits. Existing outputs were retained.")
    if item.exists():
        item.replace(item.with_name(item.name+".interrupted-"+str(time.time_ns())))
    item.mkdir(parents=True)
    model=spec["architecture"]
    started=time.perf_counter()
    try:
        if model in RECURRENT:
            result,_=e.train_neural(cfg,spec,DEVICE,tuning,hyper,item)
        elif model=="ESN":
            result,_=e.train_esn(cfg,spec,DEVICE,tuning,hyper,item)
        else:
            if model=="N-HiTS":
                torch.use_deterministic_algorithms(True,warn_only=True)
            try:
                result=e.train_direct(cfg,spec["dataset"],model,hyper,spec["seed"],DEVICE,tuning,item)
            finally:
                torch.use_deterministic_algorithms(True)
        required={"weights.pt","history.json","validation.npz"} | (set() if tuning else {"test.npz"})
        if not all((item/p).is_file() for p in required):
            raise RuntimeError("Fit returned without all mandatory files.")
    except (RuntimeError, ValueError, FloatingPointError) as err:
        result=dict(spec,status="failed",error=str(err),traceback=traceback.format_exc())
    result.update(identity=signature, elapsed_wall_s=time.perf_counter()-started, fit_id=item.name,
                  completed_uae=datetime.now(UAE).isoformat(),
                  files={p.name:sha(p) for p in item.iterdir() if p.is_file()})
    e.save_json(completed,result)
    count=COUNTS.get(group,0)+1
    COUNTS[group]=count
    print(f"{group} #{count} {spec['dataset']} {model} seed={spec['seed']} {result['status']} {result['elapsed_wall_s']:.2f}s"
          + (f" {result['error']}" if result["status"]=="failed" else ""),flush=True)
    return result


COUNTS={}


def tuned(cfg, task, model, smoke):
    if model in RECURRENT:
        options=cfg["LR_CANDIDATES"]
        spec=dict(dataset=task,architecture=model,seed=42,tbptt=50,clip=True,forcing="always")
    elif model=="ESN":
        options=cfg["ESN_CANDIDATES"]
        spec=dict(dataset=task,architecture=model,seed=42,esn_size=200)
    else:
        options=e.GRIDS[model]
        spec=dict(dataset=task,architecture=model,seed=42)
    if smoke:
        options=options[:1]
    records=[evaluate(cfg,"tuning",spec,option,True) for option in options]
    eligible=[row for row in records if row["status"]=="ok"]
    if not eligible:
        raise RuntimeError(f"No successful validation trials for {task}/{model}")
    return min(eligible,key=lambda row:row["val_rmse_rollout_norm"])["identity"]["hyper"]


def settings(model, smoke):
    if model=="ESN":
        return [dict(esn_size=n) for n in ((200,) if smoke else (200,500,1000))]
    if smoke:
        return [dict(tbptt=20,clip=True,forcing="scheduled")]
    spans=(20,50,"full")
    return [dict(tbptt=k,clip=c,forcing=f) for k,c,f in
            itertools.product(spans,(False,True),("always","never","scheduled"))]


def factorial(cfg, group, seeds, hyper, smoke):
    for seed, task, model in itertools.product(seeds,TASKS,(*RECURRENT,"ESN")):
        for recipe in settings(model, smoke):
            spec=dict(recipe,dataset=task,architecture=model,seed=seed)
            yield evaluate(cfg,group,spec,hyper[task][model])


def selections(base, seeds):
    lookup={}
    for task,model in itertools.product(TASKS,(*RECURRENT,"ESN")):
        groups={}
        for row in base:
            if row["dataset"]==task and row["architecture"]==model and row["status"]=="ok":
                spec={k:v for k,v in row["identity"]["spec"].items() if k not in ("dataset","architecture","seed")}
                groups.setdefault(tuple(spec.values()),(spec,[]))[1].append(row["val_rmse_rollout_norm"])
        qualified=[(float(np.mean(scores)),recipe) for recipe,scores in groups.values() if len(scores)==len(seeds)]
        if not qualified:
            raise RuntimeError(f"Missing eligible configurations for {task}/{model}")
        mean,recipe=min(qualified,key=lambda entry: entry[0])
        lookup.setdefault(task,{})[model]=dict(recipe=recipe,validation_mean=mean)
    for task,models in lookup.items():
        models["reference"]=min(sorted(models),key=lambda m:models[m]["validation_mean"])
    return lookup


def queue(cfg, stop_after):
    root=e.run_directory(cfg)
    smoke=cfg["PRESET"]=="smoke"
    seeds=(42,) if smoke else BASE
    hyper={d:{m:tuned(cfg,d,m,smoke) for m in (*RECURRENT,"ESN")} for d in TASKS}
    base=list(factorial(cfg,"factorial-base",seeds,hyper,smoke))
    selected=selections(base,seeds)
    e.save_json(root/"validation_choices.json",dict(recipes=selected,tuning=hyper))
    print(f"BASE COMPLETE: {len(base)} attempts, {sum(r['status']=='ok' for r in base)} successful",flush=True)
    if stop_after=="base":
        return
    for task in TASKS:
        for model in e.GRIDS:
            hyper[task][model]=tuned(cfg,task,model,smoke)
    e.save_json(root/"tuning_choices.json",hyper)
    followup=[]
    for task,model,seed in itertools.product(TASKS,(*RECURRENT,"ESN",*e.GRIDS),seeds if smoke else BASE+EXTRA):
        spec=dict(dataset=task,architecture=model,seed=seed)
        if model in selected[task]:
            spec.update(selected[task][model]["recipe"])
        followup.append(evaluate(cfg,"followup",spec,hyper[task][model]))
    print(f"FOLLOW-UP COMPLETE: {len(followup)} attempts, {sum(r['status']=='ok' for r in followup)} successful",flush=True)
    if smoke:
        repeats={}
        for model in (*RECURRENT,"ESN",*e.GRIDS):
            original=next(r for r in followup if r["dataset"]=="mg" and r["architecture"]==model)
            if original["status"]!="ok":
                raise RuntimeError(f"Smoke fit failed for {model}")
            rerun=evaluate(cfg,"repeat-check",original["identity"]["spec"],hyper["mg"][model])
            a=root/"fits/followup"/original["fit_id"]
            b=root/"fits/repeat-check"/rerun["fit_id"]
            repeats[model]={}
            for split in ("validation","test"):
                with np.load(a/(split+".npz")) as first, np.load(b/(split+".npz")) as second:
                    x,y=first["predictions"],second["predictions"]
                    np.testing.assert_allclose(x,y,rtol=1e-6,atol=1e-6)
                    repeats[model][split]=float(np.abs(x-y).max())
        e.save_json(root/"repeatability.json",repeats)
    elif stop_after=="extension":
        extension=list(factorial(cfg,"factorial-extension",EXTRA,hyper,False))
        print(f"EXTENSION COMPLETE: {len(extension)} attempts, {sum(r['status']=='ok' for r in extension)} successful",flush=True)


def run(output, electricity_archive, smoke, stop_after):
    require_device()
    if git("status","--porcelain","--","bai301_run","RUN_PROTOCOL.md"):
        raise RuntimeError("Commit the run source and protocol before execution.")
    cfg=make_config(output,smoke,git("rev-parse","HEAD"))
    root=e.run_directory(cfg)
    root.mkdir(parents=True,exist_ok=True)
    e.save_json(root/"config.json",{k:v for k,v in cfg.items() if k!="OUTPUT_ROOT"})
    capture_environment(root)
    audit=data_check(cfg,electricity_archive)
    print("Data identity verified. MG rebuilt byte match:",audit["mg"]["array_equal"],flush=True)
    check_mechanics(cfg)
    queue(cfg,stop_after)
    return root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--electricity-archive",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--stop-after",choices=("base","followup","extension"),default="extension")
    args=parser.parse_args()
    if os.name=="nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        return run(args.output,args.electricity_archive,args.smoke,args.stop_after)
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=="__main__":
    main()

