"""Reproducible, independently tuned polynomial NVAR / NG-RC-inspired baseline.
Scientific reference: Gauthier et al., Nature Communications 12:5564 (2021),
https://www.nature.com/articles/s41467-021-25801-2
This is a compact, transparent independent implementation, NOT official author code.
No claim of SOTA or prospectively unseen test data is made. 
Uses original 100-context/100-horizon windows and train-only normalization.
AI-assisted implementation, for user audit.
"""
from pathlib import Path
import json, time
import numpy as np, pandas as pd
from itertools import product
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

HERE=Path(__file__).resolve().parent
# OpenAI ChatGPT: use released data and a separate output folder to preserve archived results.
DATA=HERE.parent/'evidence/original/run/data'
OUT=HERE/'recomputed_nvar'
H=C=100
LAGSETS=[(0,1,2,3,4), (0,1,2,4,8,16), (0,1,3,6,12,24), (0,1,12,24,48,72), (0,1,2,7,17,34)]
CONFIGS=[{'lags':list(lags),'degree':deg,'alpha':alpha,'candidate':i+1} for i,(lags,deg,alpha) in enumerate(product(LAGSETS,[2,3],[1e-4,1e-2]))]
assert len(CONFIGS)==20

def prepare(z, split):
    z=np.asarray(z,dtype=np.float64)
    boundaries=[0,int(.7*len(z)),int(.85*len(z)),len(z)]
    a,b={'train':(boundaries[0],boundaries[1]),'val':(boundaries[1],boundaries[2]),'test':(boundaries[2],boundaries[3])}[split]
    stride=25 if split=='train' else 100
    origins=np.arange(a,b-(C+H)+1,stride,dtype=int)
    cap=512 if split=='train' else 48
    if len(origins)>cap: origins=origins[np.linspace(0,len(origins)-1,cap,dtype=int)]
    return origins

def design(t, lags):
    # Rows are indexed by present time t. Predict next time t+1.
    idx=np.arange(max(lags),len(t)-1)
    X=np.column_stack([t[idx-l] for l in lags])
    return X,t[idx+1]

def fit(ztrain,cfg):
    X,y=design(ztrain,cfg['lags'])
    transform=PolynomialFeatures(degree=cfg['degree'],include_bias=False)
    M=transform.fit_transform(X)
    model=Ridge(alpha=cfg['alpha'],fit_intercept=True,solver='cholesky')
    model.fit(M,y)
    return transform,model

def predict(context, transform,model,lags):
    hist=list(np.asarray(context,dtype=float))
    preds=np.empty(H,dtype=float)
    for k in range(H):
        x=np.array([[hist[-1-l] for l in lags]])
        p=float(model.predict(transform.transform(x))[0])
        if not np.isfinite(p) or abs(p)>1e7:
            # Keep catastrophic failures as a result; return +infinity score.
            preds[k:]=np.inf
            return preds
        hist.append(p);preds[k]=p
    return preds

def nrmse(pred,target):
    if not np.isfinite(pred).all():return float('inf')
    return float(np.sqrt(np.mean((pred-target)**2)))

def evaluate(z,origins,transform,model,lags):
    scores=[];predictions=[]
    for o in origins:
        prediction=predict(z[o:o+C],transform,model,lags)
        truth=z[o+C:o+C+H]
        scores.append(nrmse(prediction,truth));predictions.append(prediction)
    if not len(scores):raise RuntimeError('No forecast windows')
    return float(np.sqrt(np.mean(np.square(scores)))) if np.isfinite(scores).all() else float('inf'),predictions

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[];summary=[]
    for task in ['mg','electricity']:
        series=np.load(DATA/f'{task}.npy',allow_pickle=False).astype('float64')
        boundaries=[0,int(.7*len(series)),int(.85*len(series)),len(series)]
        mu=series[:boundaries[1]].mean();std=series[:boundaries[1]].std(ddof=0)
        z=(series-mu)/std
        train=z[:boundaries[1]]
        val_o=prepare(z,'val');test_o=prepare(z,'test')
        scored=[]
        for cfg in CONFIGS:
            tic=time.perf_counter()
            transform,model=fit(train,cfg)
            val,_=evaluate(z,val_o,transform,model,cfg['lags'])
            r={'dataset':task,**cfg,'validation_NRMSE':val,'fit_and_val_seconds':time.perf_counter()-tic,
                'candidate_model':'NG-RC inspired polynomial NVAR (independent reimplementation)'}
            records.append(r);scored.append(r)
        best=min(scored,key=lambda r:(r['validation_NRMSE'],r['candidate']))
        assert np.isfinite(best['validation_NRMSE']),f'All NVAR candidates unstable on {task}'
        trans,reg=fit(train,best)
        test,_=evaluate(z,test_o,trans,reg,best['lags'])
        out={**best,'test_NRMSE':test,'n_test_origins':len(test_o),'n_validation_origins':len(val_o),
             'train_only_normalization':True,'test_used_for_selection':False,'seeds':None,
             'note':'deterministic ridge baseline: repeated seeds have no statistical meaning'}
        summary.append(out)
        print('RESULT',task,'validation',round(best['validation_NRMSE'],5),'test',round(test,5),'config',best['candidate'],best['lags'])
    pd.DataFrame(records).to_csv(OUT/'nvar_20_candidate_validation_only.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'nvar_selected_evaluations.csv',index=False)
    with (OUT/'nvar_method.json').open('w') as f:json.dump({'paper':'Gauthier et al. (2021) NG-RC','reference':'https://doi.org/10.1038/s41467-021-25801-2', 'implementation':'independent simplified polynomial NVAR, not exact published hyperparameters', 'task_source':'exp_f43a73eb913a9d4c','selection':'validation-only, 20 per dataset','posthoc_test':True,'seeds':'not applicable: closed-form deterministic baseline'},f,indent=2)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--data',type=Path,default=DATA);a=p.parse_args();OUT=a.output;DATA=a.data
    if OUT.resolve() == (HERE/'nvar_results').resolve(): raise ValueError('Refusing to overwrite archived evidence')
    run()
