# From cells 2–14 of the supplied RTX notebook (SHA-256 e0d937a556a7…).


# Original source includes OpenAI ChatGPT/Codex assistance. Changes marked in CHANGE_LOG.md.


# Direct models: Challu et al. (N-HiTS) and Nie et al. (PatchTST), compact univariate variants.


import contextlib
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import time
from urllib.request import Request, urlopen
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import eigs, ArpackNoConvergence
import torch
from torch import nn
from torch.nn import functional as F


FULL_CONFIG = {'PRESET': 'full',
 'CONTEXT': 100,
 'HORIZON': 100,
 'MODEL_BACKEND': 'cuda_all_models',
 'DATASETS': ['mg', 'electricity'],
 'EPOCHS': 30,
 'BATCH_SIZE': 64,
 'RNN_HIDDEN': 64,
 'TRAIN_STRIDE': 25,
 'EVAL_STRIDE': 100,
 'MAX_TRAIN_ORIGINS': 512,
 'MAX_EVAL_ORIGINS': 48,
 'VALIDATE_EVERY': 10,
 'MG_N': 50000,
 'MG_TRANSIENT': 2000,
 'MG_DT': 0.1,
 'MG_DELAY': 17.0,
 'LR_CANDIDATES': [0.0001, 0.0003, 0.001, 0.003, 0.01],
 'TUNE_EPOCHS': 3,
 'TUNE_TRAIN_ORIGINS': 128,
 'TUNE_EVAL_ORIGINS': 12,
 'ESN_FIT_STATES': 6000,
 'ESN_TUNE_EVAL_ORIGINS': 12,
 'ESN_WASHOUT': 100,
 'ESN_DENSITY': 0.01,
 'ESN_INPUT_SCALE': 0.5,
 'ESN_CANDIDATES': [{'rho': 0.7, 'leak': 0.3, 'ridge': 0.0001},
                    {'rho': 0.9, 'leak': 0.5, 'ridge': 0.0001},
                    {'rho': 0.9, 'leak': 0.8, 'ridge': 0.001},
                    {'rho': 1.05, 'leak': 0.3, 'ridge': 0.001},
                    {'rho': 0.7, 'leak': 0.8, 'ridge': 0.01}],
}


SEEDS = [42, 123, 2026]


DATA_URL = 'https://zenodo.org/records/4656140/files/electricity_hourly_dataset.zip?download=1'


EXPECTED_MD5 = '18096614662b02640d265ad2a6a416bd'


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(obj, f, indent=2, default=str, allow_nan=False)
    os.replace(tmp, path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(1<<20), b''): h.update(block)
    return h.hexdigest()


def seed_all(seed, device='cpu'):
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)


def run_directory(cfg):
    signature = {k:v for k,v in cfg.items() if k != 'OUTPUT_ROOT'}
    return Path(cfg['OUTPUT_ROOT']) / ('exp_' + digest(signature))


def gpu_sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)


def generate_mackey_glass(n=50000, transient=2000, dt=0.1, tau=17., beta=.2, gamma=.1, power=10, x0=1.2):



    stride=int(round(1/dt)); delay=int(round(tau/dt))
    assert abs(stride*dt-1)<1e-8 and abs(delay*dt-tau)<1e-8
    total=(n+transient)*stride
    states=np.full(total+delay+1, x0, dtype=np.float64)
    for i in range(delay, delay+total):
        old=states[i-delay]; now=states[i]
        states[i+1]=now+dt*(beta*old/(1+old**power)-gamma*now)
    return states[delay+1+transient*stride:delay+1+total:stride].astype('float32')[:n]


def download_electricity_zip(destination):
    request = Request(DATA_URL, headers={"User-Agent": "BAI301 research experiment (student educational project)"})
    partial = destination.with_suffix(".download")
    try:
        with urlopen(request, timeout=60) as response, partial.open("wb") as file:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                file.write(chunk)
        if file_md5(partial) != EXPECTED_MD5:
            raise ValueError("Unexpected version or incomplete Electricity Hourly archive.")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def extract_tsf_text(path):
    path=Path(path)
    if path.suffix.lower()=='.tsf': return path.read_text(encoding='utf-8-sig')
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.lower().endswith('.tsf'):
                return z.read(name).decode('utf-8-sig')
        for name in z.namelist():
            if name.lower().endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(z.read(name))) as sub:
                    for name2 in sub.namelist():
                        if name2.lower().endswith('.tsf'):
                            return sub.read(name2).decode('utf-8-sig')
    raise RuntimeError('Archive does not contain a .tsf file. Inspect its contents and source.')


def parse_tsf_records(text):
    records=[]; data_started=False
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith('#'): continue
        if line.lower()=='@data': data_started=True; continue
        if not data_started or line.startswith('@'): continue

        pieces=line.split(':')
        if len(pieces)<2: continue
        numbers=pieces[-1]
        vals=np.array([np.nan if x.strip() in ('?','') else float(x) for x in numbers.split(',')],dtype=np.float32)
        meta=pieces[:-1]
        stamp=None
        for item in meta:
            try:
                stamp=datetime.strptime(item.strip(),'%Y-%m-%d %H-%M-%S')
                break
            except ValueError: pass
        records.append((stamp, vals, meta[0] if meta else 'unknown'))
    if not records: raise RuntimeError('No time series found in the TSF file.')
    return records


def aggregate_electricity(records):

    starts=[r[0] for r in records]
    if all(s is not None for s in starts):
        start=min(starts)
        offsets=[int(round((s-start).total_seconds()/3600)) for s in starts]
        length=max(o+len(r[1]) for o,r in zip(offsets,records))
    else:
        if len({len(r[1]) for r in records}) != 1:
            raise ValueError('Cannot align unequal-length electricity series without timestamps.')
        if len({str(s) for s in starts}) != 1:
            raise ValueError('Some electricity start times are missing; cannot safely aggregate.')
        start=None; offsets=[0]*len(records); length=len(records[0][1])
    agg=np.zeros(length, dtype=np.float64)
    coverage=np.zeros(length,dtype=np.int32)
    for (stamp, vals, name),o in zip(records,offsets):


        cleaned=pd.Series(vals).ffill().fillna(0).to_numpy(dtype=np.float64)
        agg[o:o+len(vals)] += cleaned
        coverage[o:o+len(vals)] += 1
    if np.min(coverage)==0: raise RuntimeError('Aggregate series contains hours with no observed clients.')
    meta=dict(n_clients=len(records),hours=length,start_timestamp=str(start),
              client_coverage_min=int(coverage.min()),client_coverage_max=int(coverage.max()),
              client_coverage_changes=int(np.sum(np.diff(coverage)!=0)),
              missing_policy='Within client forward-fill, leading missing->0; not backfill')
    return agg.astype(np.float32),meta


class SeriesWindows:
    def __init__(self, values,cfg,split, max_origins=None,eval_mode=False):
        self.values=np.asarray(values, dtype=np.float32)
        n=len(self.values); boundaries=[0,int(n*.7),int(n*.85),n]
        a,b={'train':(boundaries[0],boundaries[1]),'val':(boundaries[1],boundaries[2]),
             'test':(boundaries[2],boundaries[3])}[split]
        self.a=a; self.b=b
        self.mean=float(np.mean(self.values[:boundaries[1]],dtype=np.float64))
        self.std=float(np.std(self.values[:boundaries[1]],dtype=np.float64))
        if self.std<=1e-9: raise ValueError('Near-zero training standard deviation')
        self.scaled=(self.values-self.mean)/self.std
        C,H=cfg['CONTEXT'],cfg['HORIZON']; stride=cfg['EVAL_STRIDE'] if eval_mode else cfg['TRAIN_STRIDE']

        self.origins=np.arange(a,b-(C+H)+1,max(1,stride),dtype=np.int64)
        if len(self.origins)==0: raise RuntimeError(f'{split}: insufficient observations for C={C}, H={H}')
        cap=max_origins
        if cap is not None and len(self.origins)>cap:
            idx=np.linspace(0,len(self.origins)-1,cap,dtype=np.int64)
            self.origins=self.origins[idx]
        self.C=C;self.H=H

    def batches(self,batch_size,seed=42,shuffle=False):
        origins=self.origins.copy()
        if shuffle: np.random.default_rng(seed).shuffle(origins)
        offsets=np.arange(self.C+self.H,dtype=np.int64)
        for i in range(0,len(origins),batch_size):
            indices=origins[i:i+batch_size,None]+offsets[None,:]
            block=torch.from_numpy(np.ascontiguousarray(self.scaled[indices]))
            yield block[:,:self.C].unsqueeze(-1), block[:,self.C:].unsqueeze(-1)


def windows_for(cfg,dataset):
    series=np.load(run_directory(cfg)/'data'/(dataset+'.npy'))
    tr=SeriesWindows(series,cfg,'train',cfg['MAX_TRAIN_ORIGINS'])
    va=SeriesWindows(series,cfg,'val',cfg['MAX_EVAL_ORIGINS'],eval_mode=True)
    te=SeriesWindows(series,cfg,'test',cfg['MAX_EVAL_ORIGINS'],eval_mode=True)
    return tr,va,te


class ForecastNet(nn.Module):
    def __init__(self,architecture,hidden_size):
        super().__init__(); layer={'RNN':nn.RNN,'LSTM':nn.LSTM,'GRU':nn.GRU}[architecture]
        self.architecture=architecture
        self.recurrent=layer(1,hidden_size,num_layers=1,batch_first=True)
        self.output_layer=nn.Linear(hidden_size,1)
        self.hidden_size=hidden_size
    def forward_inputs(self,inputs,state=None):
        hidden_seq, state=self.recurrent(inputs,state)
        return self.output_layer(hidden_seq[:,-1,:]),state
    def forward(self,context,targets=None,forcing='never',scheduled_prob=0.,rng=None):
        pred,state=self.forward_inputs(context)
        if targets is None:return pred,state
        predictions=[pred]; prev=pred
        for t in range(1,targets.shape[1]):
            if forcing=='always': feed=targets[:,t-1,:]
            elif forcing=='never': feed=prev
            else:
                mask=(torch.rand(prev.shape,device=prev.device,generator=rng)<scheduled_prob)
                feed=torch.where(mask,targets[:,t-1,:],prev)
            pred,state=self.forward_inputs(feed.unsqueeze(1),state)
            predictions.append(pred);prev=pred
        return torch.stack(predictions,dim=1),state


def params(model): return sum(x.numel() for x in model.parameters() if x.requires_grad)


def match_hidden_sizes(rnn_hidden):
    target=params(ForecastNet('RNN',rnn_hidden))
    options={'RNN':rnn_hidden}
    for arch in ('LSTM','GRU'):
        options[arch]=min(range(4,160),key=lambda h:abs(params(ForecastNet(arch,h))-target))
    return options


def detach_state(state):
    if state is None:return None
    return tuple(s.detach() for s in state) if isinstance(state,tuple) else state.detach()


def tbptt_batch(model,context,target,opt,chunk,clipping,forcing,teacher_probability,device,
                collect_grads=False):




    C=context.shape[1]; H=target.shape[1]
    total_steps=C+H-1
    chunk=total_steps if chunk=='full' else int(chunk)
    state=None; last_pred=None; total_loss=0.
    opt.zero_grad(set_to_none=True)
    for start in range(0,total_steps,chunk):
        end=min(start+chunk,total_steps)
        losses=[]

        no_losses=(end<C)
        with (torch.no_grad() if no_losses else contextlib.nullcontext()):
            t=start


            if t<C:
                stop=min(end,C)
                inputs=context[:,t:stop,:]
                last_pred,state=model.forward_inputs(inputs,state)
                if stop==C:
                    losses.append(torch.square(last_pred-target[:,0,:]).mean()/H)
                t=stop
            while t<end:


                prev_true=target[:,t-C,:]
                if forcing=='always': feed=prev_true
                elif forcing=='never': feed=last_pred
                elif forcing=='scheduled':
                    mask=(torch.rand(last_pred.shape,device=device)<teacher_probability)
                    feed=torch.where(mask,prev_true,last_pred)
                else: raise ValueError(forcing)
                last_pred,state=model.forward_inputs(feed.unsqueeze(1),state)
                losses.append(torch.square(last_pred-target[:,t-C+1,:]).mean()/H)
                t+=1
        if losses:
            subloss=torch.stack(losses).sum()
            if not torch.isfinite(subloss):raise FloatingPointError('non-finite loss in training')
            subloss.backward()
            total_loss += float(subloss.detach().cpu())
        state=detach_state(state)
        if last_pred is not None: last_pred=last_pred.detach()

    preclip=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf')).item())
    if not math.isfinite(preclip):raise FloatingPointError('non-finite gradient norm')
    if clipping:
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    opt.step()
    return total_loss,preclip


def pred_rollout(model,context,H):
    pred,state=model.forward_inputs(context)
    out=[pred]
    for _ in range(1,H):
        pred,state=model.forward_inputs(pred.unsqueeze(1),state)
        out.append(pred)
    return torch.stack(out,dim=1)


def get_teacher_prob(forcing,epoch,epochs):
    if forcing=='always':return 1.
    if forcing=='never':return 0.
    return max(0.,1.-epoch/max(1,epochs-1))


def forecast_leads(horizon):
    return tuple(sorted(set([lead for lead in (1, 20, 50, 100) if lead <= horizon] + [horizon])))


def device_fields(device):
    is_cuda = torch.device(device).type == "cuda"
    return {"compute_device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if is_cuda else None,
            "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated(device) / 2**20) if is_cuda else None}


def metrics_from_arrays(yhat, y, std):
    if not np.isfinite(yhat).all():raise FloatingPointError('non-finite forecast')
    delta=yhat.astype(np.float64)-y.astype(np.float64)
    H=delta.shape[1]
    r={'rmse_rollout':float(np.sqrt(np.mean(delta*delta))*std),
       'rmse_rollout_norm':float(np.sqrt(np.mean(delta*delta))),
       'mae':float(np.mean(np.abs(delta))*std),
       'signed_error':float(np.mean(delta)*std)}
    for h in forecast_leads(H):
        if h<=H:r[f'rmse_{h}']=float(np.sqrt(np.mean(delta[:,h-1]**2))*std)
    return r


# OpenAI Codex: compressed audit evidence, with values in scaled space.
def save_forecasts(path, forecast, target, windows):
    if path is None:
        return
    np.savez_compressed(path, predictions=forecast, targets=target,
                        origins=windows.origins, train_std=windows.std,
                        train_mean=windows.mean)


@torch.no_grad()
def eval_neural(model,ds,device,cfg,artifact=None):
    model.eval(); targets=[]; predictions=[]
    for context,target in ds.batches(cfg['BATCH_SIZE'],seed=0,shuffle=False):
        context=context.to(device); target=target.to(device)
        p=pred_rollout(model,context,ds.H)
        targets.append(target.squeeze(-1).cpu().numpy())
        predictions.append(p.squeeze(-1).cpu().numpy())
    predicted = np.concatenate(predictions)
    target = np.concatenate(targets)
    result = metrics_from_arrays(predicted, target, ds.std)
    save_forecasts(artifact, predicted, target, ds)
    return result


def persistence(ds):
    predictions=[];targets=[]
    for context,target in ds.batches(64):
        pred=context[:,-1:,0].numpy().repeat(ds.H,axis=1)
        predictions.append(pred);targets.append(target[:,:,0].numpy())
    return metrics_from_arrays(np.concatenate(predictions),np.concatenate(targets),ds.std)


@torch.no_grad()
def observed_feedback_metrics(model, windows, device, batch_size):
    forecasts, truths = [], []
    for context, target in windows.batches(batch_size):
        context, target = context.to(device), target.to(device)
        inputs = torch.cat((context, target[:, :-1]), dim=1)
        states, _ = model.recurrent(inputs)
        predictions = model.output_layer(states[:, context.shape[1] - 1:])
        forecasts.append(predictions.squeeze(-1).cpu().numpy())
        truths.append(target.squeeze(-1).cpu().numpy())
    return metrics_from_arrays(np.concatenate(forecasts), np.concatenate(truths), windows.std)


def train_neural(cfg,info,device,tuning=False,lr=None,output=None):
    seed_all(info['seed'],device)
    tr,va,te=windows_for(cfg,info['dataset'])
    if tuning:
        tr.origins=tr.origins[np.linspace(0,len(tr.origins)-1,min(len(tr.origins),cfg['TUNE_TRAIN_ORIGINS']),dtype=np.int64)]
        va.origins=va.origins[:cfg['TUNE_EVAL_ORIGINS']]
    hidden=match_hidden_sizes(cfg['RNN_HIDDEN'])[info['architecture']]
    model=ForecastNet(info['architecture'],hidden).to(device)
    lr=float(lr if lr is not None else 0.001)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    n_epochs=cfg['TUNE_EPOCHS'] if tuning else cfg['EPOCHS']
    every=n_epochs if tuning else cfg['VALIDATE_EVERY']
    grad_norms=[]; history=[]; best_val=float('inf');best_state=None;best_epoch=None
    training_seconds=0.; steady_epoch_times=[]; wall_start=time.perf_counter(); n_updates=0
    time_to_train_mse_0_1=None
    if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats(device)
    try:
        for ep in range(n_epochs):
            model.train(); epoch_losses=[]; this_norms=[]
            gpu_sync(device);start=time.perf_counter()
            for ctx,target in tr.batches(cfg['BATCH_SIZE'],seed=info['seed']+ep,shuffle=True):
                ctx,target=ctx.to(device),target.to(device)
                train_loss,gn=tbptt_batch(model,ctx,target,opt,info['tbptt'],info['clip'],
                                          info['forcing'],get_teacher_prob(info['forcing'],ep,n_epochs),device)
                epoch_losses.append(train_loss);this_norms.append(gn);n_updates+=1
            gpu_sync(device);epoch_seconds=time.perf_counter()-start
            training_seconds+=epoch_seconds
            if ep>0: steady_epoch_times.append(epoch_seconds)
            grad_norms.extend(this_norms)
            rec={'epoch':ep+1,'train_epoch_seconds':float(epoch_seconds),
                 'mean_train_loss':float(np.mean(epoch_losses)),
                 'grad_norm_mean_preclip':float(np.mean(this_norms)),
                 'grad_norms_preclip':this_norms,
                 'optimizer_updates_so_far':n_updates}
            if ((ep+1)%every==0) or ep==0 or ep+1==n_epochs:
                val=eval_neural(model,va,device,cfg)
                rec['val_rmse_rollout_norm']=val['rmse_rollout_norm']
                if val['rmse_rollout_norm']<best_val:
                    best_val=val['rmse_rollout_norm'];best_epoch=ep+1
                    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            history.append(rec)
            if time_to_train_mse_0_1 is None and rec['mean_train_loss'] <= 0.1:
                time_to_train_mse_0_1=float(training_seconds)
        model.load_state_dict(best_state)
        val=eval_neural(model,va,device,cfg,artifact=output/'validation.npz')
        torch.save(best_state, output/'weights.pt')
        result=dict(info,architecture=info['architecture'],seed=info['seed'],learning_rate=lr,
            hidden_size=hidden,trainable_parameters=params(model),best_epoch=best_epoch,
            train_origins=len(tr.origins),val_origins=len(va.origins),test_origins=len(te.origins),
            training_seconds=float(training_seconds),
            mean_epoch_seconds_excluding_first=(float(np.mean(steady_epoch_times)) if steady_epoch_times else None),
            total_wall_seconds=float(time.perf_counter()-wall_start),
            gradient_norm_mean=float(np.mean(grad_norms)),
            gradient_norm_p95=float(np.percentile(grad_norms,95)),
            clipping_fraction=float(np.mean(np.asarray(grad_norms)>1.0)) if info['clip'] else 0.0,
            time_to_train_mse_0_1=time_to_train_mse_0_1,
            optimizer_updates=int(n_updates),diverged=False,
            status='ok', **device_fields(device))
        result.update({'val_'+k:v for k,v in val.items()})
        if not tuning:
            test=eval_neural(model,te,device,cfg,artifact=output/'test.npz')
            observed=observed_feedback_metrics(model,va,device,cfg['BATCH_SIZE'])
            result['observed_feedback_validation_nrmse']=observed['rmse_rollout_norm']
            result.update({'test_'+k:v for k,v in test.items()})
        return result,history
    finally:
        save_json(output/'history.json', history)
        del model
        if str(device).startswith('cuda'): torch.cuda.empty_cache()


def esn_spectral_rescale(W,rho,seed):


    v=np.random.default_rng(seed).normal(size=W.shape[0])
    fallback=False
    try:
        ev=eigs(W,k=1,which='LM',return_eigenvectors=False,maxiter=600,tol=.02,v0=v)
        radius=float(np.max(np.abs(ev)))
    except ArpackNoConvergence:
        fallback=True
        for _ in range(75):
            v=W@v
            v=v/(np.linalg.norm(v)+1e-12)
        radius=float(np.linalg.norm(W@v))
    if radius<1e-9:raise RuntimeError('Reservoir spectral radius nearly zero')
    return (W*(rho/radius)).tocsr(), radius, fallback


class EchoState:
    def __init__(self, size, seed, params, cfg, device):
        self.size = int(size)
        self.leak = float(params['leak'])
        self.ridge = float(params['ridge'])
        self.device = torch.device(device)
        rng = np.random.default_rng(seed)
        win = rng.uniform(-cfg['ESN_INPUT_SCALE'], cfg['ESN_INPUT_SCALE'], size=self.size)
        bias = rng.uniform(-.1, .1, size=self.size)
        reservoir = sparse.random(self.size, self.size, density=float(cfg['ESN_DENSITY']),
                                  format='csr', random_state=seed,
                                  data_rvs=lambda n: rng.uniform(-1, 1, size=n))
        reservoir, self.initial_radius, self.radius_fallback = esn_spectral_rescale(reservoir, float(params['rho']), seed)
        self.win = torch.as_tensor(win, dtype=torch.float64, device=self.device)
        self.bias = torch.as_tensor(bias, dtype=torch.float64, device=self.device)
        self.W = (torch.sparse_csr_tensor(reservoir.indptr, reservoir.indices, reservoir.data,
                                          size=reservoir.shape, device=self.device)
                  if self.device.type == "cuda" else reservoir)
        self.beta = None

    def step(self, x, state):
        recurrent = self.W @ state if self.device.type == "cuda" else torch.from_numpy(self.W @ state.numpy())
        activation = recurrent + self.win[:, None] * x + self.bias[:, None]
        return (1 - self.leak) * state + self.leak * torch.tanh(activation)

    def fit(self, series_scaled, train_end, max_states, washout):
        train = torch.as_tensor(series_scaled[:train_end], dtype=torch.float64, device=self.device)
        idx = np.arange(max(washout, 1), train_end - 1, dtype=np.int64)
        if len(idx) > max_states:
            idx = idx[np.linspace(0, len(idx) - 1, max_states, dtype=np.int64)]
        state = train.new_zeros((self.size, 1))
        selected = []
        positions = iter(idx)
        next_position = next(positions, None)
        for t in range(train_end - 1):
            state = self.step(train[t], state)
            if t == next_position:
                selected.append(state[:, 0])
                next_position = next(positions, None)
        positions = torch.as_tensor(idx, device=self.device)
        features = torch.cat((train.new_ones((len(idx), 1)), train[positions, None],
                              torch.stack(selected)), dim=1)
        gram = features.T @ features
        gram.diagonal().add_(self.ridge)
        chol, info = torch.linalg.cholesky_ex(gram)
        if info.item() != 0:
            raise FloatingPointError('ESN ridge matrix is not positive definite')
        self.beta = torch.cholesky_solve(features.T @ train[positions + 1, None], chol)[:, 0]
        return len(idx)

    def predict(self, context, horizon):
        values = context.to(device=self.device, dtype=torch.float64).squeeze(-1)
        state = values.new_zeros((self.size, values.shape[0]))
        for current in values.unbind(dim=1):
            state = self.step(current, state)
        last = values[:, -1]
        predictions = []
        for step in range(horizon):
            last = self.beta[0] + self.beta[1] * last + self.beta[2:] @ state
            predictions.append(last)
            if step + 1 < horizon:
                state = self.step(last, state)
        return torch.stack(predictions, dim=1)


def eval_esn(model,ds,artifact=None):
    preds=[];targets=[]
    for context,target in ds.batches(16):
        preds.append(model.predict(context, ds.H).cpu().numpy())
        targets.append(target.squeeze(-1).numpy())
    forecast = np.concatenate(preds)
    target = np.concatenate(targets)
    result = metrics_from_arrays(forecast, target, ds.std)
    save_forecasts(artifact, forecast, target, ds)
    return result


def train_esn(cfg,info,device,tuning=False,params=None,output=None):
    seed_all(info['seed'],device)
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    tr,va,te=windows_for(cfg,info['dataset'])
    if tuning:va.origins=va.origins[:cfg['ESN_TUNE_EVAL_ORIGINS']]
    if cfg['PRESET']=='smoke':
        tr.b=min(tr.b, 300)
    series=tr.scaled
    if params is None:params=cfg['ESN_CANDIDATES'][1]
    wall=time.perf_counter()
    model=EchoState(info['esn_size'],info['seed'],params,cfg,device)
    gpu_sync(device)
    train_start=time.perf_counter()
    nstates=model.fit(series,tr.b,min(cfg['ESN_FIT_STATES'],tr.b-2),cfg['ESN_WASHOUT'])
    gpu_sync(device)
    train_seconds=time.perf_counter()-train_start
    val=eval_esn(model,va,artifact=output/'validation.npz')
    torch.save({'reservoir':model.W.cpu(), 'input':model.win.cpu(),
                'bias':model.bias.cpu(), 'readout':model.beta.cpu()}, output/'weights.pt')
    save_json(output/'history.json', [])
    result=dict(info,status='ok',diverged=False,esn_fit_states=nstates,
                esn_spectral_radius_target=params['rho'],esn_leak=params['leak'],
                esn_ridge=params['ridge'],trainable_parameters=info['esn_size']+2,
                esn_initial_radius=model.initial_radius, esn_radius_fallback=model.radius_fallback,
                esn_input_readout=float(model.beta[1].item()),
                esn_readout_norm=float(model.beta.norm().item()),
                total_wall_seconds=time.perf_counter()-wall,
                training_seconds=train_seconds,
                **device_fields(device),
                gradient_norm_mean=None,gradient_norm_p95=None,
                optimizer_updates=1,train_origins=nstates,val_origins=len(va.origins),
                test_origins=len(te.origins))
    result.update({'val_'+k:v for k,v in val.items()})
    if not tuning:
        test=eval_esn(model,te,artifact=output/'test.npz')
        result.update({'test_'+k:v for k,v in test.items()})
    return result,[]


def self_tests(device='cuda:0'):


    seed_all(42)
    torch.set_num_threads(1)
    C,H=6,5; x=torch.randn(3,C,1,device=device);y=torch.randn(3,H,1,device=device)
    for arch in ['RNN','LSTM','GRU']:
        m=ForecastNet(arch,8).to(device)
        pred,st=m.forward_inputs(x)
        assert pred.shape==(3,1)
        if arch=='LSTM':assert isinstance(st,tuple) and len(st)==2
        with torch.no_grad():
            teacher,_=m(x,y,'always'); free,_=m(x,y,'never')
        assert torch.allclose(teacher[:,0],free[:,0],atol=1e-7)
        assert not torch.isnan(teacher).any()

        with torch.no_grad():
            teacher2,_=m(x,y*10000,'always')
        assert torch.allclose(teacher[:,0],teacher2[:,0],atol=1e-7)

        m1=ForecastNet(arch,8).to(device);m2=ForecastNet(arch,8).to(device);m2.load_state_dict(m1.state_dict())
        o1=torch.optim.SGD(m1.parameters(),lr=.01);o2=torch.optim.SGD(m2.parameters(),lr=.01)
        l1,g1=tbptt_batch(m1,x,y,o1,'full',False,'always',1.,device)
        l2,g2=tbptt_batch(m2,x,y,o2,C+H+10,False,'always',1.,device)
        assert abs(l1-l2)<1e-6 and abs(g1-g2)<1e-5
        assert all(torch.allclose(p,q,atol=1e-6) for p,q in zip(m1.parameters(),m2.parameters()))

        m3=ForecastNet(arch,8).to(device);m3.load_state_dict(m1.state_dict())
        o3=torch.optim.SGD(m3.parameters(),lr=.01)
        l3,g3=tbptt_batch(m3,x,y,o3,2,True,'scheduled',.5,device)
        assert math.isfinite(l3)

    a=generate_mackey_glass(400,transient=100)
    b=generate_mackey_glass(400,transient=100)
    assert len(a)==400 and np.isfinite(a).all() and np.array_equal(a,b) and np.std(a)>1e-3

    txt='@attribute series_name string\n@attribute start_timestamp date\n@data\nA:2012-01-01 00-00-00:1,2,3\nB:2012-01-01 01-00-00:2,?,4'
    ag,meta=aggregate_electricity(parse_tsf_records(txt))
    assert len(ag)==4 and np.allclose(ag,[1,4,5,4])
    return 'PASS: RNN/LSTM/GRU tensor shapes, leakage, full-BPTT identity, TBPTT updates, MG and TSF parsing'


GRIDS = {
    "N-HiTS": [
        {"width": 64, "dropout": 0.0, "lr": 0.001},
        {"width": 64, "dropout": 0.0, "lr": 0.003},
        {"width": 64, "dropout": 0.0, "lr": 0.01},
        {"width": 128, "dropout": 0.1, "lr": 0.001},
        {"width": 128, "dropout": 0.1, "lr": 0.003},
    ],
    "PatchTST": [
        {"patch": 16, "width": 32, "lr": 0.001},
        {"patch": 16, "width": 32, "lr": 0.003},
        {"patch": 16, "width": 32, "lr": 0.01},
        {"patch": 12, "width": 64, "lr": 0.001},
        {"patch": 20, "width": 64, "lr": 0.001},
    ],
}


class NHITSBlock(nn.Module):
    def __init__(self, context, pool, knots, width, dropout):
        super().__init__()
        self.pool, self.context = pool, context
        self.coefficients = nn.Sequential(
            nn.Linear(math.ceil(context / pool), width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, context + knots),
        )

    def forward(self, residual, horizon):
        pooled = F.max_pool1d(residual[:, None, :], self.pool, ceil_mode=True)[:, 0]
        theta = self.coefficients(pooled)
        backcast, knots = theta[:, :self.context], theta[:, self.context:]
        forecast = F.interpolate(knots[:, None, :], size=horizon, mode="linear", align_corners=False)[:, 0]
        return backcast, forecast


class NHITS(nn.Module):
    def __init__(self, context, horizon, width, dropout):
        super().__init__()
        self.horizon = horizon
        self.blocks = nn.ModuleList(
            NHITSBlock(context, pool, max(1, horizon // downsample), width, dropout)
            for pool, downsample in ((8, 24), (4, 5), (1, 1))
        )

    def forward(self, context):
        residual = context.flip(dims=(-1,))
        forecast = context[:, -1:].expand(-1, self.horizon)
        for block in self.blocks:
            backcast, contribution = block(residual, self.horizon)
            residual = residual - backcast
            forecast = forecast + contribution
        return forecast


class PatchTST(nn.Module):
    def __init__(self, context, horizon, patch, width):
        super().__init__()
        self.patch = patch
        self.stride = patch // 2
        tokens = 2 + (context - patch) // self.stride
        self.embed = nn.Linear(patch, width)
        self.positions = nn.Parameter(torch.empty(1, tokens, width))
        nn.init.uniform_(self.positions, -0.02, 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=2 * width, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.1), nn.Linear(tokens * width, horizon))
        self.revin_weight = nn.Parameter(torch.ones(1))
        self.revin_bias = nn.Parameter(torch.zeros(1))

    def forward(self, context):
        mean = context.mean(dim=-1, keepdim=True).detach()
        scale = (context.var(dim=-1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
        normalized = (context - mean) / scale * self.revin_weight + self.revin_bias
        padded = F.pad(normalized[:, None, :], (0, self.stride), mode="replicate")[:, 0]
        patches = padded.unfold(-1, self.patch, self.stride)
        latent = self.encoder(self.embed(patches) + self.positions)
        output = self.head(latent)
        return (output - self.revin_bias) / (self.revin_weight + 1e-10) * scale + mean


def tensor_windows(windows, device):
    offsets = np.arange(windows.C + windows.H, dtype=np.int64)
    indices = windows.origins[:, None] + offsets[None, :]
    batch = torch.as_tensor(windows.scaled[indices], device=device)
    return batch[:, :windows.C], batch[:, windows.C:]


def score(model, tensors, windows, artifact=None):
    x, y = tensors
    model.eval()
    with torch.inference_mode():
        forecast = model(x).cpu().numpy()
    target = y.cpu().numpy()
    result = metrics_from_arrays(forecast, target, windows.std)
    save_forecasts(artifact, forecast, target, windows)
    return result


def train_direct(config, dataset, name, params, seed, device, tuning, output):

    seed_all(seed, device)
    tr, va, te = windows_for(config, dataset)
    if tuning:
        indices = np.linspace(0, len(tr.origins) - 1, min(len(tr.origins), config["TUNE_TRAIN_ORIGINS"]), dtype=np.int64)
        tr.origins = tr.origins[indices]
        va.origins = va.origins[:config["TUNE_EVAL_ORIGINS"]]
    tr_tensors = tensor_windows(tr, device)
    va_tensors = tensor_windows(va, device)
    settings = {k: v for k, v in params.items() if k != "lr"}
    model_class = {"N-HiTS": NHITS, "PatchTST": PatchTST}[name]
    model = model_class(tr.C, tr.H, **settings).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    epochs = config["TUNE_EPOCHS"] if tuning else config["EPOCHS"]
    batch_size = config["BATCH_SIZE"]
    timings, history = [], []
    wall_start = time.perf_counter()
    best_score = math.inf
    best_state = None
    best_epoch = None
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(tr.origins))
        losses, norms = [], []
        gpu_sync(device)
        start = time.perf_counter()
        for offset in range(0, len(order), batch_size):
            indices = order[offset:offset+batch_size]
            optimizer.zero_grad(set_to_none=True)
            y_hat = model(tr_tensors[0][indices])
            loss = F.mse_loss(y_hat, tr_tensors[1][indices])
            loss.backward()
            grad = torch.linalg.vector_norm(torch.stack([
                p.grad.detach().norm() for p in model.parameters() if p.grad is not None
            ])).item()
            if not math.isfinite(grad) or not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss or gradient.")
            norms.append(grad)
            losses.append(loss.item())
            optimizer.step()
        gpu_sync(device)
        timings.append(time.perf_counter() - start)
        number = epoch + 1
        checkpoint = number == epochs if tuning else number == 1 or number % config["VALIDATE_EVERY"] == 0 or number == epochs
        record = {'epoch': number, 'train_epoch_seconds': timings[-1],
                  'mean_train_loss': float(np.mean(losses)), 'grad_norms_preclip': norms}
        if checkpoint:
            value = score(model, va_tensors, va)["rmse_rollout_norm"]
            record['val_rmse_rollout_norm'] = value
            if value < best_score:
                best_score = value
                best_epoch = number
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(record)
        save_json(output/'history.json', history)
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint was selected.")
    result = {
        "status": "ok", "dataset": dataset, "architecture": name, "seed": seed, "params": params,
        "best_epoch": best_epoch, "val_rmse_rollout_norm": best_score,
        "train_origins": len(tr.origins), "val_origins": len(va.origins),
        "training_seconds": sum(timings),
        "total_wall_seconds": time.perf_counter() - wall_start,
        "optimizer_updates": sum(len(record['grad_norms_preclip']) for record in history),
        "clipping_fraction": 0.0,
        "mean_epoch_seconds_excluding_first": float(np.mean(timings[1:])) if len(timings) > 1 else None,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        **device_fields(device),
    }
    model.load_state_dict(best_state)
    torch.save(best_state, output/'weights.pt')
    result.update({"val_" + k: v for k, v in score(model, va_tensors, va, output/'validation.npz').items()})
    if not tuning:
        result["test_origins"] = len(te.origins)
        result.update({"test_" + k: v for k, v in score(model, tensor_windows(te, device), te, output/'test.npz').items()})
    return result
