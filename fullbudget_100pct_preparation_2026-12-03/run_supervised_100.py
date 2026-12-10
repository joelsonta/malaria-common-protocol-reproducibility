#!/usr/bin/env python3
"""Frozen 100%-label supervised reference. Requires --execute; never touches prior results."""
import argparse,csv,gzip,hashlib,io,json,math,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,WeightedRandomSampler
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent.parent
HERE=Path(__file__).resolve().parent
SEEDS=(42,2024,123,314,7)
DATASETS=('iml','nih','bbbc041','plasmocount')

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def paths(seed,ds,arch):
    release=ROOT/'malaria_ssl_budget_matched_reproducibility-v1.0.0'
    gz=release/'data/splits'/f'seed{seed}'/ds/'annotations.csv.gz'
    if arch=='convnext':
        training=release/'code/frozen'/f'malaria_seed{seed}'/'training'
    else:
        training=ROOT/'resnet18_fixmatch_sham_v1.0.0'/'workspaces'/f'seed{seed}'/'training'
    images=ROOT/'resnet18_fixmatch_sham_v1.0.0'/'workspaces'/f'seed{seed}'/'data_processed'/ds/'images'
    return gz,training,images

def run(seed,ds,arch,execute):
    gz,training,images=paths(seed,ds,arch)
    with gzip.open(gz,'rb') as f:raw=f.read()
    df=pd.read_csv(io.BytesIO(raw));df=df[df.label.isin([0,1])]
    tr=df[df.split=='train'].copy();val=df[df.split=='val'].copy()
    if len(tr)==0 or len(val)==0 or (tr.label_tier>100).any():raise ValueError('Invalid 100% frozen split')
    if not images.is_dir() or any(not (images/x).is_file() for x in pd.concat([tr,val]).filename):raise FileNotFoundError(images)
    n=math.ceil(len(tr)/16); out=HERE/'runs'/arch/f'seed{seed}'/ds
    print(f'{arch} seed{seed} {ds}: labels={len(tr)}; Adam phase1={5*n}, phase2={20*n}; output={out}',flush=True)
    if not execute:return
    if out.exists():raise FileExistsError(out)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA required')
    sys.path.insert(0,str(training))
    import train_baseline as tb
    import train_v2b as v
    import train_v2b_fixmatch as fm
    tb.set_seed(seed);torch.backends.cudnn.benchmark=True
    model=tb.build_model();initial_sha=hashlib.sha256(b''.join(x.detach().cpu().contiguous().numpy().tobytes() for x in model.state_dict().values())).hexdigest()
    weak,_,eval_tf=fm.build_augmentations()
    counts=tr.label.value_counts().to_dict();weights=tr.label.map(lambda x:1.0/counts[x]).to_numpy(copy=True)
    train_loader=DataLoader(fm.LabeledDS(tr,images,weak),batch_size=16,sampler=WeightedRandomSampler(weights,len(weights),replacement=True),num_workers=2,pin_memory=True)
    val_loader=DataLoader(v.EvalDataset(val,images,eval_tf),batch_size=64,shuffle=False,num_workers=2,pin_memory=True)
    focal=fm.FocalLoss(gamma=2.0);out.mkdir(parents=True)
    best_auc=-1.;best_state=None;best_epoch=None;history=[];start=time.monotonic()
    for phase,epochs in ((1,5),(2,20)):
        tb.freeze_backbone(model,unfreeze_stages=None if phase==1 else [5,6,7])
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-3 if phase==1 else 1e-4,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=20) if phase==2 else None
        for epoch in range(epochs):
            model.train();losses=[]
            for x,y in train_loader:
                x=x.to(tb.DEVICE);y=y.to(tb.DEVICE);optimizer.zero_grad()
                with torch.autocast('cuda',dtype=torch.bfloat16):loss=focal(model(x),y)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward();optimizer.step();losses.append(float(loss))
            if scheduler:scheduler.step()
            vm=tb.evaluate(model,val_loader)
            if not math.isfinite(vm['auc']):raise ValueError('Nonfinite validation AUC')
            if vm['auc']>best_auc:
                best_auc=vm['auc'];best_epoch=len(history)+1
                best_state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
            steps={int(s['step'].item()) for s in optimizer.state.values() if 'step' in s}
            if steps!={(epoch+1)*n}:raise ValueError(f'Adam steps mismatch: {steps}')
            history.append(dict(phase=phase,epoch=len(history)+1,loss=np.mean(losses),val_auc=vm['auc'],adam_steps=steps.pop()))
            print(f'{arch} seed{seed} {ds} phase{phase} {epoch+1}/{epochs} AUC={vm["auc"]:.5f}',flush=True)
    if len(history)!=25 or best_state is None:raise ValueError('Incomplete training')
    ckpt=out/'best_model.pt'
    with ckpt.open('xb') as f:torch.save(best_state,f)
    with (out/'history.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    summary=dict(architecture=arch,seed=seed,dataset=ds,budget_pct=100,regime='supervised',n_labeled=len(tr),n_unlabeled=0,
                 phase1_actual_adam_steps=5*n,phase2_actual_adam_steps=20*n,best_epoch=best_epoch,best_val_auc=best_auc,
                 checkpoint_sha256=sha(ckpt),split_sha256=hashlib.sha256(raw).hexdigest(),initial_state_sha256=initial_sha,
                 precision='cuda_bfloat16_no_grad_scaler',wall_seconds=time.monotonic()-start)
    with (out/'run_summary.json').open('x') as f:json.dump(summary,f,indent=2)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arch',choices=('convnext','resnet'),required=True)
    p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--dataset',choices=DATASETS)
    p.add_argument('--all',action='store_true');p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.all:
        if a.seed or a.dataset:p.error('--all excludes --seed/--dataset')
        cells=((s,d) for s in SEEDS for d in DATASETS)
    else:
        if a.seed is None or a.dataset is None:p.error('Need seed and dataset')
        cells=((a.seed,a.dataset),)
    for seed,ds in cells:run(seed,ds,a.arch,a.execute)
