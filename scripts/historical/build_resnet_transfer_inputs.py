#!/usr/bin/env python3
"""Rebuild ResNet paired transfer metrics/metadata from the 240 traceable NPZs.

Run from repository root. Existing CSV metadata supplies immutable training
fields; NPZ files supply predictions, IDs, checkpoint hashes and evaluation config.
"""
import argparse,csv,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,f1_score,precision_recall_curve,roc_auc_score
ROOT=Path(__file__).resolve().parents[1]

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scores',type=Path,default=ROOT/'raw_predictions/resnet18_1_10_false/scores');ap.add_argument('--metadata-template',type=Path,default=ROOT/'inputs/resnet18_transfer_metadata.csv');ap.add_argument('--output-dir',type=Path,default=ROOT/'inputs');a=ap.parse_args()
 template=list(csv.DictReader(a.metadata_template.open())); meta={(r['seed'],r['budget'],r['source'],r['target'],r['arm']):r for r in template}; paired={}; outmeta=[]
 files=sorted(a.scores.glob('seed*/*/*.npz'))
 if len(files)!=240:raise SystemExit(f'Expected 240 NPZ, got {len(files)}')
 for p in files:
  seed=int(p.parts[-3][4:]);arm=p.parts[-2];direction,b=p.stem.rsplit('_',1);src,tgt=direction.split('_to_');budget=str(int(b.replace('pct','')));key=(str(seed),budget,src,tgt,arm)
  with np.load(p,allow_pickle=False) as z:
   for split in ('val','test'):
    ids=z[f'{split}_ids'];labels=z[f'{split}_labels']
    if len(ids)!=len(set(map(str,ids))) or len(ids)!=len(labels):raise ValueError(f'ID/label issue: {p} {split}')
   y,probs=z['test_labels'],z['test_probs'];vy,vp=z['val_labels'],z['val_probs'];th=float(z['source_threshold'])
   precision,recall,thresholds=precision_recall_curve(vy,vp);den=precision[:-1]+recall[:-1];f=np.divide(2*precision[:-1]*recall[:-1],den,out=np.zeros_like(den),where=den>0); target_th=float(thresholds[np.argmax(f)]) if len(thresholds) else .5
   vals={'auc':roc_auc_score(y,probs),'ap':average_precision_score(y,probs),'f1_zeroshot':f1_score(y,probs>=th,zero_division=0),'f1_recal':f1_score(y,probs>=target_th,zero_division=0)}
   for metric,val in vals.items():paired.setdefault((seed,src,tgt,int(budget),metric),{})[arm]=f'{val:.12g}'
   r=meta[key].copy();r.update(raw_score_path=p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p),raw_score_sha256=sha(p),score_checkpoint_sha256=str(z['checkpoint_sha256']),score_evidence='per_image_ids_npz',cudnn_benchmark='False');outmeta.append(r)
 rows=[]
 for (seed,src,tgt,budget,metric),arms in sorted(paired.items()):
  if set(arms)!={'fixmatch','sham'}:raise ValueError('Unpaired arms')
  rows.append(dict(seed=seed,source=src,target=tgt,budget_pct=budget,metric=metric,fixmatch=arms['fixmatch'],sham=arms['sham']))
 out=a.output_dir;out.mkdir(parents=True,exist_ok=True);rp=out/'resnet18_transfer.csv';mp=out/'resnet18_transfer_metadata.csv'
 with rp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 digest=sha(rp)
 for r in outmeta:r['results_sha256']=digest
 with mp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(outmeta[0]));w.writeheader();w.writerows(outmeta)
 print(f'Wrote {len(rows)} paired metric rows and {len(outmeta)} metadata rows; results SHA-256={digest}')
if __name__=='__main__':main()
