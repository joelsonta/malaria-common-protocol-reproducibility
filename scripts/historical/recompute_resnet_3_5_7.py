#!/usr/bin/env python3
"""Recompute ResNet 3/5/7 transfer metrics from the published traceable NPZs."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, statistics, tempfile
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'raw_predictions/resnet18_3_5_7_false'
SEEDS=(42,2024,123,314,7)
DATASETS=('iml','nih','bbbc041','plasmocount')
BUDGETS=(3,5,7)
ARMS=('fixmatch','sham')
METRICS=('auc','ap','f1_zeroshot','f1_recal')
PROTOCOL_SHA='ff3d9b0c2c1d4ea2f735bea3252a0d2bb14dd289e08ff29675429457c2d73c34'
EVAL_CODE=ROOT/'resnet18_traceable_3_5_7_false_2026-12-11/crossdomain.py'
PREPROCESSING=json.dumps({'RGB':True,'resize':[224,224],'normalize_mean':[0.485,0.456,0.406],
 'normalize_std':[0.229,0.224,0.225],'tta_views':11,'cudnn_benchmark':False},sort_keys=True)
REQUIRED={'val_labels','val_probs','val_ids','test_labels','test_probs','test_ids','source_threshold',
 'checkpoint_sha256','code_sha256','tta_views','source_validation_id','protocol_sha256','preprocessing_json'}

def sha(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()

def threshold_f1(y,p):
 precision,recall,thresholds=precision_recall_curve(y,p)
 if not len(thresholds): return 0.5
 f=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros_like(thresholds),where=(precision[:-1]+recall[:-1])>0)
 return float(thresholds[np.argmax(f)])

def split_contract(seed,ds):
 path=ROOT/'malaria_ssl_budget_matched_reproducibility-v1.0.0/data/splits'/f'seed{seed}'/ds/'annotations.csv.gz'
 with gzip.open(path,'rt',encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
 out={}
 for split in ('val','test'):
  selected=[r for r in rows if r['split']==split and r['label'] in ('0','1')]
  out[split]=np.asarray([int(r['label']) for r in selected],dtype=np.int64)
  out[split+'_ids']=np.asarray([f'{ds}:{r["filename"]}' for r in selected])
 return out

def summarize(vals):
 if len(vals)!=5 or not np.isfinite(vals).all(): raise ValueError('Need five finite paired seed effects')
 mean=statistics.mean(vals); sd=statistics.stdev(vals); half=2.776*sd/math.sqrt(5)
 p=float(2*stats.t.sf(abs(mean)/(sd/math.sqrt(5)),4)) if sd else (1.0 if mean==0 else 0.0)
 return {'n_seeds':5,'mean':mean,'ci95_low':mean-half,'ci95_high':mean+half,'p_raw':p}

def write_csv(path,rows):
 if not rows: raise ValueError(f'No rows for {path}')
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def compute(outdir):
 if not EVAL_CODE.is_file(): raise FileNotFoundError(EVAL_CODE)
 code_sha=sha(EVAL_CODE)
 manifest=list(csv.DictReader((RAW/'checkpoint_manifest.csv').open(encoding='utf-8',newline='')))
 checkpoints={}
 for r in manifest:
  k=(int(r['seed']),r['source'],int(r['budget_pct']),r['arm'])
  if k in checkpoints: raise ValueError(f'Duplicate checkpoint manifest key: {k}')
  if r['source']=='nih' and r['checkpoint_origin']!='corrected_nih_weighted': raise ValueError(f'NIH checkpoint not weighted: {k}')
  if r['source']=='nih' and r['weighted_sampler_verified'].lower()!='true': raise ValueError(f'NIH sampler not verified: {k}')
  checkpoints[k]=r['sha256']
 expected_ckpts={(s,src,b,a) for s in SEEDS for src in DATASETS for b in BUDGETS for a in ARMS}
 if set(checkpoints)!=expected_ckpts: raise ValueError(f'Checkpoint manifest mismatch: missing={len(expected_ckpts-set(checkpoints))}, extra={len(set(checkpoints)-expected_ckpts)}')
 expected={(s,src,tgt,b,a) for s in SEEDS for src in DATASETS for tgt in DATASETS if src!=tgt for b in BUDGETS for a in ARMS}
 expected_paths={RAW/'scores'/f'seed{s}'/a/f'{src}_to_{tgt}_{b}pct.npz' for s,src,tgt,b,a in expected}
 actual=set((RAW/'scores').rglob('*.npz'))
 if actual!=expected_paths: raise ValueError(f'Expected 360 NPZs: missing={len(expected_paths-actual)}, extra={len(actual-expected_paths)}')
 contracts={(s,d):split_contract(s,d) for s in SEEDS for d in DATASETS}
 code_thresholds={}; deltas={}; paired=[]
 for seed,source,target,budget in sorted({x[:4] for x in expected}):
  arms={}
  for arm in ARMS:
   path=RAW/'scores'/f'seed{seed}'/arm/f'{source}_to_{target}_{budget}pct.npz'
   with np.load(path,allow_pickle=False) as z:
    if set(z.files)!=REQUIRED: raise ValueError(f'Wrong NPZ schema: {path}')
    arr={k:z[k].copy() for k in z.files}
   ckpt_sha=checkpoints[seed,source,budget,arm]
   threshold=float(arr['source_threshold'])
   meta_key=(seed,source,budget,arm)
   observed=(threshold,str(arr['checkpoint_sha256']))
   if meta_key in code_thresholds and code_thresholds[meta_key]!=observed: raise ValueError(f'Threshold/checkpoint changed across directions: {meta_key}')
   code_thresholds[meta_key]=observed
   if str(arr['checkpoint_sha256'])!=ckpt_sha or str(arr['code_sha256'])!=code_sha or \
      str(arr['protocol_sha256'])!=PROTOCOL_SHA or str(arr['preprocessing_json'])!=PREPROCESSING or \
      int(arr['tta_views'])!=11 or str(arr['source_validation_id'])!=f'seed{seed}/{source}/val':
    raise ValueError(f'Provenance mismatch: {path}')
   scores={}
   for split in ('val','test'):
    y=arr[f'{split}_labels']; ids=arr[f'{split}_ids']; probs=arr[f'{split}_probs']; c=contracts[seed,target]
    if not np.array_equal(y,c[split]) or not np.array_equal(ids,c[split+'_ids']): raise ValueError(f'Frozen split mismatch: {path}/{split}')
    if len(ids)!=len(set(map(str,ids))) or not np.isfinite(probs).all() or np.any((probs<0)|(probs>1)) or len(probs)!=len(y): raise ValueError(f'Invalid predictions/duplicate IDs: {path}/{split}')
   if set(map(str,arr['val_ids'])) & set(map(str,arr['test_ids'])): raise ValueError(f'Val/test overlap: {path}')
   target_thr=threshold_f1(arr['val_labels'],arr['val_probs']); y=arr['test_labels']; p=arr['test_probs']
   scores={'auc':float(roc_auc_score(y,p)),'ap':float(average_precision_score(y,p)),
    'f1_zeroshot':float(f1_score(y,p>=threshold,zero_division=0)),
    'f1_recal':float(f1_score(y,p>=target_thr,zero_division=0))}
   arms[arm]=(arr,scores,target_thr,ckpt_sha,threshold)
  fm,sham=arms['fixmatch'],arms['sham']
  for split in ('val','test'):
   if not np.array_equal(fm[0][split+'_ids'],sham[0][split+'_ids']) or not np.array_equal(fm[0][split+'_labels'],sham[0][split+'_labels']): raise ValueError(f'Unpaired FixMatch/sham by ID: {seed}/{source}->{target}/{budget}')
  for metric in METRICS:
   delta=fm[1][metric]-sham[1][metric]; deltas[seed,source,target,budget,metric]=delta
   paired.append({'seed':seed,'source':source,'target':target,'budget_pct':budget,'metric':metric,
    'fixmatch':fm[1][metric],'sham':sham[1][metric],'delta_fixmatch_minus_sham':delta,'n_test':len(fm[0]['test_labels']),
    'fixmatch_checkpoint_sha256':fm[3],'sham_checkpoint_sha256':sham[3],
    'source_threshold_fixmatch':fm[4],'source_threshold_sham':sham[4],
    'target_validation_threshold_fixmatch':fm[2],'target_validation_threshold_sham':sham[2]})
 direction_rows=[]; global_rows=[]
 for budget in BUDGETS:
  for metric in METRICS:
   for source in DATASETS:
    for target in DATASETS:
     if source==target: continue
     vals=[deltas[s,source,target,budget,metric] for s in SEEDS]
     direction_rows.append({'source':source,'target':target,'budget_pct':budget,'metric':metric,**summarize(vals)})
   seed_means=[statistics.mean(deltas[s,src,tgt,budget,metric] for src in DATASETS for tgt in DATASETS if src!=tgt) for s in SEEDS]
   global_rows.append({'budget_pct':budget,'metric':metric,**summarize(seed_means),'p_holm':'','holm_significant':'outside_family'})
 family=sorted((r for r in global_rows if r['metric'] in ('auc','ap')),key=lambda r:r['p_raw'])
 if len(family)!=6: raise ValueError('Holm family must contain AUC/AP at three budgets')
 running=0.0; continuing=True
 for i,r in enumerate(family):
  r['p_holm']=min(1.0,max(running,(6-i)*r['p_raw'])); r['holm_significant']=bool(continuing and r['p_raw']<=0.05/(6-i))
  running=r['p_holm']; continuing=continuing and r['holm_significant']
 outdir.mkdir(parents=True,exist_ok=False)
 write_csv(outdir/'paired_seed_metrics.csv',paired);write_csv(outdir/'direction_effects.csv',direction_rows);write_csv(outdir/'global_effects.csv',global_rows)
 lines=['# ResNet-18 FixMatch − sham: transfert inter-domaines 3/5/7 %','',
  'Calculé exclusivement depuis les 360 NPZ de cette réévaluation (aucune prédiction antérieure).',
  'Unité statistique: cinq seeds; par seed, poids égal pour les 12 directions.',
  'IC 95 % non ajustés: Student t, df=4. Famille confirmatoire Holm: six tests bilatéraux, AUC et AP × trois budgets.',
  'F1 zero-shot et F1 recalibré sont exploratoires; recalibrage cible déterminé uniquement sur la validation cible.',
  'Les sorties et checkpoints sont identifiés par SHA-256; FixMatch/sham appariés par ID d’image.',
  'Les sources NIH utilisent les 30 checkpoints corrigés avec sampler pondéré; cudnn.benchmark=False pour les 360 évaluations.','',
  '| Budget | Mesure | Effet moyen [IC 95 %] | p brute | p Holm |','|---:|---|---:|---:|---:|']
 for r in global_rows:
  ph=f"{r['p_holm']:.5g}" if isinstance(r['p_holm'],float) else 'hors famille'
  lines.append(f"| {r['budget_pct']} % | {r['metric']} | {r['mean']:+.4f} [{r['ci95_low']:+.4f}; {r['ci95_high']:+.4f}] | {r['p_raw']:.5g} | {ph} |")
 (outdir/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 (outdir/'analysis_complete.json').write_text(json.dumps({'input_npz_count':360,'paired_cells':180,'directions':12,
  'budgets':list(BUDGETS),'seeds':list(SEEDS),'holm_family':'two-sided paired-seed t-tests: ROC-AUC and AP × 3 budgets; Holm m=6'},indent=2)+'\n',encoding='utf-8')
 sums=[]
 for f in sorted(p for p in outdir.iterdir() if p.is_file() and p.name!='SHA256SUMS'):
  sums.append(f'{sha(f)}  {f.name}\n')
 (outdir/'SHA256SUMS').write_text(''.join(sums),encoding='utf-8')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path);ap.add_argument('--verify-published',action='store_true');a=ap.parse_args()
 if a.verify_published:
  published=ROOT/'results/article_snapshot/Analyses statistiques/crossdomain_results_3_5_7'
  with tempfile.TemporaryDirectory(prefix='resnet357-recompute-') as d:
   tmp=Path(d)/'analysis';compute(tmp)
   names=('paired_seed_metrics.csv','direction_effects.csv','global_effects.csv','report.md','analysis_complete.json','SHA256SUMS')
   for name in names:
    if (tmp/name).read_bytes()!=(published/name).read_bytes(): raise SystemExit(f'Published analysis differs: {name}')
  print('Published 3/5/7 analysis matches all 360 NPZs, frozen splits, checkpoint manifest and Holm plan.')
 else:
  if a.output_dir is None: ap.error('Pass --output-dir or use --verify-published')
  compute(a.output_dir);print(f'Wrote verified analysis to {a.output_dir}')
if __name__=='__main__':main()
