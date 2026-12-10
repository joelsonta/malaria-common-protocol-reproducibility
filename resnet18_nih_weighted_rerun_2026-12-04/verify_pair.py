"""Stop campaign on incomplete or scientifically inconsistent NIH pair."""
import csv,gzip,hashlib,json,math,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
seed,budget=map(int,sys.argv[1:])
release=root.parent/'resnet18_common_midbudgets_2026-11-29'/'reference_release_v1.0.0'
with gzip.open(release/'data/splits'/f'seed{seed}'/'nih'/'annotations.csv.gz','rb') as f:raw=f.read()
rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
train=[r for r in rows if r['split']=='train' and r['label'] in ('0','1')]
val=[r for r in rows if r['split']=='val' and r['label'] in ('0','1')]
test=[r for r in rows if r['split']=='test' and r['label'] in ('0','1')]
l=sum(int(r['label_tier'])<=budget for r in train);u=len(train)-l
expected=(5*math.ceil(l/16),20*math.ceil(u/32))
training=root/'workspaces'/f'seed{seed}'/'training'
if '"nih"' not in next(s for s in (training/'train_baseline.py').read_text().splitlines() if s.startswith('WEIGHTED_SAMPLER_DATASETS')):raise ValueError('NIH sampler is not weighted')
for arm,directory in [('fixmatch','runs_v2b_fixmatch'),('sham','runs_sham_fixmatch')]:
 p=training/directory/f'nih_{budget}pct';s=json.loads((p/'run_summary.json').read_text())
 if (s['phase1_updates'],s['phase2_updates'])!=expected or s['precision']!='cuda_bfloat16_no_grad_scaler' or s['n_labeled']!=l or s['n_unlabeled']!=u:raise ValueError(f'Protocol mismatch: {p}')
 h=list(csv.DictReader((p/'history.csv').open()))
 if len(h)!=25 or any(not math.isfinite(float(r['train_loss'])) for r in h):raise ValueError(f'Incomplete/nonfinite history: {p}')
 with np.load(p/'raw_scores_tta.npz',allow_pickle=False) as z:
  for split,refs in [('val',val),('test',test)]:
   if len(z[f'{split}_labels'])!=len(refs) or not np.array_equal(z[f'{split}_labels'],np.array([int(r['label']) for r in refs])) or not np.isfinite(z[f'{split}_probs']).all():raise ValueError(f'Score/label mismatch: {p}/{split}')
 if not (p/'best_model.pt').is_file():raise ValueError(f'Checkpoint missing: {p}')
 print(arm,'PASS',seed,budget,'Adam',expected,'checkpoint_sha256',hashlib.sha256((p/'best_model.pt').read_bytes()).hexdigest())
