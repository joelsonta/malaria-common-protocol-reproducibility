"""Write per-run metrics and frozen target split hashes from traceable NPZs."""
import csv,gzip,hashlib,io
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
HERE=Path(__file__).resolve().parent; OUT=HERE/'results'; RELEASE=HERE.parent/'malaria_ssl_budget_matched_reproducibility-v1.0.0'; rows=[]
def sha(b):return hashlib.sha256(b).hexdigest()
contracts={}
for gz in (RELEASE/'data/splits').glob('seed*/*/annotations.csv.gz'):
 seed=int(gz.parts[-3][4:]);ds=gz.parent.name;raw=gzip.decompress(gz.read_bytes());items=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))));ids=[r['filename'] for r in items if r['split']=='test' and r['label'] in ('0','1')]
 contracts[seed,ds]=(sha(raw),sha('\n'.join(ids).encode()),ids)
for p in sorted((OUT/'scores').glob('seed*/*/*.npz')):
 seed=int(p.parts[-3][4:]);arm=p.parts[-2];direction,b=p.stem.rsplit('_',1);src,tgt=direction.split('_to_');budget=int(b[:-3]);split_sha,id_sha,expected_ids=contracts[seed,tgt]
 with np.load(p,allow_pickle=False) as z:
  y,pr=z['test_labels'],z['test_probs'];threshold=float(z['source_threshold'])
  if list(map(str,z['test_ids']))!=expected_ids or not np.array_equal(y,np.asarray([int(r['label']) for r in csv.DictReader(io.StringIO(gzip.decompress((RELEASE/'data/splits'/f'seed{seed}'/tgt/'annotations.csv.gz').read_bytes()).decode('utf-8-sig'))) if r['split']=='test' and r['label'] in ('0','1')])):raise ValueError(f'Frozen target ID/label mismatch: {p}')
  rows.append(dict(seed=seed,source=src,target=tgt,budget_pct=budget,arm=arm,n_test=len(y),auc=roc_auc_score(y,pr),ap=average_precision_score(y,pr),f1_zeroshot=f1_score(y,pr>=threshold,zero_division=0),checkpoint_sha256=str(z['checkpoint_sha256']),target_split_sha256=split_sha,target_test_ids_sha256=id_sha))
if len(rows)!=240:raise SystemExit(f'Expected 240 scores, got {len(rows)}')
p=OUT/'new_metrics.csv'
with p.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(f'Wrote {len(rows)} verified metric rows: {p}')
