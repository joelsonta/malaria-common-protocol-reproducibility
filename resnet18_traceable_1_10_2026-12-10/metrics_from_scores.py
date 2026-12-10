"""Write per-run AUC/AP/source-threshold F1 from the new traceable NPZs."""
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
HERE=Path(__file__).resolve().parent; OUT=HERE/'results'; rows=[]
for p in sorted((OUT/'scores').glob('seed*/*/*.npz')):
 seed=int(p.parts[-3][4:]); arm=p.parts[-2]; direction,b=p.stem.rsplit('_',1); src,tgt=direction.split('_to_'); budget=int(b[:-3])
 with np.load(p,allow_pickle=False) as z:
  y,pr=z['test_labels'],z['test_probs']; threshold=float(z['source_threshold'])
  rows.append(dict(seed=seed,source=src,target=tgt,budget_pct=budget,arm=arm,n_test=len(y),auc=roc_auc_score(y,pr),ap=average_precision_score(y,pr),f1_zeroshot=f1_score(y,pr>=threshold,zero_division=0),checkpoint_sha256=str(z['checkpoint_sha256']),target_split_sha256='',target_test_ids_sha256=''))
if len(rows)!=240:raise SystemExit(f'Expected 240 score files, got {len(rows)}')
p=OUT/'new_metrics.csv'
with p.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(f'Wrote {len(rows)} metric rows: {p}')
