import csv,gzip,hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent
seed=int(sys.argv[1]);ds=sys.argv[2]
p=root/'runs/convnext'/f'seed{seed}'/ds
s=json.loads((p/'run_summary.json').read_text())
with gzip.open(root.parent/'malaria_ssl_budget_matched_reproducibility-v1.0.0/data/splits'/f'seed{seed}'/ds/'annotations.csv.gz','rb') as f:raw=f.read()
rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
n=sum(r['split']=='train' and r['label'] in ('0','1') for r in rows)
a=5*math.ceil(n/16);b=20*math.ceil(n/16)
assert s['architecture']=='convnext' and s['seed']==seed and s['dataset']==ds and s['n_labeled']==n and s['n_unlabeled']==0
assert s['phase1_actual_adam_steps']==a and s['phase2_actual_adam_steps']==b
assert s['precision']=='cuda_bfloat16_no_grad_scaler' and s['split_sha256']==hashlib.sha256(raw).hexdigest()
ckpt=p/'best_model.pt'
with ckpt.open('rb') as f:assert s['checkpoint_sha256']==hashlib.file_digest(f,'sha256').hexdigest()
h=list(csv.DictReader((p/'history.csv').open()))
assert len(h)==25 and [int(r['phase']) for r in h]==[1]*5+[2]*20
assert all(math.isfinite(float(r['loss'])) and math.isfinite(float(r['val_auc'])) for r in h)
assert int(h[4]['adam_steps'])==a and int(h[-1]['adam_steps'])==b
print(f'VERIFIED ConvNeXt 100% seed{seed} {ds}: {a}+{b} Adam steps',flush=True)
