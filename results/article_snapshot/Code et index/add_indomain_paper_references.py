#!/usr/bin/env python3
"""Add audited supervised 100% source-test results to an existing input config."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from compare_fixmatch_architectures_auc import PRECISION, PROTOCOL_SHA, SEEDS, DATASETS, SELECTION, frozen_splits, sha256_file

ROOT=Path(__file__).resolve().parent
EVAL=ROOT/'fullbudget_100pct_crossdomain_2026-12-10'/'in_domain_100'
RUNS={
 'convnext':ROOT/'fullbudget_100pct_preparation_2026-12-03/runs/convnext',
 'resnet':ROOT/'resnet18_second_pc_import_2026-12-08/outputs/100pct_supervised/resnet18_100pct_supervised_outputs/runs/resnet',
}
NAMES={'convnext':'convnext_tiny','resnet':'resnet18'}

def require(ok,message):
 if not ok:raise ValueError(message)

def source(arch,splits):
 folder=EVAL/arch
 require((ROOT/'fullbudget_100pct_crossdomain_2026-12-10/in_domain_100.exit').read_text().strip()=='0','Source-test evaluation incomplete')
 entries={}
 for line in (folder/'SHA256SUMS').read_text().splitlines():
  digest,name=line.split('  ',1)
  require(name not in entries and sha256_file(folder/name)==digest,f'Invalid manifest entry {name}')
  entries[name]=digest
 expected={'metrics.csv'}|{f'scores/seed{seed}/{dataset}.npz' for seed in SEEDS for dataset in DATASETS}
 require(set(entries)==expected,f'{arch}: incomplete source-test manifest')
 with (folder/'metrics.csv').open(newline='') as handle:rows=list(csv.DictReader(handle))
 require(len(rows)==20,f'{arch}: expected 20 metric rows')
 seen=set(); metadata=[]
 for row in rows:
  seed=int(row['seed']);dataset=row['dataset'];key=seed,dataset
  require(key in {(s,d) for s in SEEDS for d in DATASETS} and key not in seen and row['architecture']==arch
          and row['regime']=='supervised' and int(row['budget_pct'])==100,f'{arch}: invalid score identity {key}')
  seen.add(key)
  run=RUNS[arch]/f'seed{seed}'/dataset
  summary=json.loads((run/'run_summary.json').read_text())
  ckpt=sha256_file(run/'best_model.pt')
  require(summary['architecture']==arch and summary['seed']==seed and summary['dataset']==dataset
          and summary['budget_pct']==100 and summary['regime']=='supervised' and summary['precision']==PRECISION
          and summary['split_sha256']==splits[seed,dataset][0] and summary['checkpoint_sha256']==ckpt
          and row['checkpoint_sha256']==ckpt,f'{arch}: training/score provenance mismatch {key}')
  metadata.append(dict(architecture=NAMES[arch],context='in_domain',budget=100,seed=seed,source=dataset,target=dataset,
    arm='supervised',protocol_sha256=PROTOCOL_SHA,results_sha256=entries['metrics.csv'],precision=PRECISION,
    phase1_epochs=5,phase2_epochs=20,phase1_adam_steps=summary['phase1_actual_adam_steps'],
    phase2_adam_steps=summary['phase2_actual_adam_steps'],source_split_sha256=splits[key][0],
    target_split_sha256=splits[key][0],target_test_ids_sha256=splits[key][1],checkpoint_sha256=ckpt,
    score_checkpoint_sha256=ckpt,sampler='weighted',checkpoint_selection=SELECTION,status='complete',
    raw_score_sha256=entries[f'scores/seed{seed}/{dataset}.npz']))
 return folder/'metrics.csv',metadata

def main():
 cli=argparse.ArgumentParser(description=__doc__)
 cli.add_argument('--config',type=Path,required=True)
 cli.add_argument('--output',type=Path,required=True)
 args=cli.parse_args();base=args.config.resolve().parent;out=args.output.resolve()
 require(not out.exists() and not out.is_relative_to(EVAL),'Choose a new output directory')
 config=json.loads(args.config.read_text())
 for key in ('release','protocol'):config[key]=str((base/config[key]).resolve())
 for item in config['inputs']:
  for key in ('results','metadata'):item[key]=str((base/item[key]).resolve())
 splits=frozen_splits(Path(config['release']))
 prepared={arch:source(arch,splits) for arch in NAMES}
 out.mkdir(parents=True)
 for arch,(metrics,metadata) in prepared.items():
  path=out/f'{NAMES[arch]}_100pct_in_domain_metadata.csv'
  with path.open('x',newline='') as handle:
   writer=csv.DictWriter(handle,fieldnames=list(metadata[0]));writer.writeheader();writer.writerows(metadata)
  config['inputs'].append(dict(architecture=NAMES[arch],context='in_domain',format='supervised',results=str(metrics),
    metadata=path.name,columns={'source':'dataset'},metrics={'auc':'auc','ap':'ap','f1_zeroshot':'f1_zeroshot'}))
 config['notes']=[n for n in config.get('notes',[]) if 'No compatible source-test scores' not in n]
 (out/'inputs.json').write_text(json.dumps(config,indent=2)+'\n')

if __name__=='__main__':main()
