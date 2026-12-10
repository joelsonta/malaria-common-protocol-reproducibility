#!/usr/bin/env python3
"""Audit 240 new ID-linked ResNet scores against frozen splits and previous NPZs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import crossdomain as study

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-5


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prior_score(seed, source, target, budget, arm):
    root = (HERE.parent / 'resnet18_nih_weighted_crossdomain_2026-12-09' / 'results'
            if source == 'nih' else study.ORIGINAL / 'crossdomain_results')
    return root / 'scores' / f'seed{seed}' / arm / f'{source}_to_{target}_{budget}pct.npz'


def main():
    rows, metrics, files = [], [], []
    code_sha = sha(HERE / 'crossdomain.py')
    expected_paths = set()
    for seed in study.SEEDS:
        contracts = {dataset: study.split_contract(seed, dataset) for dataset in study.DATASETS}
        for source in study.DATASETS:
            for budget in study.BUDGETS:
                for arm in study.ARMS:
                    checkpoint = study.checkpoint(seed, source, budget, arm)
                    checkpoint_sha = sha(checkpoint)
                    threshold = study.source_threshold(seed, source, budget, arm, contracts[source])
                    for target in study.DATASETS:
                        if target == source:
                            continue
                        path = study.scores_path(seed, source, target, budget, arm)
                        expected_paths.add(path)
                        contract = contracts[target]
                        if not study.valid_scores(path, contract['val'], contract['test'],
                                                  contract['val_ids'], contract['test_ids'],
                                                  threshold, checkpoint_sha, code_sha,
                                                  f'seed{seed}/{source}/val'):
                            raise ValueError(f'New score missing or invalid: {path}')
                        with np.load(path, allow_pickle=False) as new:
                            current = {key: new[key].copy() for key in
                                       ('val_labels', 'val_probs', 'val_ids', 'test_labels',
                                        'test_probs', 'test_ids')}
                        old_path = prior_score(seed, source, target, budget, arm)
                        with np.load(old_path, allow_pickle=False) as old:
                            old_has_ids = all(f'{part}_ids' in old.files for part in ('val', 'test'))
                            deltas = {}
                            for split in ('val', 'test'):
                                if not np.array_equal(old[f'{split}_labels'], current[f'{split}_labels']):
                                    raise ValueError(f'Old label order differs: {old_path}/{split}')
                                if f'{split}_ids' in old.files and not np.array_equal(
                                        old[f'{split}_ids'], current[f'{split}_ids']):
                                    raise ValueError(f'Old IDs differ: {old_path}/{split}')
                                old_probs = old[f'{split}_probs']
                                new_probs = current[f'{split}_probs']
                                if old_probs.shape != new_probs.shape or not np.isfinite(old_probs).all():
                                    raise ValueError(f'Invalid old scores: {old_path}/{split}')
                                delta = np.abs(old_probs.astype(np.float64) - new_probs.astype(np.float64))
                                deltas[split] = (float(delta.max()), int(np.count_nonzero(delta > TOLERANCE)))
                        labels, probs = current['test_labels'], current['test_probs']
                        metrics.append(dict(seed=seed, source=source, target=target,
                                            budget_pct=budget, arm=arm, n_test=len(labels),
                                            auc=roc_auc_score(labels, probs),
                                            ap=average_precision_score(labels, probs),
                                            f1_zeroshot=f1_score(labels, probs >= threshold, zero_division=0),
                                            checkpoint_sha256=checkpoint_sha,
                                            target_split_sha256=contract['split_csv_sha256'],
                                            target_test_ids_sha256=contract['test_ids_sha256']))
                        rows.append(dict(seed=seed, source=source, target=target, budget_pct=budget,
                                         arm=arm, old_score=str(old_path), new_score=str(path),
                                         old_has_ids=old_has_ids,
                                         val_max_abs_delta=deltas['val'][0],
                                         val_outside_tolerance=deltas['val'][1],
                                         test_max_abs_delta=deltas['test'][0],
                                         test_outside_tolerance=deltas['test'][1]))
                        files.append(path)
    actual = set((study.OUT / 'scores').rglob('*.npz'))
    if expected_paths != actual or len(rows) != 240:
        raise ValueError(f'Expected exactly 240 scores; missing {len(expected_paths-actual)}, extra {len(actual-expected_paths)}')
    out = study.OUT
    for name, data in (('old_vs_new.csv', rows), ('new_metrics.csv', metrics)):
        path = out / name
        if path.exists():
            raise FileExistsError(path)
        with path.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        files.append(path)
    n = sum(row['val_outside_tolerance'] + row['test_outside_tolerance'] for row in rows)
    report = dict(score_files=len(rows), tolerance=TOLERANCE, values_outside_tolerance=n,
                  max_abs_delta=max(max(row['val_max_abs_delta'], row['test_max_abs_delta']) for row in rows),
                  status='REVIEW_REQUIRED' if n else 'PASS',
                  note='Old ResNet non-NIH NPZs lack image IDs; their comparison uses the frozen label order. NIH previously used cudnn.benchmark=True.')
    report_path = out / 'comparison_report.json'
    if report_path.exists():
        raise FileExistsError(report_path)
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    files.append(report_path)
    manifest = out / 'SHA256SUMS'
    if manifest.exists():
        raise FileExistsError(manifest)
    manifest.write_text(''.join(f'{sha(file)}  {file.relative_to(out)}\n' for file in sorted(files)))
    print(json.dumps(report, indent=2), flush=True)
    if n:
        raise SystemExit('Differences exceed 1e-5. Review old_vs_new.csv before downstream analyses.')


if __name__ == '__main__':
    main()
