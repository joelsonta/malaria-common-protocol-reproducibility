#!/usr/bin/env python3
"""Evaluate the frozen supervised 100% checkpoints on their own test splits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

import evaluate_100 as ref

OUT = ref.HERE / 'in_domain_100'


def digest(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save(path: Path, fields: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.stem + '.', suffix='.npz', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            np.savez_compressed(handle, **fields)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def worker(arch: str, seed: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.backends.cudnn.benchmark = True
    training = (ref.RELEASE / 'code' / 'frozen' / f'malaria_seed{seed}' / 'training'
                if arch == 'convnext' else
                ref.ROOT / 'resnet18_fixmatch_sham_v1.0.0' / 'workspaces' / f'seed{seed}' / 'training')
    sys.path.insert(0, str(training))
    import train_baseline as tb
    import train_v2b as v
    import train_v2b_fixmatch as fm
    _, _, transform = fm.build_augmentations()

    class NamedEval(Dataset):
        def __init__(self, frame, dataset):
            self.frame = frame.reset_index(drop=True)
            self.base = v.EvalDataset(self.frame, ref.IMAGES / dataset / 'images', transform)
            self.dataset = dataset
        def __len__(self):
            return len(self.frame)
        def __getitem__(self, index):
            image, label = self.base[index]
            return image, label, f"{self.dataset}:{self.frame.iloc[index]['filename']}"

    contracts = {dataset: ref.split(seed, dataset) for dataset in ref.DATASETS}
    for dataset, contract in contracts.items():
        info = ref.check_run(arch, seed, dataset, contract)
        source_path = ref.out_dir(arch) / 'source_validation' / f'seed{seed}' / f'{dataset}.npz'
        source_id = ref.identity(arch, seed, dataset, dataset, info['sha256'],
                                 contract['sha256'], contract['sha256'])
        source = ref.read_npz(source_path)
        ref.validate_predictions(source, contract, ('val',), source_id)
        source_threshold = ref.threshold_f1(source['val_labels'], source['val_probs'])
        identity = dict(source_id, source_threshold=source_threshold,
                        source_validation_sha256=digest(source_path),
                        evaluation_code_sha256=digest(Path(__file__)))
        path = OUT / arch / 'scores' / f'seed{seed}' / f'{dataset}.npz'
        if path.exists():
            data = ref.read_npz(path)
            ref.validate_predictions(data, contract, ('test',), identity)
            print(f'SKIP verified {arch} seed{seed} {dataset}', flush=True)
            continue
        model = tb.build_model()
        model.load_state_dict(torch.load(info['checkpoint'], map_location=tb.DEVICE,
                                         weights_only=True), strict=True)
        model.eval()
        loader = DataLoader(NamedEval(contract['frames']['test'], dataset), batch_size=64,
                            shuffle=False, num_workers=0, pin_memory=True)
        ids, labels, probabilities = [], [], []
        with torch.no_grad():
            for images, batch_labels, batch_ids in loader:
                images = images.to(tb.DEVICE)
                views = v.tta_views(images)
                if len(views) != 11:
                    raise ValueError('Expected 11 TTA views')
                acc = torch.zeros(images.size(0), device=tb.DEVICE)
                for view in views:
                    acc += torch.softmax(model(view), dim=1)[:, 1]
                ids.extend(batch_ids)
                labels.extend(batch_labels.numpy())
                probabilities.extend((acc / 11).cpu().numpy())
        data = {key: np.array(value) for key, value in identity.items()}
        data.update(test_ids=np.asarray(ids), test_labels=np.asarray(labels, dtype=np.int8),
                    test_probs=np.asarray(probabilities, dtype=np.float32))
        ref.validate_predictions(data, contract, ('test',), identity)
        save(path, data)
        print(f'DONE {arch} seed{seed} {dataset}: {len(ids)} test images', flush=True)
        del model
        torch.cuda.empty_cache()


def verify(arch: str) -> None:
    rows, manifest = [], []
    code_hash = digest(Path(__file__))
    for seed in ref.SEEDS:
        for dataset in ref.DATASETS:
            contract = ref.split(seed, dataset)
            info = ref.check_run(arch, seed, dataset, contract)
            source_path = ref.out_dir(arch) / 'source_validation' / f'seed{seed}' / f'{dataset}.npz'
            source_id = ref.identity(arch, seed, dataset, dataset, info['sha256'],
                                     contract['sha256'], contract['sha256'])
            source = ref.read_npz(source_path)
            ref.validate_predictions(source, contract, ('val',), source_id)
            threshold = ref.threshold_f1(source['val_labels'], source['val_probs'])
            identity = dict(source_id, source_threshold=threshold,
                            source_validation_sha256=digest(source_path),
                            evaluation_code_sha256=code_hash)
            path = OUT / arch / 'scores' / f'seed{seed}' / f'{dataset}.npz'
            data = ref.read_npz(path)
            ref.validate_predictions(data, contract, ('test',), identity)
            labels, probabilities = data['test_labels'], data['test_probs']
            rows.append(dict(architecture=arch, seed=seed, dataset=dataset, budget_pct=100,
                             regime='supervised', n_test=len(labels),
                             auc=roc_auc_score(labels, probabilities),
                             ap=average_precision_score(labels, probabilities),
                             f1_zeroshot=f1_score(labels, probabilities >= threshold, zero_division=0),
                             source_threshold=threshold, checkpoint_sha256=info['sha256']))
            manifest.append(f'{digest(path)}  {path.relative_to(OUT / arch)}')
    base = OUT / arch
    actual = set((base / 'scores').rglob('*.npz'))
    if len(actual) != 20:
        raise ValueError(f'Expected 20 source-test score files, found {len(actual)}')
    metrics_path = base / 'metrics.csv'
    if metrics_path.exists():
        raise FileExistsError(metrics_path)
    with metrics_path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest.append(f'{digest(metrics_path)}  metrics.csv')
    (base / 'SHA256SUMS').write_text('\n'.join(sorted(manifest)) + '\n')
    print(f'PASS {arch}: 20/20 source-test evaluations, metrics and SHA-256 manifest', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', choices=('convnext', 'resnet'), required=True)
    parser.add_argument('--seed', type=int, choices=ref.SEEDS)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        verify(args.arch)
    elif args.seed is not None:
        worker(args.arch, args.seed)
    else:
        ref.preflight(args.arch)
        for seed in ref.SEEDS:
            subprocess.run([sys.executable, __file__, '--arch', args.arch, '--seed', str(seed)], check=True)
        verify(args.arch)


if __name__ == '__main__':
    main()
