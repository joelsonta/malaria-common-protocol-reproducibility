#!/usr/bin/env python3
"""Evaluate the frozen supervised 100% checkpoints; never trains a model."""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
RELEASE = ROOT / "malaria_ssl_budget_matched_reproducibility-v1.0.0"
IMAGES = ROOT / "malaria-data-v1.0.0" / "processing" / "data_processed"
CONVNEXT_RUNS = ROOT / "fullbudget_100pct_preparation_2026-12-03" / "runs" / "convnext"
RESNET_RUNS = (ROOT / "resnet18_second_pc_import_2026-12-08" / "outputs"
               / "100pct_supervised" / "resnet18_100pct_supervised_outputs" / "runs" / "resnet")
SEEDS = (42, 2024, 123, 314, 7)
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
PREPROCESS = {"rgb": True, "resize": [224, 224],
              "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
              "tta_views": 11, "tta_aggregation": "mean_softmax_infected", "cudnn_benchmark": True}


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_dir(arch: str, seed: int, source: str) -> Path:
    return (CONVNEXT_RUNS if arch == "convnext" else RESNET_RUNS) / f"seed{seed}" / source


def out_dir(arch: str) -> Path:
    return HERE / arch


def split(seed: int, dataset: str) -> dict:
    path = RELEASE / "data" / "splits" / f"seed{seed}" / dataset / "annotations.csv.gz"
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    df = pd.read_csv(io.BytesIO(raw))
    df = df[df.label.isin([0, 1])]
    frames = {part: df[df.split == part].reset_index(drop=True) for part in ("train", "val", "test")}
    result = {"sha256": hashlib.sha256(raw).hexdigest(), "frames": frames}
    for part in ("val", "test"):
        frame = frames[part]
        ids = [f"{dataset}:{name}" for name in frame.filename]
        if not ids or len(ids) != len(set(ids)) or set(frame.label.unique()) != {0, 1}:
            raise ValueError(f"Invalid frozen IDs or binary labels: seed{seed}/{dataset}/{part}")
        image_dir = IMAGES / dataset / "images"
        missing = [name for name in frame.filename if not (image_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} images: seed{seed}/{dataset}/{part}")
    return result


def check_run(arch: str, seed: int, source: str, contract: dict) -> dict:
    folder = run_dir(arch, seed, source)
    summary = json.loads((folder / "run_summary.json").read_text())
    checkpoint = folder / "best_model.pt"
    expected_steps = math.ceil(len(contract["frames"]["train"]) / 16)
    expected = {"architecture": arch, "seed": seed, "dataset": source,
                "budget_pct": 100, "regime": "supervised", "n_unlabeled": 0,
                "n_labeled": len(contract["frames"]["train"]),
                "phase1_actual_adam_steps": 5 * expected_steps,
                "phase2_actual_adam_steps": 20 * expected_steps,
                "precision": "cuda_bfloat16_no_grad_scaler",
                "split_sha256": contract["sha256"], "checkpoint_sha256": sha(checkpoint)}
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"100% run mismatch: {folder}/{key}: {summary.get(key)} != {value}")
    if not 1 <= int(summary["best_epoch"]) <= 25:
        raise ValueError(f"Invalid selected epoch: {folder}")
    return {"checkpoint": checkpoint, "sha256": expected["checkpoint_sha256"],
            "summary": summary}


def preflight(arch: str) -> None:
    n = 0
    for seed in SEEDS:
        contracts = {dataset: split(seed, dataset) for dataset in DATASETS}
        for source in DATASETS:
            check_run(arch, seed, source, contracts[source])
            n += 1
    print(f"PASS {arch}: {n}/20 checkpoints, summaries, Adam steps, frozen splits and target images", flush=True)


def threshold_f1(labels: np.ndarray, probs: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    if not len(thresholds):
        return 0.5
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros(len(thresholds)), where=(precision[:-1] + recall[:-1]) > 0)
    return float(thresholds[np.argmax(f1)])


def save_npz(path: Path, **arrays: object) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def validate_predictions(data: dict, contract: dict, parts: tuple[str, ...], identity: dict) -> None:
    if set(data) != set(identity) | {f"{part}_{name}" for part in parts
                                    for name in ("ids", "labels", "probs")}:
        raise ValueError("Unexpected prediction fields")
    for key, expected in identity.items():
        if str(data[key]) != str(expected):
            raise ValueError(f"Prediction provenance mismatch: {key}")
    for part in parts:
        frame = contract["frames"][part]
        ids = np.asarray([f"{identity['target']}:{name}" for name in frame.filename])
        labels = frame.label.to_numpy(dtype=np.int64)
        probs = data[f"{part}_probs"]
        if not np.array_equal(data[f"{part}_ids"], ids) or not np.array_equal(data[f"{part}_labels"], labels):
            raise ValueError(f"Frozen image ID/label/order mismatch: {part}")
        if len(probs) != len(ids) or not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
            raise ValueError(f"Invalid probabilities: {part}")


def identity(arch: str, seed: int, source: str, target: str, ckpt_sha: str,
             source_split_sha: str, target_split_sha: str) -> dict:
    return {"architecture": arch, "seed": seed, "source": source, "target": target,
            "checkpoint_sha256": ckpt_sha, "source_split_sha256": source_split_sha,
            "target_split_sha256": target_split_sha,
            "code_sha256": sha(Path(__file__)),
            "preprocessing_json": json.dumps(PREPROCESS, sort_keys=True),
            "source_validation_id": f"seed{seed}/{source}/val"}


def seed_worker(arch: str, seed: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this evaluation")
    torch.backends.cudnn.benchmark = True
    training = ((RELEASE / "code" / "frozen" / f"malaria_seed{seed}" / "training") if arch == "convnext"
                else (ROOT / "resnet18_fixmatch_sham_v1.0.0" / "workspaces" / f"seed{seed}" / "training"))
    sys.path.insert(0, str(training))
    import train_baseline as tb
    import train_v2b as v
    import train_v2b_fixmatch as fm

    class NamedEval(Dataset):
        def __init__(self, frame: pd.DataFrame, dataset: str, transform: object):
            self.frame = frame.reset_index(drop=True)
            self.base = v.EvalDataset(self.frame, IMAGES / dataset / "images", transform)
            self.dataset = dataset
        def __len__(self):
            return len(self.frame)
        def __getitem__(self, index: int):
            image, label = self.base[index]
            return image, label, f"{self.dataset}:{self.frame.iloc[index]['filename']}"

    @torch.no_grad()
    def infer(model: torch.nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ids, labels, probs = [], [], []
        model.eval()
        for images, batch_labels, batch_ids in loader:
            images = images.to(tb.DEVICE)
            views = v.tta_views(images)
            if len(views) != 11:
                raise ValueError("Expected 11 frozen TTA views")
            acc = torch.zeros(images.size(0), device=tb.DEVICE)
            for view in views:
                acc += torch.softmax(model(view), dim=1)[:, 1]
            acc /= len(views)
            ids.extend(batch_ids)
            labels.extend(batch_labels.numpy())
            probs.extend(acc.cpu().numpy())
        return np.asarray(ids), np.asarray(labels, dtype=np.int8), np.asarray(probs, dtype=np.float32)

    contracts = {dataset: split(seed, dataset) for dataset in DATASETS}
    _, _, eval_transform = fm.build_augmentations()
    loaders = {(dataset, part): DataLoader(NamedEval(contracts[dataset]["frames"][part], dataset,
                                                  eval_transform), batch_size=64, shuffle=False,
                                           num_workers=0, pin_memory=True)
               for dataset in DATASETS for part in ("val", "test")}
    for source in DATASETS:
        info = check_run(arch, seed, source, contracts[source])
        model = tb.build_model()
        model.load_state_dict(torch.load(info["checkpoint"], map_location=tb.DEVICE, weights_only=True), strict=True)
        model.eval()
        source_path = out_dir(arch) / "source_validation" / f"seed{seed}" / f"{source}.npz"
        source_id = identity(arch, seed, source, source, info["sha256"],
                             contracts[source]["sha256"], contracts[source]["sha256"])
        if source_path.exists():
            source_data = read_npz(source_path)
            validate_predictions(source_data, contracts[source], ("val",), source_id)
        else:
            ids, labels, probs = infer(model, loaders[source, "val"])
            source_data = {**{key: np.array(value) for key, value in source_id.items()},
                           "val_ids": ids, "val_labels": labels, "val_probs": probs}
            validate_predictions(source_data, contracts[source], ("val",), source_id)
            save_npz(source_path, **source_data)
        threshold = threshold_f1(source_data["val_labels"], source_data["val_probs"])
        for target in DATASETS:
            if target == source:
                continue
            path = out_dir(arch) / "scores" / f"seed{seed}" / f"{source}_to_{target}.npz"
            target_id = identity(arch, seed, source, target, info["sha256"],
                                 contracts[source]["sha256"], contracts[target]["sha256"])
            target_id["source_threshold"] = threshold
            target_id["source_validation_sha256"] = sha(source_path)
            if path.exists():
                validate_predictions(read_npz(path), contracts[target], ("val", "test"), target_id)
                print(f"SKIP verified {arch} seed{seed} {source}->{target}", flush=True)
                continue
            data = {key: np.array(value) for key, value in target_id.items()}
            for part in ("val", "test"):
                ids, labels, probs = infer(model, loaders[target, part])
                data.update({f"{part}_ids": ids, f"{part}_labels": labels, f"{part}_probs": probs})
            validate_predictions(data, contracts[target], ("val", "test"), target_id)
            save_npz(path, **data)
            print(f"DONE {arch} seed{seed} {source}->{target}: "
                  f"{len(data['val_ids'])} val, {len(data['test_ids'])} test", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def verify(arch: str) -> None:
    rows = []
    expected = set()
    for seed in SEEDS:
        contracts = {dataset: split(seed, dataset) for dataset in DATASETS}
        for source in DATASETS:
            info = check_run(arch, seed, source, contracts[source])
            source_path = out_dir(arch) / "source_validation" / f"seed{seed}" / f"{source}.npz"
            expected.add(source_path)
            source_id = identity(arch, seed, source, source, info["sha256"],
                                 contracts[source]["sha256"], contracts[source]["sha256"])
            source_data = read_npz(source_path)
            validate_predictions(source_data, contracts[source], ("val",), source_id)
            threshold = threshold_f1(source_data["val_labels"], source_data["val_probs"])
            for target in DATASETS:
                if target == source:
                    continue
                path = out_dir(arch) / "scores" / f"seed{seed}" / f"{source}_to_{target}.npz"
                expected.add(path)
                target_id = identity(arch, seed, source, target, info["sha256"],
                                     contracts[source]["sha256"], contracts[target]["sha256"])
                target_id["source_threshold"] = threshold
                target_id["source_validation_sha256"] = sha(source_path)
                data = read_npz(path)
                validate_predictions(data, contracts[target], ("val", "test"), target_id)
                y, p = data["test_labels"], data["test_probs"]
                rows.append({"architecture": arch, "seed": seed, "source": source, "target": target,
                             "budget_pct": 100, "n_test": len(y), "auc": roc_auc_score(y, p),
                             "ap": average_precision_score(y, p),
                             "f1_zeroshot": f1_score(y, p >= threshold, zero_division=0),
                             "source_threshold": threshold, "checkpoint_sha256": info["sha256"]})
    actual = set((out_dir(arch) / "scores").rglob("*.npz")) | set((out_dir(arch) / "source_validation").rglob("*.npz"))
    if actual != expected or len(rows) != 60:
        raise ValueError(f"Expected 60 target scores and 20 source validations; missing={len(expected-actual)}, extra={len(actual-expected)}")
    path = out_dir(arch) / "metrics.csv"
    if path.exists():
        raise FileExistsError(path)
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = out_dir(arch) / "SHA256SUMS"
    if manifest.exists():
        raise FileExistsError(manifest)
    with manifest.open("x") as handle:
        for file in sorted(expected | {path}):
            handle.write(f"{sha(file)}  {file.relative_to(out_dir(arch))}\n")
    print(f"PASS {arch}: 60/60 cross-domain scores, 20/20 source validations; manifest and metrics written", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("convnext", "resnet"), required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if sum((args.check, args.run, args.verify)) != 1:
        parser.error("Choose exactly one of --check, --run, --verify")
    if args.check:
        preflight(args.arch)
    elif args.verify:
        verify(args.arch)
    elif args.seed is not None:
        seed_worker(args.arch, args.seed)
    else:
        for seed in SEEDS:
            subprocess.run([sys.executable, __file__, "--arch", args.arch,
                            "--run", "--seed", str(seed)], check=True)


if __name__ == "__main__":
    main()
