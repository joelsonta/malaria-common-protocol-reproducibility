"""Read-only preflight by default; --execute explicitly starts training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import numpy as np
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
RELEASE = HERE / "reference_release_v1.0.0"
SEEDS = (7, 42, 123, 314, 2024)
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
BUDGETS = (3, 5, 7)
ARMS = (("fixmatch", "train_v2b_fixmatch.py", "runs_v2b_fixmatch"),
        ("sham", "train_v2b_sham.py", "runs_sham_fixmatch"))
WEIGHT = HERE / "cache" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
WEIGHT_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def preflight(seed: int, dataset: str, budget: int) -> tuple[Path, dict]:
    workspace = HERE / "workspaces" / f"seed{seed}"
    csv_path = workspace / "data_processed" / dataset / "annotations.csv"
    gz_path = RELEASE / "data" / "splits" / f"seed{seed}" / dataset / "annotations.csv.gz"
    if not csv_path.exists():
        raise RuntimeError(f"Missing staged CSV: {csv_path}; run prepare.py")
    import gzip
    with gzip.open(gz_path, "rb") as handle:
        expected = handle.read()
    actual = csv_path.read_bytes()
    if digest(actual) != digest(expected):
        raise RuntimeError(f"Staged CSV differs from v1.0.0 split: {csv_path}")
    rows = list(csv.DictReader(actual.decode("utf-8-sig").splitlines()))
    counts = Counter()
    images = workspace / "data_processed" / dataset / "images"
    if not images.is_dir():
        raise RuntimeError(f"Missing image directory: {images}")
    missing = []
    for row in rows:
        if not (images / row["filename"]).is_file():
            missing.append(row["filename"])
        if row["label"] not in ("0", "1"):
            counts["excluded"] += 1
            continue
        split = row["split"]
        if split == "train":
            tier = int(row["label_tier"])
            counts["labeled" if tier <= budget else "unlabeled"] += 1
        elif split in ("val", "test"):
            counts[split] += 1
        else:
            raise RuntimeError(f"Unexpected split {split!r}")
    if missing:
        raise RuntimeError(f"{len(missing)} image files missing; first: {missing[:3]}")
    if not counts["labeled"] or not counts["unlabeled"]:
        raise RuntimeError("Labeled or unlabeled pool is empty")
    # Frozen code: 5 head-only epochs, then 20 full epochs over the unlabeled pool.
    counts["phase1_updates"] = 5 * math.ceil(counts["labeled"] / 16)
    counts["phase2_updates"] = 20 * math.ceil(counts["unlabeled"] / 32)
    counts["total_updates"] = counts["phase1_updates"] + counts["phase2_updates"]
    return workspace, dict(counts)


def verify_pair(workspace: Path, dataset: str, budget: int, counts: dict) -> None:
    lengths = []
    for arm, _, directory in ARMS:
        output = workspace / "training" / directory / f"{dataset}_{budget}pct"
        summary_path = output / "run_summary.json"
        if not summary_path.is_file():
            raise RuntimeError(f"{arm} did not produce run_summary.json: {output}")
        summary = json.loads(summary_path.read_text())
        if summary.get("precision") != "cuda_bfloat16_no_grad_scaler":
            raise RuntimeError(f"{arm} precision is not the audited bf16 protocol")
        for phase in ("phase1", "phase2"):
            key = f"{phase}_updates"
            if summary[key] != counts[key]:
                raise RuntimeError(f"{arm} {key}: actual {summary[key]}, expected {counts[key]}")
        with (output / "history.csv").open(newline="") as handle:
            history = list(csv.DictReader(handle))
        phases = Counter(row["phase"] for row in history)
        if phases != {"phase1": 5, "phase2": 20}:
            raise RuntimeError(f"{arm} epoch schedule differs: {phases}")
        if not all(math.isfinite(float(row["train_loss"])) and
                   math.isfinite(float(row["val_auc"])) for row in history):
            raise RuntimeError(f"{arm} non-finite loss or validation AUC")
        with np.load(output / "raw_scores_tta.npz", allow_pickle=False) as scores:
            for split in ("val", "test"):
                labels, probs = scores[f"{split}_labels"], scores[f"{split}_probs"]
                if len(labels) != counts[split] or len(probs) != counts[split]:
                    raise RuntimeError(f"{arm} wrong {split} score count")
                if not np.isfinite(probs).all():
                    raise RuntimeError(f"{arm} non-finite {split} scores")
        lengths.append(tuple(sorted(phases.items())))
    if lengths[0] != lengths[1]:
        raise RuntimeError("FixMatch and sham epoch schedules differ")
    print(f"Verified pair: {dataset}, {budget}% (5 + 20 epochs in each arm)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    parser.add_argument("--all", action="store_true", help="All 60 mid-budget pairs")
    parser.add_argument("--execute", action="store_true", help="Start training")
    args = parser.parse_args()
    if args.all:
        if any(x is not None for x in (args.seed, args.dataset, args.budget)):
            parser.error("--all cannot be combined with an individual selection")
        selections = [(s, d, b) for s in SEEDS for d in DATASETS for b in BUDGETS]
    else:
        if None in (args.seed, args.dataset, args.budget):
            parser.error("Provide --seed, --dataset and --budget, or --all")
        selections = [(args.seed, args.dataset, args.budget)]
    from postcheck import check_code, verify_pair_full
    check_code(HERE, selections)
    if args.execute:
        if not WEIGHT.is_file():
            parser.error(f"Missing verified ImageNet ResNet-18 weights: {WEIGHT}")
        if digest(WEIGHT.read_bytes()) != WEIGHT_SHA256:
            parser.error(f"ImageNet weight SHA-256 mismatch: {WEIGHT}")
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; refusing an accidental CPU campaign")
        if not torch.cuda.is_bf16_supported():
            parser.error("CUDA bfloat16 is unavailable on this GPU")
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    for seed, dataset, budget in selections:
        workspace, counts = preflight(seed, dataset, budget)
        print(f"seed={seed} dataset={dataset} budget={budget}% {counts}", flush=True)
        if not args.execute:
            continue
        env = os.environ.copy()
        env["TORCH_HOME"] = str(HERE / "cache")
        for arm, script, directory in ARMS:
            output = workspace / "training" / directory / f"{dataset}_{budget}pct"
            if (output / "run_summary.json").exists():
                print(f"Already completed: {arm} {output}", flush=True)
                continue
            if output.exists():
                raise RuntimeError(f"Incomplete run directory; inspect before retry: {output}")
            print(f"START {arm}: seed={seed} {dataset} {budget}%", flush=True)
            subprocess.run([sys.executable, script, dataset, str(budget)],
                           cwd=workspace / "training", env=env, check=True)
            if not (output / "run_summary.json").is_file():
                raise RuntimeError(f"Frozen script returned without a summary: {output}")
        verify_pair(workspace, dataset, budget, counts)
        verify_pair_full(HERE, workspace, dataset, budget, counts)


if __name__ == "__main__":
    main()
