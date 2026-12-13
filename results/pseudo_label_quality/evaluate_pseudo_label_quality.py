#!/usr/bin/env python3
"""GPU inference for retained FixMatch checkpoints on their unlabeled train pools.

No training is performed. Each run gets atomic per-image predictions and a
summary, so an interrupted campaign can resume without overwriting completed
outputs. The weak augmentation and 0.95 confidence threshold match FixMatch.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import convnext_tiny, resnet18

SEEDS = (7, 42, 123, 314, 2024)
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
BUDGETS = (1, 3, 5, 7, 10)
TAU = 0.95
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PRED_FIELDS = ["architecture", "dataset", "budget_pct", "seed", "image_id",
               "label_true", "pseudo_label", "confidence", "accepted",
               "checkpoint_sha256", "split_sha256", "source_history_sha256"]
SUMMARY_FIELDS = ["architecture", "dataset", "budget_pct", "seed", "checkpoint_sha256",
                  "split_sha256", "history_sha256", "n_unlabeled", "n_accepted",
                  "acceptance_rate_image_weighted", "n_accepted_pred_0", "n_accepted_pred_1",
                  "n_pseudo_pred_0", "n_pseudo_pred_1", "acceptance_rate_pred_0",
                  "acceptance_rate_pred_1",
                  "precision_accepted_overall", "precision_accepted_pred_0",
                  "precision_accepted_pred_1", "acceptance_rate_true_0",
                  "acceptance_rate_true_1", "mean_confidence_all", "mean_confidence_accepted",
                  "confidence_histogram_json", "wall_seconds"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class WeakImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_dir: Path, transform):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        with Image.open(self.image_dir / str(row.filename)) as im:
            image = self.transform(im.convert("RGB"))
        return image, int(row.label), str(row.filename)


def weak_transform(size: int):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def build_model(architecture: str, device):
    if architecture == "ResNet-18":
        model = resnet18(weights=None)
        model.fc = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 2))
    else:
        model = convnext_tiny(weights=None)
        model.classifier[2] = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 2))
    return model.to(device)


def dataset_image_dir(root: Path, seed: int, dataset: str) -> Path:
    # This is the staged image tree used by the retained ConvNeXt workers and
    # ResNet checkpoints. The pinned annotations are separately hash-checked.
    return (root / "resnet18_fixmatch_sham_v1.0.0" / "workspaces" / f"seed{seed}"
            / "data_processed" / dataset / "images")


def resnet_checkpoints(root: Path):
    repo = root / "malaria_common_protocol_reproducibility"
    specifications = [
        (repo / "raw_predictions/resnet18_1_10_false/checkpoint_manifest.csv", root, {1, 10}),
        (repo / "raw_predictions/resnet18_3_5_7_false/checkpoint_manifest.csv",
         root / "resnet18_second_pc_import_2026-12-08", {3, 5, 7}),
    ]
    runs = []
    for manifest, base, budgets in specifications:
        for row in csv.DictReader(manifest.open(newline="", encoding="utf-8")):
            if row["arm"] != "fixmatch":
                continue
            seed, dataset, budget = int(row["seed"]), row["source"], int(row["budget_pct"])
            if budget not in budgets:
                continue
            rel = Path(row["path"])
            cp = (root / rel.as_posix()[3:]).resolve() if base == root and rel.parts[0] == ".." else (base / rel).resolve()
            runs.append({"architecture": "ResNet-18", "dataset": dataset, "budget_pct": budget,
                         "seed": seed, "checkpoint": cp, "checkpoint_sha256": row["sha256"],
                         "history": cp.parent / "history.csv"})
    return runs


def convnext_checkpoints(root: Path):
    runs = []
    campaign = root / "convnext_resnet_matched_campaign_2026-11-28" / "pairs"
    pilot = root / "convnext_resnet_matched_pilot_2026-11-28" / "runs"
    mid = root / "convnext_common_midbudgets_2026-12-02" / "pairs"
    for budget in (1, 10):
        for seed in SEEDS:
            for dataset in DATASETS:
                run_dir = (pilot / "fixmatch" if (seed, dataset, budget) == (42, "iml", 1)
                           else campaign / f"seed{seed}" / f"{dataset}_{budget}pct" / "runs" / "fixmatch")
                summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
                runs.append({"architecture": "ConvNeXt-Tiny", "dataset": dataset,
                             "budget_pct": budget, "seed": seed,
                             "checkpoint": run_dir / "best_model.pt",
                             "checkpoint_sha256": summary["checkpoint_sha256"],
                             "history": run_dir / "history.csv"})
    for budget in (3, 5, 7):
        for seed in SEEDS:
            for dataset in DATASETS:
                run_dir = mid / f"seed{seed}" / f"{dataset}_{budget}pct" / "runs" / "fixmatch"
                summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
                runs.append({"architecture": "ConvNeXt-Tiny", "dataset": dataset,
                             "budget_pct": budget, "seed": seed,
                             "checkpoint": run_dir / "best_model.pt",
                             "checkpoint_sha256": summary["checkpoint_sha256"],
                             "history": run_dir / "history.csv"})
    return runs


def summarize(frame: pd.DataFrame, probs, accepted, pseudo, checkpoint_sha, split_sha, history_sha,
              arch, ds, budget, seed, elapsed):
    labels = frame["label"].to_numpy(dtype=int)
    n = len(labels); nacc = int(accepted.sum())
    precisions = {}
    pred_counts = {}
    pred_acceptance = {}
    for cls in (0, 1):
        m = accepted & (pseudo == cls)
        precisions[cls] = float((pseudo[m] == labels[m]).mean()) if m.any() else ""
        pred_counts[cls] = int((pseudo == cls).sum())
        pred_acceptance[cls] = float(m.sum() / pred_counts[cls]) if pred_counts[cls] else ""
    true_accept = {cls: float(accepted[labels == cls].mean()) if (labels == cls).any() else ""
                   for cls in (0, 1)}
    bins = [0, .5, .7, .8, .9, .95, .98, .99, 1.0000001]
    def histogram(values):
        return {f"{bins[i]:.2f}-{bins[i+1]:.2f}": int(((values >= bins[i]) & (values < bins[i+1])).sum())
                for i in range(len(bins)-1)}
    hist = {"all_pool": histogram(probs),
            "accepted_only": histogram(probs[accepted]),
            "predicted_class_0": histogram(probs[pseudo == 0]),
            "predicted_class_1": histogram(probs[pseudo == 1])}
    # confidence is max(P(class 0), P(class 1)); 'probs' above is confidence.
    return {"architecture": arch, "dataset": ds, "budget_pct": budget, "seed": seed,
            "checkpoint_sha256": checkpoint_sha, "split_sha256": split_sha,
            "history_sha256": history_sha, "n_unlabeled": n, "n_accepted": nacc,
            "acceptance_rate_image_weighted": nacc / n if n else "",
            "n_accepted_pred_0": int((accepted & (pseudo == 0)).sum()),
            "n_accepted_pred_1": int((accepted & (pseudo == 1)).sum()),
            "n_pseudo_pred_0": pred_counts[0], "n_pseudo_pred_1": pred_counts[1],
            "acceptance_rate_pred_0": pred_acceptance[0], "acceptance_rate_pred_1": pred_acceptance[1],
            "precision_accepted_overall": float((pseudo[accepted] == labels[accepted]).mean()) if nacc else "",
            "precision_accepted_pred_0": precisions[0], "precision_accepted_pred_1": precisions[1],
            "acceptance_rate_true_0": true_accept[0], "acceptance_rate_true_1": true_accept[1],
            "mean_confidence_all": float(probs.mean()),
            "mean_confidence_accepted": float(probs[accepted].mean()) if nacc else "",
            "confidence_histogram_json": json.dumps(hist, sort_keys=True), "wall_seconds": elapsed}


def atomic_gz_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tempname = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with gzip.open(tempname, "wt", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader(); writer.writerows(rows)
        os.replace(tempname, path)
    finally:
        if os.path.exists(tempname): os.unlink(tempname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiences-root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-runs", type=int, default=0, help="debug only; 0 means all 200")
    args = ap.parse_args()
    root, out = args.experiences_root.resolve(), args.output_dir.resolve()
    release = root / "malaria_common_protocol_reproducibility/malaria_ssl_budget_matched_reproducibility-v1.0.0"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda": raise RuntimeError("CUDA is required; refusing CPU fallback")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    runs = resnet_checkpoints(root) + convnext_checkpoints(root)
    keys = [(r["architecture"], r["dataset"], r["budget_pct"], r["seed"]) for r in runs]
    expected = {(a, d, b, s) for a in ("ResNet-18", "ConvNeXt-Tiny") for d in DATASETS for b in BUDGETS for s in SEEDS}
    if len(runs) != 200 or len(set(keys)) != 200 or set(keys) != expected:
        raise ValueError(f"checkpoint matrix mismatch: {len(runs)} runs, {len(set(keys))} unique")
    if args.limit_runs: runs = runs[:args.limit_runs]
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    print(f"CUDA={torch.cuda.get_device_name(0)}; jobs={len(runs)}; benchmark=False", flush=True)
    for nrun, run in enumerate(runs, 1):
        arch, ds, budget, seed = (run[k] for k in ("architecture", "dataset", "budget_pct", "seed"))
        cp, hist = run["checkpoint"], run["history"]
        expected_sha = run["checkpoint_sha256"]
        actual_sha = sha(cp)
        if actual_sha != expected_sha: raise ValueError(f"checkpoint SHA mismatch: {cp}")
        history_sha = sha(hist)
        pred_path = out / arch.lower().replace("-", "").replace(" ", "_") / f"{ds}_{budget}pct_seed{seed}.csv.gz"
        summary_path = pred_path.with_suffix(".summary.json")
        split_gz = release / "data" / "splits" / f"seed{seed}" / ds / "annotations.csv.gz"
        split_sha = sha(split_gz)
        if pred_path.exists() and summary_path.exists():
            meta = json.loads(summary_path.read_text(encoding="utf-8"))
            if meta.get("checkpoint_sha256") == actual_sha and meta.get("split_sha256") == split_sha and meta.get("history_sha256") == history_sha:
                summaries.append(meta); print(f"SKIP {nrun}/{len(runs)} {arch} {ds} {budget}% seed{seed}", flush=True); continue
            raise FileExistsError(f"Existing output has different provenance: {pred_path}")
        exact = gzip.open(split_gz, "rb").read()
        frame_all = pd.read_csv(io.BytesIO(exact))
        unlabeled = frame_all[(frame_all["label"].isin([0, 1])) & (frame_all["split"] == "train") & (frame_all["label_tier"] > budget)].copy()
        if unlabeled.empty or unlabeled["filename"].isna().any() or unlabeled["filename"].duplicated().any():
            raise ValueError(f"bad unlabeled split IDs for {seed}/{ds}/{budget}")
        image_dir = dataset_image_dir(root, seed, ds)
        missing = next((name for name in unlabeled["filename"] if not (image_dir / name).is_file()), None)
        if missing is not None: raise FileNotFoundError(image_dir / missing)
        transform = weak_transform(224)
        loader = DataLoader(WeakImageDataset(unlabeled, image_dir, transform), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)
        model = build_model(arch, device)
        state = torch.load(cp, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True); model.eval(); del state
        # Fixed per-run RNG seed makes this weak-view audit reproducible; it is
        # a fresh weak view, not a reconstruction of the historical minibatches.
        seed_audit = seed * 100000 + budget * 100 + DATASETS.index(ds) + (0 if arch == "ResNet-18" else 50000)
        torch.manual_seed(seed_audit); torch.cuda.manual_seed_all(seed_audit); random.seed(seed_audit)
        started = time.monotonic(); records = []; conf_all = []; pseudo_all = []; labels_all = []
        with torch.inference_mode():
            for images, labels, names in loader:
                images = images.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    probs = torch.softmax(model(images), dim=1)
                conf, pseudo = probs.max(dim=1)
                conf = conf.float().cpu().numpy(); pseudo = pseudo.cpu().numpy(); labels_np = labels.numpy()
                accepted = conf >= TAU
                conf_all.extend(conf.tolist()); pseudo_all.extend(pseudo.tolist()); labels_all.extend(labels_np.tolist())
                for image_id, y, pred, c, ok in zip(names, labels_np, pseudo, conf, accepted):
                    records.append({"architecture": arch, "dataset": ds, "budget_pct": budget, "seed": seed,
                                    "image_id": str(image_id), "label_true": int(y), "pseudo_label": int(pred),
                                    "confidence": format(float(c), ".9g"), "accepted": int(ok),
                                    "checkpoint_sha256": actual_sha, "split_sha256": split_sha,
                                    "source_history_sha256": history_sha})
                if len(records) % 4096 < args.batch_size:
                    print(f"  {arch}/{ds}/{budget}%/seed{seed}: {len(records)}/{len(unlabeled)} images", flush=True)
        elapsed = time.monotonic() - started
        if len(records) != len(unlabeled) or len({r["image_id"] for r in records}) != len(records):
            raise ValueError(f"missing/duplicate image predictions for {arch}/{ds}/{budget}/seed{seed}")
        c = torch.tensor(conf_all).numpy(); p = torch.tensor(pseudo_all).numpy(); y = torch.tensor(labels_all).numpy()
        accepted = c >= TAU
        summary = summarize(unlabeled.reset_index(drop=True), c, accepted, p, actual_sha, split_sha,
                            history_sha, arch, ds, budget, seed, elapsed)
        atomic_gz_csv(pred_path, records, PRED_FIELDS)
        tmp = summary_path.with_suffix(summary_path.suffix + ".tmp")
        tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, summary_path)
        summaries.append(summary)
        del model, loader, records, conf_all, pseudo_all, labels_all
        torch.cuda.empty_cache()
        print(f"DONE {nrun}/{len(runs)} {arch} {ds} {budget}% seed{seed}: n={len(unlabeled)} "
              f"accept={summary['acceptance_rate_image_weighted']:.4f} wall={elapsed/60:.1f} min", flush=True)
    summary_file = out / "pseudo_label_quality_summary.csv"
    with summary_file.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        w.writeheader(); w.writerows({k: s.get(k, "") for k in SUMMARY_FIELDS} for s in summaries)
    if len(summaries) == 200:
        report = out / "validation_report.md"
        report.write_text("""# Pseudo-label quality inference report

Scope: 200 retained FixMatch best checkpoints, 2 architectures, 5 budgets,
4 datasets and 5 seeds. No training was performed. Each checkpoint was SHA-256
verified against the authorized manifest/run summary. Every prediction uses the
frozen unlabeled training split (`label_tier > budget_pct`, `label in {0,1}`),
the FixMatch weak augmentation, BF16 inference, `cudnn.benchmark=False`, and
the fixed confidence threshold 0.95. The split SHA and source history SHA are
included per run; per-image outputs preserve the image identifier and true
masked label for audit.

The summary's `acceptance_rate_image_weighted` is computed directly as the
number accepted divided by the number of images in that pool for this new
checkpoint inference. The training-log `mask_rate` is an arithmetic mean of
minibatch acceptance fractions, so the two are not asserted to be identical.
Neither acceptance measure is pseudo-label accuracy. Accuracy is reported
separately as the precision of accepted pseudo-labels against the hidden true
labels, overall and by predicted class. Class-conditional acceptance is given
by predicted pseudo-class and by true class. Confidence histograms and all
per-image confidence/pseudo-label/acceptance records are saved alongside.
""", encoding="utf-8")
    print(f"COMPLETE summaries={len(summaries)} output={out}", flush=True)


if __name__ == "__main__":
    main()
