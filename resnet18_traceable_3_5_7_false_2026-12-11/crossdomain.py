"""Evaluate frozen ResNet-18 checkpoints cross-domain; never trains a model.

Uses each seed's copied v1.0.0 evaluation transform and 11-view TTA. Writes
resumable score archives only to crossdomain_results/ under this experiment.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_curve
from torch.utils.data import DataLoader

COMMON = Path(__file__).resolve().parent.parent / "resnet18_common_midbudgets_2026-11-29"
ORIGINAL = Path(__file__).resolve().parent.parent / "resnet18_fixmatch_sham_v1.0.0"
IMPORT_ROOT = Path(__file__).resolve().parent.parent / "resnet18_second_pc_import_2026-12-08"
IMPORTED = IMPORT_ROOT / "outputs" / "midbudget_training_3_5_7"
CORRECTED_NIH = IMPORT_ROOT / "outputs" / "nih_weighted" / "resnet18_nih_weighted_rerun_outputs"
NIH_WEIGHTED_CODE = IMPORT_ROOT / "codes" / "ResNet_NIH_weighted" / "workspaces"
DATA_ROOT = (Path(__file__).resolve().parent.parent / "malaria-data-v1.0.0"
             / "processing" / "data_processed")
sys.path.insert(0, str(COMMON))
import analyse_pairs_mid as frozen
frozen.HERE = ORIGINAL
frozen.RELEASE = ORIGINAL.parent / "malaria_ssl_budget_matched_reproducibility-v1.0.0"
from analyse_pairs_mid import DATASETS, SEEDS, split_contract
HERE = ORIGINAL
RELEASE = frozen.RELEASE
BUDGETS = (3, 5, 7)


ARMS = {"fixmatch": "runs_v2b_fixmatch", "sham": "runs_sham_fixmatch"}
OUT = Path(__file__).resolve().parent / "results"
WEIGHT = HERE / "cache" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
PROTOCOL_SHA = "ff3d9b0c2c1d4ea2f735bea3252a0d2bb14dd289e08ff29675429457c2d73c34"
PREPROCESSING = json.dumps({"RGB": True, "resize": [224,224],
    "normalize_mean": [0.485,0.456,0.406], "normalize_std": [0.229,0.224,0.225],
    "tta_views": 11, "cudnn_benchmark": False}, sort_keys=True)


def checkpoint(seed: int, source: str, budget: int, arm: str) -> Path:
    root = CORRECTED_NIH if source == "nih" else IMPORTED
    return (root / "workspaces" / f"seed{seed}" / "training" / ARMS[arm]
            / f"{source}_{budget}pct" / "best_model.pt")


def scores_path(seed: int, source: str, target: str, budget: int, arm: str) -> Path:
    return OUT / "scores" / f"seed{seed}" / arm / f"{source}_to_{target}_{budget}pct.npz"


def source_threshold(seed: int, source: str, budget: int, arm: str, contract: dict) -> float:
    run_dir = checkpoint(seed, source, budget, arm).parent
    summary = json.loads((run_dir / "run_summary.json").read_text())
    with np.load(run_dir / "raw_scores_tta.npz", allow_pickle=False) as z:
        val_labels, val_probs = z["val_labels"], z["val_probs"]
    if not np.array_equal(val_labels, contract["val"]):
        raise ValueError(f"Source validation mismatch: {seed}/{source}/{budget}/{arm}")
    prec, rec, thr = precision_recall_curve(val_labels, val_probs)
    if len(thr) == 0:
        threshold = 0.5
    else:
        f1 = np.divide(2 * prec[:-1] * rec[:-1], prec[:-1] + rec[:-1],
                       out=np.zeros_like(prec[:-1]), where=(prec[:-1] + rec[:-1]) > 0)
        threshold = float(thr[np.argmax(f1)])
    if not np.isclose(threshold, float(summary["f1max_threshold"]), rtol=0, atol=1e-7):
        raise ValueError(f"Source threshold mismatch: {seed}/{source}/{budget}/{arm}")
    return threshold


def check_all_checkpoints() -> list[dict]:
    rows = []
    for seed in SEEDS:
        code = NIH_WEIGHTED_CODE / f"seed{seed}" / "training" / "train_baseline.py"
        if not code.is_file() or 'WEIGHTED_SAMPLER_DATASETS = {"iml", "nih", "bbbc041", "plasmocount"}' not in code.read_text():
            raise ValueError(f"Could not verify NIH weighted-sampler training code for seed {seed}: {code}")
    for seed in SEEDS:
        for target in DATASETS:
            contract = split_contract(seed, target)
            image_dir = DATA_ROOT / target / "images"
            for split in ("val", "test"):
                ids = contract[f"{split}_ids"]
                for item in ids:
                    filename = str(item).split(":", 1)[1]
                    if not (image_dir / filename).is_file():
                        raise FileNotFoundError(f"Missing {split} image for {seed}/{target}: {image_dir / filename}")
    for seed in SEEDS:
        for source in DATASETS:
            for budget in BUDGETS:
                for arm in ARMS:
                    path = checkpoint(seed, source, budget, arm)
                    run_dir = path.parent
                    summary_path = run_dir / "run_summary.json"
                    score_path = run_dir / "raw_scores_tta.npz"
                    for required in (path, summary_path, score_path):
                        if not required.is_file():
                            raise FileNotFoundError(required)
                    summary = json.loads(summary_path.read_text())
                    if summary.get("dataset") != source or int(summary.get("fraction", -1)) != budget \
                       or summary.get("precision") != "cuda_bfloat16_no_grad_scaler":
                        raise ValueError(f"Unexpected training metadata: {summary_path}")
                    with np.load(score_path, allow_pickle=False) as z:
                        expected = split_contract(seed, source)["val"]
                        if not np.array_equal(z["val_labels"], expected):
                            raise ValueError(f"Source validation labels differ from frozen split: {score_path}")
                        if not np.isfinite(z["val_probs"]).all():
                            raise ValueError(f"Non-finite source validation probabilities: {score_path}")
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    if not isinstance(state, dict) or tuple(state["fc.0.weight"].shape) != (512, 512) \
                       or tuple(state["fc.3.weight"].shape) != (2, 512) \
                       or "layer4.1.conv2.weight" not in state:
                        raise ValueError(f"Not a ResNet-18 study checkpoint: {path}")
                    with path.open("rb") as handle:
                        h = hashlib.file_digest(handle, "sha256").hexdigest()
                    rows.append({"seed": seed, "source": source, "budget_pct": budget,
                                 "arm": arm, "checkpoint_origin": "corrected_nih_weighted" if source == "nih" else "midbudget_common",
                                 "weighted_sampler_verified": source == "nih", "bytes": path.stat().st_size,
                                 "sha256": h, "path": str(path)})
                    del state
    return rows


def atomic_npz(path: Path, arrays: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite score: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def valid_scores(path: Path, val_expected: np.ndarray, test_expected: np.ndarray,
                 val_ids: np.ndarray, test_ids: np.ndarray, threshold: float,
                 checkpoint_sha: str, code_sha: str, source_val_id: str) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != {"val_labels", "val_probs", "test_labels", "test_probs", "source_threshold",
                                "val_ids", "test_ids", "checkpoint_sha256", "code_sha256", "tta_views",
                                "source_validation_id", "protocol_sha256", "preprocessing_json"}:
                return False
            if not np.array_equal(z["val_labels"], val_expected) or not np.array_equal(z["test_labels"], test_expected):
                return False
            if float(z["source_threshold"]) != threshold:
                return False
            if not np.array_equal(z["val_ids"], val_ids) or not np.array_equal(z["test_ids"], test_ids):
                return False
            if str(z["checkpoint_sha256"]) != checkpoint_sha or str(z["code_sha256"]) != code_sha \
               or int(z["tta_views"]) != 11 or str(z["source_validation_id"]) != source_val_id \
               or str(z["protocol_sha256"]) != PROTOCOL_SHA \
               or str(z["preprocessing_json"]) != PREPROCESSING:
                return False
            return all(np.isfinite(z[k]).all() and len(z[k]) == len(expected)
                       for k, expected in (("val_probs", val_expected), ("test_probs", test_expected)))
    except Exception:
        return False


def seed_worker(seed: int, selected: tuple[str, int, str, str] | None) -> None:
    torch.backends.cudnn.benchmark = False
    training = HERE / "workspaces" / f"seed{seed}" / "training"
    sys.path.insert(0, str(training))
    import train_baseline as tb
    import train_v2b as v
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing this large evaluation on CPU")
    if not WEIGHT.is_file():
        raise FileNotFoundError(WEIGHT)
    os.environ["TORCH_HOME"] = str(HERE / "cache")
    contracts = {target: split_contract(seed, target) for target in DATASETS}
    _, eval_tf = tb.build_transforms()
    loaders = {}
    for target in DATASETS:
        import pandas as pd
        df = pd.read_csv(training.parent / "data_processed" / target / "annotations.csv")
        images = DATA_ROOT / target / "images"
        for split in ("val", "test"):
            sub = df[(df["split"] == split) & (df["label"].isin([0, 1]))]
            loader = DataLoader(v.EvalDataset(sub, images, eval_tf), batch_size=64,
                                shuffle=False, num_workers=0, pin_memory=True)
            loaders[target, split] = loader

    start = time.monotonic()
    done = 0
    for budget in BUDGETS:
        for source in DATASETS:
            for arm in ARMS:
                targets = [t for t in DATASETS if t != source]
                if selected is not None:
                    sel_source, sel_budget, sel_arm, sel_target = selected
                    if (source, budget, arm) != (sel_source, sel_budget, sel_arm):
                        continue
                    targets = [sel_target]
                threshold = source_threshold(seed, source, budget, arm, contracts[source])
                ckpt = checkpoint(seed, source, budget, arm)
                with ckpt.open("rb") as handle:
                    checkpoint_sha = hashlib.file_digest(handle, "sha256").hexdigest()
                code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                pending = []
                for t in targets:
                    path = scores_path(seed, source, t, budget, arm)
                    if path.exists():
                        if not valid_scores(path, contracts[t]["val"], contracts[t]["test"],
                                            contracts[t]["val_ids"], contracts[t]["test_ids"],
                                            threshold, checkpoint_sha, code_sha,
                                            f"seed{seed}/{source}/val"):
                            raise ValueError(f"Existing score is invalid; refusing overwrite: {path}")
                    else:
                        pending.append(t)
                if not pending:
                    print(f"seed{seed} {source} {budget}% {arm}: all targets cached", flush=True)
                    continue
                model = tb.build_model()
                model.load_state_dict(torch.load(ckpt, map_location=tb.DEVICE, weights_only=True))
                model.eval()
                for target in pending:
                    t0 = time.monotonic()
                    val_labels, val_probs = v.tta_predict(
                        model, loaders[target, "val"], desc=f"seed{seed} {source}->{target} val")
                    test_labels, test_probs = v.tta_predict(
                        model, loaders[target, "test"], desc=f"seed{seed} {source}->{target} test")
                    if not np.array_equal(val_labels, contracts[target]["val"]) \
                       or not np.array_equal(test_labels, contracts[target]["test"]):
                        raise ValueError(f"Target labels/order mismatch: seed{seed} {source}->{target}")
                    if not np.isfinite(val_probs).all() or not np.isfinite(test_probs).all():
                        raise ValueError(f"Non-finite probabilities: seed{seed} {source}->{target}")
                    path = scores_path(seed, source, target, budget, arm)
                    atomic_npz(path, {"val_labels": val_labels.astype(np.int8),
                                      "val_probs": val_probs.astype(np.float32),
                                      "val_ids": contracts[target]["val_ids"],
                                      "test_labels": test_labels.astype(np.int8),
                                      "test_probs": test_probs.astype(np.float32),
                                      "test_ids": contracts[target]["test_ids"],
                                      "source_threshold": np.array(threshold, dtype=np.float64),
                                      "checkpoint_sha256": np.array(checkpoint_sha),
                                      "code_sha256": np.array(code_sha),
                                      "tta_views": np.array(11),
                                      "source_validation_id": np.array(f"seed{seed}/{source}/val"),
                                      "protocol_sha256": np.array(PROTOCOL_SHA),
                                      "preprocessing_json": np.array(PREPROCESSING)})
                    done += 1
                    print(f"DONE seed{seed} {source}->{target} {budget}% {arm} "
                          f"in {(time.monotonic()-t0)/60:.1f} min -> {path}", flush=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()
    print(f"Seed {seed}: {done} new directions in {(time.monotonic()-start)/60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate and hash the 120 imported checkpoints; no inference")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--source", choices=DATASETS)
    parser.add_argument("--target", choices=DATASETS)
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    parser.add_argument("--arm", choices=tuple(ARMS))
    args = parser.parse_args()
    if args.check:
        rows = check_all_checkpoints()
        OUT.mkdir(exist_ok=True)
        with (OUT / "checkpoint_manifest.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        if len(rows) != 120:
            raise ValueError(f"Expected 120 complete checkpoints, found {len(rows)}")
        print(f"All {len(rows)}/120 checkpoints load as ResNet-18 state dictionaries; SHA-256 manifest written")
        return
    selection = (args.source, args.budget, args.arm, args.target)
    selected = None
    if any(x is not None for x in selection):
        if args.seed is None or any(x is None for x in selection):
            parser.error("Individual evaluation needs --seed --source --target --budget --arm")
        if args.source == args.target:
            parser.error("Cross-domain evaluation needs distinct source and target")
        selected = selection
    if args.seed is not None:
        seed_worker(args.seed, selected)
    else:
        for seed in SEEDS:
            env = os.environ.copy(); env["PYTHONDONTWRITEBYTECODE"] = "1"
            subprocess.run([sys.executable, __file__, "--seed", str(seed)], check=True, env=env)


if __name__ == "__main__":
    main()
