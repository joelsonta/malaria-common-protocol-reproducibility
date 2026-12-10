#!/usr/bin/env python3
"""One explicit ConvNeXt-Tiny FixMatch–sham pair, checked before next pair."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

SCRIPT_DIR = Path(__file__).resolve().parent
if len(sys.argv) != 5 or sys.argv[1] not in ("run-pair", "verify"):
    raise SystemExit("Usage: campaign_worker.py run-pair|verify SEED DATASET BUDGET")
ACTION = sys.argv[1]
SEED, DATASET, BUDGET = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
if SEED not in (42, 2024, 123, 314, 7) or DATASET not in ("iml","nih","bbbc041","plasmocount") \
   or BUDGET not in (1,10) or (SEED,DATASET,BUDGET)==(42,"iml",1):
    raise ValueError("Invalid cell or the completed pilot cell; refusing to rerun it")
HERE = SCRIPT_DIR / "pairs" / f"seed{SEED}" / f"{DATASET}_{BUDGET}pct"
ROOT = SCRIPT_DIR.parent
RELEASE = ROOT / "malaria_ssl_budget_matched_reproducibility-v1.0.0"
RESNET = ROOT / "resnet18_fixmatch_sham_v1.0.0"
FROZEN = RELEASE / "code" / "frozen" / f"malaria_seed{SEED}" / "training"
sys.path.insert(0, str(FROZEN))
import train_baseline as tb
import train_v2b as v
import train_v2b_fixmatch as fm

ARMS = ("fixmatch", "sham")
RESNET_SUMMARY = RESNET / "workspaces" / f"seed{SEED}" / "training" / "runs_v2b_fixmatch" / f"{DATASET}_{BUDGET}pct" / "run_summary.json"
_reference_counts = json.loads(RESNET_SUMMARY.read_text())
EXPECTED_L, EXPECTED_U = _reference_counts["n_labeled"], _reference_counts["n_unlabeled"]
EXPECTED_PHASE1, EXPECTED_PHASE2 = 5*math.ceil(EXPECTED_L/16), 20*math.ceil(EXPECTED_U/32)
PROTOCOL = ROOT / "convnext_resnet_matched_pilot_2026-11-28" / "PROTOCOL_2026-11-28.md"
PROTOCOL_SHA = "ff3d9b0c2c1d4ea2f735bea3252a0d2bb14dd289e08ff29675429457c2d73c34"
WEIGHTS = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "convnext_tiny-983f1562.pth"
WEIGHTS_SHA = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_image_id(row: dict) -> str:
    if row.get("source_image") and not pd.isna(row["source_image"]):
        return str(row["source_image"])
    import re
    match = re.fullmatch(r"(.+)_cell_\d+_(?:healthy|infected)\.jpg", str(row["filename"]))
    if match:
        return match.group(1)
    raise ValueError(f"Missing source-image identifier: {row['filename']}")


def state_sha(model) -> str:
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        cpu = value.detach().contiguous().cpu()
        h.update(key.encode()); h.update(str(cpu.dtype).encode()); h.update(str(tuple(cpu.shape)).encode())
        h.update(cpu.numpy().tobytes())
    return h.hexdigest()


def check_protocol() -> None:
    if sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("Frozen dated protocol SHA-256 changed")
    if sha(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("ImageNet ConvNeXt weight SHA-256 changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback for this pilot")
    if HERE.joinpath("runs").exists() and list(HERE.joinpath("runs").rglob("best_model.pt")):
        raise FileExistsError("Pilot checkpoint already exists; refusing overwrite")


def load_data():
    gz = RELEASE / "data" / "splits" / f"seed{SEED}" / DATASET / "annotations.csv.gz"
    with gzip.open(gz, "rb") as f:
        exact = f.read()
    staged = RESNET / "workspaces" / f"seed{SEED}" / "data_processed" / DATASET / "annotations.csv"
    if staged.read_bytes() != exact:
        raise ValueError("Staged IML split differs from v1.0.0")
    frame = pd.read_csv(io.BytesIO(exact))
    eligible = frame[frame["label"].isin([0, 1])]
    labeled = eligible[(eligible["split"] == "train") & (eligible["label_tier"] <= BUDGET)].copy()
    unlabeled = eligible[(eligible["split"] == "train") & (eligible["label_tier"] > BUDGET)].copy()
    val = eligible[eligible["split"] == "val"].copy()
    test = eligible[eligible["split"] == "test"].copy()
    if (len(labeled), len(unlabeled)) != (EXPECTED_L, EXPECTED_U):
        raise ValueError("Pilot training pool sizes differ from frozen split")
    if len(val) == 0 or len(test) == 0:
        raise ValueError("Empty validation or test set in frozen split")
    for split, part in (("val", val), ("test", test)):
        if part["filename"].isna().any() or part["filename"].duplicated().any():
            raise ValueError(f"Duplicate/missing {split} image identifiers")
    image_dir = staged.parent / "images"
    if any(not (image_dir / name).is_file() for name in eligible["filename"]):
        raise FileNotFoundError("A required IML image is missing")
    return labeled, unlabeled, val, test, image_dir, hashlib.sha256(exact).hexdigest()


def loaders(labeled, unlabeled, val, test, image_dir):
    weak, strong, eval_tf = fm.build_augmentations()
    labeled_ds = fm.LabeledDS(labeled, image_dir, weak)
    counts = labeled["label"].value_counts().to_dict()
    weights = labeled["label"].map(lambda x: 1.0 / counts[x]).values
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    labeled_loader = DataLoader(labeled_ds, batch_size=16, sampler=sampler,
                                num_workers=2, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    unlabeled_loader = DataLoader(fm.UnlabeledDS(unlabeled, image_dir, weak, strong),
                                  batch_size=32, shuffle=True, num_workers=6,
                                  pin_memory=True, persistent_workers=True, prefetch_factor=2)
    ev_kw = dict(batch_size=64, shuffle=False, num_workers=4, pin_memory=True,
                 persistent_workers=False, prefetch_factor=2)
    val_loader = DataLoader(v.EvalDataset(val, image_dir, eval_tf), **ev_kw)
    test_loader = DataLoader(v.EvalDataset(test, image_dir, eval_tf), **ev_kw)
    return labeled_loader, unlabeled_loader, val_loader, test_loader


def actual_adam_steps(optimizer) -> int:
    steps = {int(state["step"].item()) for state in optimizer.state.values() if "step" in state}
    if len(steps) != 1:
        raise ValueError(f"Adam step counters disagree across parameters: {steps}")
    return steps.pop()


def finite(value, description: str) -> None:
    if not math.isfinite(float(value)):
        raise ValueError(f"Non-finite {description}: {value}")


def save_history(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


@torch.no_grad()
def predict_identified(model, loader, frame: pd.DataFrame, arm: str, checkpoint_hash: str,
                       threshold: float, split: str) -> list[dict]:
    model.eval()
    records = frame.reset_index(drop=True).to_dict("records")
    rows = []; offset = 0
    for images, labels in loader:
        images = images.to(tb.DEVICE)
        accumulator = torch.zeros(images.size(0), device=tb.DEVICE)
        views = v.tta_views(images)
        if len(views) != 11:
            raise ValueError("Frozen TTA no longer has 11 views")
        for view in views:
            accumulator += torch.softmax(model(view), dim=1)[:, 1]
        accumulator /= len(views)
        probs = accumulator.cpu().numpy()
        for index, (label, prob) in enumerate(zip(labels.numpy(), probs)):
            ref = records[offset+index]
            if int(label) != int(ref["label"]):
                raise ValueError("Evaluation label/order differs from frozen CSV")
            name = ref["filename"]
            rows.append({"image_id": f"{DATASET}:{name}",
                         "image_relpath": f"data_processed/{DATASET}/images/{name}",
                         "source_image_id": source_image_id(ref), "dataset": DATASET,
                         "split": split, "label": int(label),
                         "prob_infected": format(float(prob), ".17g"), "seed": SEED,
                         "budget_pct": BUDGET, "regime": arm,
                         "checkpoint_sha256": checkpoint_hash,
                         "source_validation_threshold": format(threshold, ".17g"),
                         "protocol_sha256": PROTOCOL_SHA})
        offset += len(labels)
    if offset != len(records) or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError(f"Missing/duplicate {split} image predictions")
    return rows


def metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    return {"auc": float(roc_auc_score(labels, probs)),
            "ap": float(average_precision_score(labels, probs)),
            "f1_zeroshot": float(f1_score(labels, probs >= threshold, zero_division=0)),
            "f1_0_5": float(f1_score(labels, probs >= 0.5, zero_division=0))}


def run_arm(arm: str, data, initial_hash_expected: str) -> dict:
    labeled, unlabeled, val, test, image_dir, split_hash = data
    run_dir = HERE / "runs" / arm
    if run_dir.exists():
        raise FileExistsError(f"Run directory exists; refusing overwrite: {run_dir}")
    run_dir.mkdir(parents=True)
    tb.set_seed(SEED)
    torch.backends.cudnn.benchmark = True
    model = tb.build_model()
    initial_hash = state_sha(model)
    if initial_hash != initial_hash_expected:
        raise ValueError(f"{arm} initial model differs from preflight")
    labeled_loader, unlabeled_loader, val_loader, test_loader = loaders(labeled, unlabeled, val, test, image_dir)
    steps_labeled, steps_unlabeled = math.ceil(len(labeled)/16), math.ceil(len(unlabeled)/32)
    if len(labeled_loader) != steps_labeled or len(unlabeled_loader) != steps_unlabeled:
        raise ValueError("Unexpected number of Adam batches per epoch")
    focal = fm.FocalLoss(gamma=2.0)
    torch.cuda.reset_peak_memory_stats()
    best_auc = -1.0; best_state = None; best_epoch = None
    history = []; wall_start = time.monotonic(); gpu_ms = 0.0; global_epoch = 0

    tb.freeze_backbone(model, unfreeze_stages=None)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=1e-3, weight_decay=1e-4)
    for epoch in range(5):
        model.train(); total = 0.0; n = 0
        event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        event_start.record()
        for images, labels in labeled_loader:
            images, labels = images.to(tb.DEVICE), labels.to(tb.DEVICE)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = focal(model(images), labels)
            finite(loss.item(), f"{arm} phase1 epoch{epoch+1} loss")
            loss.backward(); optimizer.step()
            total += loss.item() * images.size(0); n += images.size(0)
        vm = tb.evaluate(model, val_loader)
        finite(vm["auc"], f"{arm} phase1 validation AUC")
        if vm["auc"] > best_auc:
            best_auc = vm["auc"]
            best_state = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
            best_epoch = global_epoch+1
        event_end.record(); torch.cuda.synchronize(); elapsed = event_start.elapsed_time(event_end)
        gpu_ms += elapsed
        global_epoch += 1
        row = {"phase":"phase1","epoch":global_epoch,"train_loss":total/n,
               "val_auc":vm["auc"],"val_f1":vm["f1"],"lambda_u":0.0,"mask_rate":0.0,
               "adam_steps":actual_adam_steps(optimizer),"gpu_elapsed_s":elapsed/1000}
        history.append(row); save_history(run_dir/"history.csv",history)
        print(f"{arm} phase1 {epoch+1}/5 loss={row['train_loss']:.6f} val_auc={vm['auc']:.6f} "
              f"Adam={row['adam_steps']} GPU_s={elapsed/1000:.1f}",flush=True)
    phase1_steps = actual_adam_steps(optimizer)
    if phase1_steps != EXPECTED_PHASE1:
        raise ValueError(f"{arm} actual phase1 Adam steps {phase1_steps}, expected {EXPECTED_PHASE1}")

    tb.freeze_backbone(model, unfreeze_stages=[5, 6, 7])
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    for epoch in range(20):
        model.train(); lam = fm.lambda_ramp(global_epoch) if arm == "fixmatch" else 0.0
        labeled_iter = fm.cycle(labeled_loader)
        losses = []; mask_sum = 0.0
        event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        event_start.record()
        iterator = (enumerate(unlabeled_loader, 1) if arm == "fixmatch"
                    else ((i,None) for i in range(1,steps_unlabeled+1)))
        for step, unlabeled_batch in iterator:
            images, labels = next(labeled_iter)
            images, labels = images.to(tb.DEVICE), labels.to(tb.DEVICE)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                supervised = focal(model(images), labels)
                if arm == "fixmatch":
                    weak, strong = unlabeled_batch
                    weak, strong = weak.to(tb.DEVICE), strong.to(tb.DEVICE)
                    with torch.no_grad():
                        probs = torch.softmax(model(weak), dim=1)
                        confidence, pseudo = probs.max(dim=1)
                        mask = (confidence >= 0.95).float()
                    logits_strong = model(strong)
                    consistency = (F.cross_entropy(logits_strong, pseudo, reduction="none") * mask).mean()
                    loss = supervised + lam * consistency
                    mask_sum += float(mask.mean().item())
                else:
                    loss = supervised
            finite(loss.item(), f"{arm} phase2 epoch{epoch+1} step{step} loss")
            loss.backward(); optimizer.step()
            losses.append(float(loss.item()))
            if step == 1 or step % 100 == 0 or step == steps_unlabeled:
                print(f"{arm} phase2 {epoch+1}/20 step={step}/{steps_unlabeled} loss={loss.item():.6f}",flush=True)
        scheduler.step()
        vm = tb.evaluate(model, val_loader)
        finite(vm["auc"], f"{arm} phase2 validation AUC")
        if vm["auc"] > best_auc:
            best_auc = vm["auc"]
            best_state = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
            best_epoch = global_epoch+1
        event_end.record(); torch.cuda.synchronize(); elapsed = event_start.elapsed_time(event_end)
        gpu_ms += elapsed; global_epoch += 1
        row = {"phase":"phase2","epoch":global_epoch,"train_loss":statistics.mean(losses),
               "val_auc":vm["auc"],"val_f1":vm["f1"],"lambda_u":lam,
               "mask_rate":mask_sum/steps_unlabeled if arm=="fixmatch" else 0.0,
               "adam_steps":actual_adam_steps(optimizer),"gpu_elapsed_s":elapsed/1000}
        history.append(row); save_history(run_dir/"history.csv",history)
        print(f"{arm} phase2 {epoch+1}/20 loss={row['train_loss']:.6f} val_auc={vm['auc']:.6f} "
              f"Adam={row['adam_steps']} GPU_s={elapsed/1000:.1f}",flush=True)
    phase2_steps = actual_adam_steps(optimizer)
    if phase2_steps != EXPECTED_PHASE2 or len(history) != 25:
        raise ValueError(f"{arm} actual phase2 Adam steps {phase2_steps}, expected {EXPECTED_PHASE2}")
    if not all(math.isfinite(r["train_loss"]) and math.isfinite(r["val_auc"]) for r in history):
        raise ValueError(f"{arm} non-finite history")
    if best_state is None or best_epoch is None:
        raise ValueError(f"{arm} no best checkpoint")
    model.load_state_dict(best_state, strict=True)
    checkpoint = run_dir/"best_model.pt"
    with checkpoint.open("xb") as f:
        torch.save(model.state_dict(), f)
    checkpoint_hash = sha(checkpoint)
    # The saved checkpoint is loaded again before any prediction, binding rows to its SHA-256.
    model.load_state_dict(torch.load(checkpoint, map_location=tb.DEVICE, weights_only=True), strict=True)
    model.eval()
    eval_start, eval_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    eval_start.record()
    val_rows = predict_identified(model, val_loader, val, arm, checkpoint_hash, 0.5, "val")
    val_labels = np.asarray([r["label"] for r in val_rows])
    val_probs = np.asarray([float(r["prob_infected"]) for r in val_rows])
    threshold = fm.threshold_f1max(val_labels, val_probs)
    for row in val_rows:
        row["source_validation_threshold"] = format(threshold, ".17g")
    test_rows = predict_identified(model, test_loader, test, arm, checkpoint_hash, threshold, "test")
    eval_end.record(); torch.cuda.synchronize(); gpu_ms += eval_start.elapsed_time(eval_end)
    test_labels=np.asarray([r["label"] for r in test_rows]);test_probs=np.asarray([float(r["prob_infected"]) for r in test_rows])
    output=run_dir/"predictions.csv.gz"
    with gzip.open(output,"xt",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(val_rows[0]));writer.writeheader();writer.writerows(val_rows+test_rows)
    torch.cuda.synchronize()
    wall_seconds=time.monotonic()-wall_start
    summary={"status":"complete","seed":SEED,"dataset":DATASET,"budget_pct":BUDGET,"regime":arm,
             "n_labeled":len(labeled),"n_unlabeled":len(unlabeled),"n_val":len(val),"n_test":len(test),
             "split_sha256":split_hash,"protocol_sha256":PROTOCOL_SHA,"pilot_code_sha256":sha(Path(__file__)),
             "pretrained_weight_sha256":WEIGHTS_SHA,"initial_state_sha256":initial_hash,
             "checkpoint_sha256":checkpoint_hash,"checkpoint_best_epoch":best_epoch,
             "checkpoint_selection":"strict max source val ROC-AUC without TTA across 25 epochs",
             "phase1_actual_adam_steps":phase1_steps,"phase2_actual_adam_steps":phase2_steps,
             "total_actual_adam_steps":phase1_steps+phase2_steps,"all_losses_finite":True,
             "source_validation_f1max_threshold":threshold,
             "val_tta_metrics":metrics(val_labels,val_probs,threshold),
             "test_tta_metrics":metrics(test_labels,test_probs,threshold),
             "gpu_elapsed_seconds_cuda_events":gpu_ms/1000,"wall_seconds":wall_seconds,
             "peak_gpu_memory_bytes":torch.cuda.max_memory_allocated(),
             "precision":"cuda_bfloat16_no_grad_scaler","epochs":{"phase1":5,"phase2":20},
             "training_script_sources":{"convnext_fixmatch_v1_sha256":sha(FROZEN/"train_v2b_fixmatch.py"),
                                        "resnet_fixmatch_sha256":sha(RESNET/"workspaces/seed42/training/train_v2b_fixmatch.py")}}
    with (run_dir/"run_summary.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,ensure_ascii=False);f.write("\n")
    print(f"DONE {arm}: Adam={phase1_steps}+{phase2_steps}; best_epoch={best_epoch}; "
          f"test_auc={summary['test_tta_metrics']['auc']:.6f}; GPU_s={gpu_ms/1000:.1f}",flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def verify_pair(results: list[dict], write: bool = True) -> dict:
    if len(results)!=2 or {r["regime"] for r in results}!={"fixmatch","sham"}:
        raise ValueError("Expected exactly one FixMatch and one sham")
    by_arm={r["regime"]:r for r in results};a,b=by_arm["fixmatch"],by_arm["sham"]
    if a["initial_state_sha256"]!=b["initial_state_sha256"]:
        raise ValueError("FixMatch and sham initial states differ")
    if any(r["phase1_actual_adam_steps"]!=EXPECTED_PHASE1 or r["phase2_actual_adam_steps"]!=EXPECTED_PHASE2
           or not r["all_losses_finite"] for r in results):
        raise ValueError("Adam step count or losses invalid")
    _, _, frozen_val, frozen_test, image_dir, split_hash = load_data()
    frozen={}
    for split, part in (("val",frozen_val),("test",frozen_test)):
        for ref in part.to_dict("records"):
            frozen[split,f"{DATASET}:{ref['filename']}"]=ref
    records={}
    for arm in ARMS:
        p=HERE/"runs"/arm/"predictions.csv.gz"
        with gzip.open(p,"rt",encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=len(frozen) or len({(r["split"],r["image_id"]) for r in rows})!=len(rows):
            raise ValueError(f"{arm} missing/duplicate image predictions")
        if any(r["checkpoint_sha256"]!=by_arm[arm]["checkpoint_sha256"] for r in rows):
            raise ValueError(f"{arm} per-image checkpoint SHA mismatch")
        if by_arm[arm]["split_sha256"]!=split_hash or sha(HERE/"runs"/arm/"best_model.pt")!=by_arm[arm]["checkpoint_sha256"]:
            raise ValueError(f"{arm} split/checkpoint SHA mismatch")
        for row in rows:
            key=row["split"],row["image_id"]
            if key not in frozen:
                raise ValueError(f"{arm} image ID absent from frozen split: {key}")
            ref=frozen[key]
            if (row["image_relpath"]!=f"data_processed/{DATASET}/images/{ref['filename']}"
                or row["source_image_id"]!=source_image_id(ref) or int(row["label"])!=int(ref["label"])
                or int(row["seed"])!=SEED or int(row["budget_pct"])!=BUDGET
                or row["regime"]!=arm or row["dataset"]!=DATASET
                or row["protocol_sha256"]!=PROTOCOL_SHA
                or float(row["source_validation_threshold"])!=by_arm[arm]["source_validation_f1max_threshold"]
                or not (image_dir/ref["filename"]).is_file()):
                raise ValueError(f"{arm} prediction does not match frozen split/checkpoint: {key}")
        if set((r["split"],r["image_id"]) for r in rows)!=set(frozen):
            raise ValueError(f"{arm} missing frozen images")
        val_rows=[r for r in rows if r["split"]=="val"]
        test_rows=[r for r in rows if r["split"]=="test"]
        val_y=np.asarray([int(r["label"]) for r in val_rows]);val_p=np.asarray([float(r["prob_infected"]) for r in val_rows])
        test_y=np.asarray([int(r["label"]) for r in test_rows]);test_p=np.asarray([float(r["prob_infected"]) for r in test_rows])
        threshold=fm.threshold_f1max(val_y,val_p)
        if threshold!=by_arm[arm]["source_validation_f1max_threshold"]:
            raise ValueError(f"{arm} source-validation threshold mismatch")
        for metric,value in metrics(test_y,test_p,threshold).items():
            if abs(value-by_arm[arm]["test_tta_metrics"][metric])>1e-12:
                raise ValueError(f"{arm} stored test metric mismatch: {metric}")
        records[arm]={(r["split"],r["image_id"]):int(r["label"]) for r in rows}
    if records["fixmatch"]!=records["sham"]:
        raise ValueError("FixMatch and sham images/labels not paired by ID")
    effects={metric:a["test_tta_metrics"][metric]-b["test_tta_metrics"][metric]
             for metric in ("auc","ap","f1_zeroshot")}
    report={"status":"PASS","pair":f"{DATASET} seed{SEED} budget{BUDGET}%","n_arms":2,
            "initial_state_sha256":a["initial_state_sha256"],"phase1_adam_steps_each":EXPECTED_PHASE1,
            "phase2_adam_steps_each":EXPECTED_PHASE2,"losses_finite":True,
            "paired_val_test_ids":len(records["fixmatch"]),"effects_fixmatch_minus_sham":effects,
            "gpu_seconds_cuda_events_total":a["gpu_elapsed_seconds_cuda_events"]+b["gpu_elapsed_seconds_cuda_events"],
            "wall_seconds_total":a["wall_seconds"]+b["wall_seconds"]}
    if write:
        with (HERE/"verification.json").open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2,ensure_ascii=False);f.write("\n")
    elif json.loads((HERE/"verification.json").read_text()) != report:
        raise ValueError("Saved pair verification differs from independent recheck")
    lines=[f"# Paire ConvNeXt-Tiny sous protocole ResNet : {DATASET} seed{SEED} budget{BUDGET}%", "",
           f"Statut : **PASS**. Protocole figé SHA-256 `{PROTOCOL_SHA}`. Deux runs uniquement.", "",
           "| Bras | Pas Adam phase 1 | Pas Adam phase 2 | Meilleure époque | AUC test | AP test | F1 zero-shot test | Temps GPU CUDA |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        r=by_arm[arm]
        lines.append(f"| {arm} | {r['phase1_actual_adam_steps']} | {r['phase2_actual_adam_steps']} | "
                     f"{r['checkpoint_best_epoch']} | {r['test_tta_metrics']['auc']:.6f} | "
                     f"{r['test_tta_metrics']['ap']:.6f} | {r['test_tta_metrics']['f1_zeroshot']:.6f} | "
                     f"{r['gpu_elapsed_seconds_cuda_events']/3600:.2f} h |")
    lines.extend(["",f"Différences FixMatch − sham : AUC {effects['auc']:+.6f}, AP {effects['ap']:+.6f}, "
                  f"F1 zero-shot {effects['f1_zeroshot']:+.6f}.",
                  f"Temps GPU total (événements CUDA) : {report['gpu_seconds_cuda_events_total']/3600:.2f} h ; "
                  f"temps mural des deux runs : {report['wall_seconds_total']/3600:.2f} h.",
                  "Toutes les pertes sont finies. Les pas Adam effectifs sont égaux dans les deux bras. "
                  f"Les identifiants et labels des {len(frozen_val):,} images de validation "
                  f"et {len(frozen_test):,} de test sont appariés.",
                  "Cette paire seule ne permet aucun test Holm.", ""])
    if write:
        (HERE/"report.md").write_text("\n".join(lines),encoding="utf-8")
    elif not (HERE/"report.md").is_file():
        raise FileNotFoundError("Pair report missing")
    return report


def main() -> None:
    if ACTION=="verify":
        results=[json.loads((HERE/"runs"/arm/"run_summary.json").read_text()) for arm in ARMS]
        verify_pair(results,write=False);return
    check_protocol()
    data=load_data()
    tb.set_seed(SEED); first=tb.build_model(); first_hash=state_sha(first);del first;torch.cuda.empty_cache()
    tb.set_seed(SEED); second=tb.build_model(); second_hash=state_sha(second);del second;torch.cuda.empty_cache()
    if first_hash!=second_hash:
        raise ValueError("Same-seed ConvNeXt initializations differ")
    HERE.mkdir(parents=True, exist_ok=True)
    with (HERE/"initialization.json").open("x",encoding="utf-8") as f:
        json.dump({"initial_state_sha256":first_hash,"both_preflight_builds_equal":True,
                   "pretrained_weight_sha256":WEIGHTS_SHA,"protocol_sha256":PROTOCOL_SHA},f,indent=2)
        f.write("\n")
    results=[run_arm(arm,data,first_hash) for arm in ARMS]
    verify_pair(results)


if __name__=="__main__":
    main()
