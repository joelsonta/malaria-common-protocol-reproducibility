import gc
import json
import math
import sys
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import precision_recall_curve
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

import train_baseline as tb
import train_v2b as v

DEVICE = tb.DEVICE
SEED = tb.SEED
IMAGE_SIZE = tb.IMAGE_SIZE

OUTPUT_ROOT = tb.RUNS_ROOT.parent / "runs_fixmatch_instrumented"
ORIGINAL_FIXMATCH_ROOT = tb.RUNS_ROOT.parent / "runs_v2b_fixmatch"
BASELINE_RUNS_ROOT = tb.RUNS_ROOT
V2B_RUNS_ROOT = v.V2B_RUNS_ROOT

ACTIVE_DATASETS = ["iml", "nih", "bbbc041", "plasmocount"]
FRACTIONS = [1, 3, 5, 7, 10]

SAVE_EPOCH_CHECKPOINTS = True

LABELED_BS = 16
UNLABELED_BS = 32
FIXMATCH_TAU = 0.95
LAMBDA_U_MAX = 1.0
RAMP_T = 10
FOCAL_GAMMA = 2.0

PHASE1_EPOCHS = tb.PHASE1_EPOCHS
PHASE1_LR = tb.PHASE1_LR
PHASE2_EPOCHS = tb.PHASE2_EPOCHS
PHASE2_LR = tb.PHASE2_LR
EARLY_STOP_PATIENCE = tb.EARLY_STOP_PATIENCE
WEIGHT_DECAY = tb.WEIGHT_DECAY

WEIGHTED_SAMPLER_DATASETS = tb.WEIGHTED_SAMPLER_DATASETS

def lambda_ramp(global_epoch):
    t = min(global_epoch, RAMP_T)
    return LAMBDA_U_MAX * math.exp(-5.0 * (1.0 - t / RAMP_T) ** 2)

class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0, weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        loss = (1.0 - pt) ** self.gamma * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

def build_augmentations():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    weak = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    strong = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])
    return weak, strong, eval_tf

class LabeledDS(Dataset):
    def __init__(self, df, images_dir, tf):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.images_dir / row["filename"]).convert("RGB")
        return self.tf(img), int(row["label"])

class UnlabeledDS(Dataset):
    def __init__(self, df, images_dir, weak_tf, strong_tf):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.weak_tf = weak_tf
        self.strong_tf = strong_tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.images_dir / row["filename"]).convert("RGB")
        return self.weak_tf(img), self.strong_tf(img), int(row["label"])

def cycle(loader):
    while True:
        for batch in loader:
            yield batch

def threshold_f1max(labels, probs):
    prec, rec, thr = precision_recall_curve(labels, probs)
    if len(thr) == 0:
        return 0.5
    f1 = np.divide(2 * prec[:-1] * rec[:-1], prec[:-1] + rec[:-1],
                   out=np.zeros_like(prec[:-1]), where=(prec[:-1] + rec[:-1]) > 0)
    return float(thr[np.argmax(f1)])

def save_epoch_ckpt(model, out_dir, global_epoch, phase):
    if not SAVE_EPOCH_CHECKPOINTS:
        return
    ck_dir = out_dir / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck_dir / f"epoch_{global_epoch + 1:03d}_{phase}.pt")

def _safe_div(a, b):
    return float(a) / float(b) if b else float("nan")

def pseudo_label_stats(pl):
    seen, seen_c1, acc, acc_p1, acc_p0, acc_ok, acc_p1_ok, acc_p0_ok, acc_t1 = [int(x) for x in pl]
    seen_c0 = seen - seen_c1
    acc_t0 = acc - acc_t1
    return {
        "pl_n_seen": seen,
        "pl_n_accepted": acc,
        "pl_accept_rate": _safe_div(acc, seen),
        "pl_pool_share_c1": _safe_div(seen_c1, seen),
        "pl_pred_share_c1": _safe_div(acc_p1, acc),
        "pl_precision": _safe_div(acc_ok, acc),
        "pl_precision_c0": _safe_div(acc_p0_ok, acc_p0),
        "pl_precision_c1": _safe_div(acc_p1_ok, acc_p1),
        "pl_coverage_true_c0": _safe_div(acc_t0, seen_c0),
        "pl_coverage_true_c1": _safe_div(acc_t1, seen_c1),
    }

def plot_curves(history, path):
    df = pd.DataFrame(history)
    df["x"] = range(1, len(df) + 1)
    boundary = (df["phase"] == "phase1").sum()
    fig, axes = plt.subplots(1, 4, figsize=(24, 4.5))
    axes[0].plot(df["x"], df["train_loss"], color="tab:red")
    axes[0].axvline(boundary + 0.5, ls="--", color="gray", alpha=0.6)
    axes[0].set_title("Train loss"); axes[0].set_xlabel("epoch")
    for col, lab in [("val_f1", "F1"), ("val_auc", "AUC"), ("val_recall", "Recall"), ("val_precision", "Precision")]:
        axes[1].plot(df["x"], df[col], label=lab)
    axes[1].axvline(boundary + 0.5, ls="--", color="gray", alpha=0.6)
    axes[1].set_ylim(0, 1.02); axes[1].legend(); axes[1].set_title("Validation metrics"); axes[1].set_xlabel("epoch")
    axes[2].plot(df["x"], df["mask_rate"], color="tab:green")
    axes[2].plot(df["x"], df["lambda_u"], color="tab:blue", ls=":")
    axes[2].axvline(boundary + 0.5, ls="--", color="gray", alpha=0.6)
    axes[2].set_ylim(0, 1.02); axes[2].set_title("mask_rate (vert) & lambda_u (bleu)"); axes[2].set_xlabel("epoch")
    if "pl_pred_share_c1" in df.columns:
        axes[3].plot(df["x"], df["pl_pred_share_c1"], color="tab:red",
                     label="classe 1 parmi les PL retenus")
        axes[3].plot(df["x"], df["pl_pool_share_c1"], color="tab:gray", ls="--",
                     label="classe 1 dans le pool (reel)")
        axes[3].plot(df["x"], df["pl_coverage_true_c1"], color="tab:purple", ls=":",
                     label="couverture des vrais classe 1")
        axes[3].plot(df["x"], df["pl_precision"], color="tab:orange",
                     label="justesse des PL")
        axes[3].axvline(boundary + 0.5, ls="--", color="gray", alpha=0.6)
        axes[3].set_ylim(0, 1.02); axes[3].legend(fontsize=7)
        axes[3].set_title("Composition des pseudo-labels"); axes[3].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def run(dataset_name, fraction):
    t0 = time.time()
    tb.set_seed(SEED)
    out_dir = OUTPUT_ROOT / f"{dataset_name}_{fraction}pct"
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = tb.DATA_ROOT / dataset_name / "images"

    df = pd.read_csv(tb.DATA_ROOT / dataset_name / "annotations.csv")
    labeled_df = df[(df["split"] == "train") & (df["label"].isin([0, 1])) & (df["label_tier"] <= fraction)].copy()
    unlabeled_df = df[(df["split"] == "train") & (df["label"].isin([0, 1])) & (df["label_tier"] > fraction)].copy()
    val_df = df[(df["split"] == "val") & (df["label"].isin([0, 1]))].copy()
    test_df = df[(df["split"] == "test") & (df["label"].isin([0, 1]))].copy()

    print(f"FixMatch+Focal INSTRUMENTE (21.3) | {dataset_name} {fraction}%")
    print(f"  Labellise: {len(labeled_df)} {labeled_df['label'].value_counts().to_dict()} | "
          f"Non-labellise: {len(unlabeled_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    weak_tf, strong_tf, eval_tf = build_augmentations()

    labeled_ds = LabeledDS(labeled_df, images_dir, weak_tf)
    if dataset_name in WEIGHTED_SAMPLER_DATASETS:
        counts = labeled_df["label"].value_counts().to_dict()
        w = labeled_df["label"].map(lambda l: 1.0 / counts[l]).values
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        labeled_loader = DataLoader(labeled_ds, batch_size=LABELED_BS, sampler=sampler,
                                     num_workers=2, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    else:
        labeled_loader = DataLoader(labeled_ds, batch_size=LABELED_BS, shuffle=True,
                                     num_workers=2, pin_memory=True, persistent_workers=True, prefetch_factor=2)

    unlabeled_ds = UnlabeledDS(unlabeled_df, images_dir, weak_tf, strong_tf)
    unlabeled_loader = DataLoader(unlabeled_ds, batch_size=UNLABELED_BS, shuffle=True,
                                   num_workers=6, pin_memory=True, persistent_workers=True, prefetch_factor=2)

    ev_kw = dict(num_workers=4, pin_memory=True, persistent_workers=False, prefetch_factor=2)
    val_loader = DataLoader(v.EvalDataset(val_df, images_dir, eval_tf), batch_size=64, shuffle=False, **ev_kw)
    test_loader = DataLoader(v.EvalDataset(test_df, images_dir, eval_tf), batch_size=64, shuffle=False, **ev_kw)

    torch.backends.cudnn.benchmark = True
    model = tb.build_model()
    focal = FocalLoss(gamma=FOCAL_GAMMA)
    scaler = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    history = []
    best_auc, best_state = -1.0, None
    global_epoch = 0

    print("\n--- Phase 1: tete seule (focal supervise) ---")
    tb.freeze_backbone(model, unfreeze_stages=None)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                  lr=PHASE1_LR, weight_decay=WEIGHT_DECAY)
    for _ in range(PHASE1_EPOCHS):
        model.train()
        tep = time.time()
        running = 0.0
        n = 0
        for x_l, y_l in labeled_loader:
            x_l, y_l = x_l.to(DEVICE), y_l.to(DEVICE)
            optimizer.zero_grad()
            with torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                loss = focal(model(x_l), y_l)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x_l.size(0)
            n += x_l.size(0)
        vm = tb.evaluate(model, val_loader)
        history.append({"phase": "phase1", "epoch": global_epoch + 1, "train_loss": running / max(n, 1),
                        "lambda_u": 0.0, "mask_rate": 0.0, "val_f1": vm["f1"], "val_auc": vm["auc"],
                        "val_recall": vm["recall"], "val_precision": vm["precision"], "val_fn": vm["fn"]})
        print(f"  [phase1] epoch {global_epoch+1} | loss {running/max(n,1):.4f} | "
              f"val F1 {vm['f1']:.4f} AUC {vm['auc']:.4f} Recall {vm['recall']:.4f} FN {vm['fn']} | "
              f"{time.time()-tep:.1f}s", flush=True)
        save_epoch_ckpt(model, out_dir, global_epoch, "phase1")
        if vm["auc"] > best_auc:
            best_auc, best_state = vm["auc"], {k: val.cpu().clone() for k, val in model.state_dict().items()}
        global_epoch += 1

    print("\n--- Phase 2: fine-tune stages 5-7 + FixMatch (focal supervise + consistance) ---")
    tb.freeze_backbone(model, unfreeze_stages=[5, 6, 7])
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                  lr=PHASE2_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PHASE2_EPOCHS)
    steps_per_epoch = len(unlabeled_loader)
    no_improve = 0
    pl = torch.zeros(9, dtype=torch.long, device=DEVICE)

    for _ in range(PHASE2_EPOCHS):
        model.train()
        lam = lambda_ramp(global_epoch)
        tep = time.time()
        labeled_iter = cycle(labeled_loader)
        running, mask_sum, mask_cnt = 0.0, 0.0, 0
        pl = torch.zeros(9, dtype=torch.long, device=DEVICE)
        for step, (xu_w, xu_s, yu_true) in enumerate(unlabeled_loader, 1):
            x_l, y_l = next(labeled_iter)
            x_l, y_l = x_l.to(DEVICE), y_l.to(DEVICE)
            xu_w, xu_s = xu_w.to(DEVICE), xu_s.to(DEVICE)
            yu_true = yu_true.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                sup_loss = focal(model(x_l), y_l)
                with torch.no_grad():
                    probs_w = torch.softmax(model(xu_w), dim=1)
                    conf, yhat = probs_w.max(dim=1)
                    accepted = conf >= FIXMATCH_TAU
                    mask = accepted.float()
                    p1 = yhat == 1
                    t1 = yu_true == 1
                    ok = yhat == yu_true
                    pl[0] += yu_true.numel()
                    pl[1] += t1.sum()
                    pl[2] += accepted.sum()
                    pl[3] += (accepted & p1).sum()
                    pl[4] += (accepted & ~p1).sum()
                    pl[5] += (accepted & ok).sum()
                    pl[6] += (accepted & p1 & ok).sum()
                    pl[7] += (accepted & ~p1 & ok).sum()
                    pl[8] += (accepted & t1).sum()
                logits_s = model(xu_s)
                ce_u = F.cross_entropy(logits_s, yhat, reduction="none")
                cons_loss = (ce_u * mask).mean()
                loss = sup_loss + lam * cons_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            mask_sum += mask.mean().item()
            mask_cnt += 1
            if step == 1 or step % 100 == 0 or step == steps_per_epoch:
                print(f"      [phase2 ep{global_epoch+1}] step {step}/{steps_per_epoch} | "
                      f"loss {loss.item():.4f} | mask {mask.mean().item():.3f}", flush=True)
        scheduler.step()

        vm = tb.evaluate(model, val_loader)
        mask_rate = mask_sum / max(mask_cnt, 1)
        pls = pseudo_label_stats(pl)
        row = {"phase": "phase2", "epoch": global_epoch + 1, "train_loss": running / max(mask_cnt, 1),
               "lambda_u": lam, "mask_rate": mask_rate, "val_f1": vm["f1"], "val_auc": vm["auc"],
               "val_recall": vm["recall"], "val_precision": vm["precision"], "val_fn": vm["fn"]}
        row.update(pls)
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(f"  [phase2] epoch {global_epoch+1} | lambda_u {lam:.3f} | mask_rate {mask_rate:.3f} | "
              f"loss {running/max(mask_cnt,1):.4f} | val F1 {vm['f1']:.4f} AUC {vm['auc']:.4f} "
              f"Recall {vm['recall']:.4f} FN {vm['fn']} | {time.time()-tep:.1f}s", flush=True)
        print(f"      [pseudo-labels] retenus {pls['pl_n_accepted']}/{pls['pl_n_seen']} "
              f"({pls['pl_accept_rate']:.3f}) | classe1 retenue {pls['pl_pred_share_c1']:.3f} "
              f"vs pool reel {pls['pl_pool_share_c1']:.3f} | justesse {pls['pl_precision']:.4f} "
              f"(c0 {pls['pl_precision_c0']:.4f} / c1 {pls['pl_precision_c1']:.4f}) | "
              f"couverture vrais c1 {pls['pl_coverage_true_c1']:.3f}", flush=True)
        save_epoch_ckpt(model, out_dir, global_epoch, "phase2")

        if vm["auc"] > best_auc:
            best_auc, best_state = vm["auc"], {k: val.cpu().clone() for k, val in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        global_epoch += 1
        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"  early stopping epoch {global_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), out_dir / "best_model.pt")
    print(f"\nCheckpoint sauvegarde -> {out_dir / 'best_model.pt'}")
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    print("\n--- Evaluation finale (TTA 11 vues) ---")
    val_labels, val_probs = v.tta_predict(model, val_loader, desc="TTA-val")
    test_labels, test_probs = v.tta_predict(model, test_loader, desc="TTA-test")

    thr_f1 = threshold_f1max(val_labels, val_probs)
    test_05 = v.metrics_from(test_labels, test_probs, 0.5)
    test_f1max = v.metrics_from(test_labels, test_probs, thr_f1)
    print(f"  TTA test seuil 0.5   : F1 {test_05.get('f1'):.4f} Recall {test_05['recall']:.4f} "
          f"Prec {test_05.get('precision'):.4f} FN {test_05['fn']} FP {test_05['fp']} AUC {test_05.get('auc'):.4f}")
    print(f"  TTA test seuil f1max : F1 {test_f1max.get('f1'):.4f} Recall {test_f1max['recall']:.4f} "
          f"Prec {test_f1max.get('precision'):.4f} FN {test_f1max['fn']} FP {test_f1max['fp']} (thr={thr_f1:.4f})")

    def load_test_metrics(root):
        p = root / f"{dataset_name}_{fraction}pct" / "run_summary.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return d.get("test_metrics") or d.get("final_tta_test_metrics")

    base = load_test_metrics(BASELINE_RUNS_ROOT)
    v2b = load_test_metrics(V2B_RUNS_ROOT)
    orig = load_test_metrics(ORIGINAL_FIXMATCH_ROOT)
    if orig:
        print(f"  [temoin] FixMatch+Focal ORIGINAL : F1 {orig.get('f1'):.4f} "
              f"Recall {orig['recall']:.4f} FN {orig['fn']} FP {orig['fp']} "
              f"<- doit correspondre au run present (~3-4e decimale)")
    if base:
        print(f"  [temoin] baseline supervisee : F1 {base['f1']:.4f} Recall {base['recall']:.4f} "
              f"FN {base['fn']} FP {base['fp']}")
    if v2b:
        print(f"  [temoin] V2b self-training   : F1 {v2b.get('f1'):.4f} Recall {v2b['recall']:.4f} "
              f"FN {v2b['fn']} FP {v2b['fp']}")

    print("\n--- Visualisations ---")
    plot_curves(history, out_dir / "training_curves.png")
    tb.plot_confusion_matrix(test_labels, (test_probs >= thr_f1).astype(float),
                              out_dir / "confusion_matrix_test_f1max.png", "Confusion matrix (test TTA, seuil f1max)")
    tb.plot_roc_curve(test_labels, test_probs, out_dir / "roc_curve.png")
    tb.plot_pr_curve(test_labels, test_probs, out_dir / "pr_curve.png")
    tb.generate_gradcam_samples(model, test_df, images_dir, eval_tf, out_dir / "gradcam_samples.png")

    np.savez_compressed(out_dir / "raw_scores_tta.npz",
                        val_labels=val_labels, val_probs=val_probs,
                        test_labels=test_labels, test_probs=test_probs)
    print("  Scores bruts TTA sauvegardes (raw_scores_tta.npz).")

    summary = {
        "dataset": dataset_name, "fraction": fraction,
        "method": "V2b FixMatch + Focal (instrumente 21.3)",
        "n_labeled": len(labeled_df), "n_unlabeled": len(unlabeled_df),
        "config": {"labeled_bs": LABELED_BS, "unlabeled_bs": UNLABELED_BS, "fixmatch_tau": FIXMATCH_TAU,
                    "lambda_u_max": LAMBDA_U_MAX, "ramp_T": RAMP_T, "focal_gamma": FOCAL_GAMMA},
        "final_tta_test_metrics_0.5": test_05,
        "final_tta_test_metrics_f1max": test_f1max,
        "f1max_threshold": thr_f1,
        "witness_baseline_test_metrics": base,
        "witness_v2b_test_metrics": v2b,
        "witness_original_fixmatch_test_metrics": orig,
        "pseudo_label_last_epoch": pseudo_label_stats(pl),
        "total_minutes": (time.time() - t0) / 60,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nResume -> {out_dir / 'run_summary.json'} ({summary['total_minutes']:.1f} min)")

def main():
    args = sys.argv[1:]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_file = open(OUTPUT_ROOT / "fixmatch_instrumented_log.txt", "a", encoding="utf-8")
    sys.stdout = tb.Tee(sys.__stdout__, log_file)

    if len(args) == 2:
        configs = [(args[0], int(args[1]))]
    else:
        configs = [(d, f) for d in ACTIVE_DATASETS for f in FRACTIONS]

    grand_t0 = time.time()
    print(f"\n\n########## 21.3 FixMatch+Focal INSTRUMENTE: {time.strftime('%Y-%m-%d %H:%M:%S')} ##########")
    print(f"Configs a traiter: {configs}")

    for i, (dataset_name, fraction) in enumerate(configs, start=1):
        out_dir = OUTPUT_ROOT / f"{dataset_name}_{fraction}pct"
        print(f"\n{'='*70}\n[{i}/{len(configs)} - {100*(i-1)//len(configs)}%] "
              f"INSTRUM 21.3 {dataset_name} ({fraction}%)\n{'='*70}")
        if (out_dir / "run_summary.json").exists():
            print("  Deja termine -> saute.")
            continue
        try:
            run(dataset_name, fraction)
        except Exception:
            print(f"  ERREUR sur {dataset_name} ({fraction}%) -- passage au suivant.")
            traceback.print_exc()
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    print(f"\n{'='*70}\nINSTRUM 21.3 TERMINE en {(time.time()-grand_t0)/60:.1f} min\n{'='*70}")
    sys.stdout = sys.__stdout__
    log_file.close()

if __name__ == "__main__":
    main()
