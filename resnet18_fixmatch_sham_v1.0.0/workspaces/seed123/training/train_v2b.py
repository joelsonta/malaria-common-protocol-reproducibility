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
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import train_baseline as tb

ACTIVE_DATASETS = ["iml", "nih", "bbbc041", "plasmocount"]
FRACTIONS = [1, 3, 5, 7, 10]

V2B_RUNS_ROOT = tb.RUNS_ROOT.parent / "runs_v2b"
BASELINE_RUNS_ROOT = tb.RUNS_ROOT

N_ROUNDS = 3
TAU_HEALTHY_START = 0.95
TAU_INFECTED_START = 0.98
TAU_DECAY = 0.05
TAU_FLOOR = 0.80
MAJORITY_CAP_RATIO = 3.0
MAJORITY_CAP_FLOOR = 50

LAMBDA_MAX = 1.0
RAMP_T = 10

TTA_ENABLED = True

PHASE1_EPOCHS = tb.PHASE1_EPOCHS
PHASE1_LR = tb.PHASE1_LR
PHASE2_EPOCHS = tb.PHASE2_EPOCHS
PHASE2_LR = tb.PHASE2_LR
EARLY_STOP_PATIENCE = tb.EARLY_STOP_PATIENCE
WEIGHT_DECAY = tb.WEIGHT_DECAY

DEVICE = tb.DEVICE
SEED = tb.SEED
IMAGE_SIZE = tb.IMAGE_SIZE
NUM_WORKERS = tb.NUM_WORKERS
PREFETCH_FACTOR = tb.PREFETCH_FACTOR

def lambda_ramp(global_epoch: int) -> float:
    t = min(global_epoch, RAMP_T)
    return LAMBDA_MAX * math.exp(-5.0 * (1.0 - t / RAMP_T) ** 2)

class V2bDataset(Dataset):

    def __init__(self, df, images_dir, transform):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
        self._warned = set()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx, _depth=0):
        row = self.df.iloc[idx]
        try:
            img = Image.open(self.images_dir / row["filename"]).convert("RGB")
        except (OSError, ValueError) as e:
            if row["filename"] not in self._warned:
                self._warned.add(row["filename"])
                print(f"  [WARN] image illisible ignoree: {row['filename']} ({e})")
            if _depth > 20:
                raise RuntimeError("Trop d'images corrompues consecutives.")
            return self.__getitem__(np.random.randint(0, len(self)), _depth=_depth + 1)
        return self.transform(img), int(row["label"]), int(row["is_pseudo"])

class EvalDataset(Dataset):

    def __init__(self, df, images_dir, transform):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.images_dir / row["filename"]).convert("RGB")
        return self.transform(img), int(row["label"])

def train_loader_kwargs():
    return dict(num_workers=NUM_WORKERS, pin_memory=True,
                persistent_workers=NUM_WORKERS > 0, prefetch_factor=PREFETCH_FACTOR)

def val_loader_kwargs():
    return dict(num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)

def eval_loader_kwargs():
    return dict(num_workers=4, pin_memory=True, persistent_workers=False, prefetch_factor=2)

@torch.no_grad()
def _collect_logits(model, loader):
    model.eval()
    logits_all, labels_all = [], []
    for imgs, labels in loader:
        logits = model(imgs.to(DEVICE))
        logits_all.append(logits.cpu())
        labels_all.append(labels)
    return torch.cat(logits_all), torch.cat(labels_all)

def fit_temperature(model, val_loader):
    logits, labels = _collect_logits(model, val_loader)
    T = nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([T], lr=0.01, max_iter=50)
    nll = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(logits / T.clamp(min=0.05), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(T.detach().clamp(0.5, 5.0).item())

@torch.no_grad()
def predict_prob_infected(model, loader, temperature=1.0, desc="pool"):
    model.eval()
    probs = []
    n_batches = len(loader)
    for i, (imgs, _) in enumerate(loader, 1):
        logits = model(imgs.to(DEVICE)) / temperature
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        if i == 1 or i % 50 == 0 or i == n_batches:
            print(f"      {desc}: {i}/{n_batches} batches", flush=True)
    return np.array(probs)

def select_pseudo_labels(pool_df, prob_infected, tau_healthy, tau_infected,
                          majority_class):
    pool = pool_df.reset_index(drop=True).copy()
    pool["p_inf"] = prob_infected

    inf_sel = pool[pool["p_inf"] >= tau_infected].copy()
    inf_sel["label"] = 1
    inf_sel["confidence"] = inf_sel["p_inf"]

    heal_sel = pool[(1.0 - pool["p_inf"]) >= tau_healthy].copy()
    heal_sel["label"] = 0
    heal_sel["confidence"] = 1.0 - heal_sel["p_inf"]

    sel_by_class = {0: heal_sel, 1: inf_sel}
    minority_class = 1 - majority_class
    n_minority = len(sel_by_class[minority_class])

    if n_minority == 0:
        cap = MAJORITY_CAP_FLOOR
    else:
        cap = int(round(MAJORITY_CAP_RATIO * n_minority))

    maj = sel_by_class[majority_class]
    if len(maj) > cap:
        maj = maj.sort_values("confidence", ascending=False).head(cap)
    sel_by_class[majority_class] = maj

    pseudo = pd.concat([sel_by_class[0], sel_by_class[1]], ignore_index=True)
    return pseudo[["filename", "label", "confidence"]], {
        "n_infected_selected": int((pseudo["label"] == 1).sum()),
        "n_healthy_selected": int((pseudo["label"] == 0).sum()),
        "n_infected_before_cap": len(inf_sel),
        "n_healthy_before_cap": len(heal_sel),
        "majority_class": int(majority_class),
        "cap_applied": int(cap),
    }

def train_student(dataset_name, combined_df, images_dir, val_loader, batch_size):
    train_tf, _ = tb.build_transforms()
    ds = V2bDataset(combined_df, images_dir, train_tf)

    use_weighted = dataset_name in tb.WEIGHTED_SAMPLER_DATASETS
    if use_weighted:
        counts = combined_df["label"].value_counts().to_dict()
        weights = combined_df["label"].map(lambda l: 1.0 / counts[l]).values
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, **train_loader_kwargs())
    else:
        train_loader = DataLoader(ds, batch_size=batch_size, shuffle=True, **train_loader_kwargs())

    model = tb.build_model()
    criterion = nn.CrossEntropyLoss(reduction="none")
    scaler = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    history = []

    best_auc, best_state = -1.0, None
    global_epoch = 0

    phases = [
        ("phase1", None, PHASE1_EPOCHS, PHASE1_LR, "none", PHASE1_EPOCHS),
        ("phase2", [5, 6, 7], PHASE2_EPOCHS, PHASE2_LR, "cosine", EARLY_STOP_PATIENCE),
    ]

    for phase_name, unfreeze, epochs, lr, sched_type, patience in phases:
        tb.freeze_backbone(model, unfreeze_stages=unfreeze)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=WEIGHT_DECAY)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
                     if sched_type == "cosine" else None)
        no_improve = 0

        for _ in range(epochs):
            model.train()
            lam = lambda_ramp(global_epoch)
            t0 = time.time()
            running = 0.0
            for imgs, labels, is_pseudo in train_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                is_pseudo = is_pseudo.to(DEVICE).bool()
                optimizer.zero_grad()
                with torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                    logits = model(imgs)
                    ce = criterion(logits, labels)
                    real_mask = ~is_pseudo
                    sup_loss = ce[real_mask].mean() if real_mask.any() else torch.zeros((), device=DEVICE)
                    pseudo_loss = ce[is_pseudo].mean() if is_pseudo.any() else torch.zeros((), device=DEVICE)
                    loss = sup_loss + lam * pseudo_loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += loss.item() * imgs.size(0)
            if scheduler:
                scheduler.step()

            train_loss = running / len(ds)
            val_metrics = tb.evaluate(model, val_loader)
            elapsed = time.time() - t0
            print(f"    [{phase_name}] epoch (global {global_epoch+1}) | lambda {lam:.3f} | "
                  f"loss {train_loss:.4f} | val F1 {val_metrics['f1']:.4f} "
                  f"AUC {val_metrics['auc']:.4f} Recall {val_metrics['recall']:.4f} "
                  f"FN {val_metrics['fn']} | {elapsed:.1f}s")

            history.append({"phase": phase_name, "global_epoch": global_epoch + 1, "lambda": lam,
                             "train_loss": train_loss, "val_f1": val_metrics["f1"],
                             "val_auc": val_metrics["auc"], "val_recall": val_metrics["recall"],
                             "val_precision": val_metrics["precision"], "val_fn": val_metrics["fn"]})

            if val_metrics["auc"] > best_auc:
                best_auc = val_metrics["auc"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            global_epoch += 1
            if no_improve >= patience:
                print(f"    early stopping ({phase_name}) global epoch {global_epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history

def tta_views(batch):
    v = [
        batch,
        TF.hflip(batch),
        TF.vflip(batch),
        TF.rotate(batch, 90),
        TF.rotate(batch, 180),
        TF.rotate(batch, 270),
        TF.hflip(TF.rotate(batch, 90)),
        TF.vflip(TF.rotate(batch, 90)),
        TF.rotate(batch, 15),
        TF.rotate(batch, -15),
        TF.rotate(batch, 10),
    ]
    return v

@torch.no_grad()
def tta_predict(model, loader, desc="TTA"):
    model.eval()
    all_probs, all_labels = [], []
    n_batches = len(loader)
    for i, (imgs, labels) in enumerate(loader, 1):
        imgs = imgs.to(DEVICE)
        acc = torch.zeros(imgs.size(0), device=DEVICE)
        views = tta_views(imgs)
        for view in views:
            logits = model(view)
            acc += torch.softmax(logits, dim=1)[:, 1]
        acc /= len(views)
        all_probs.extend(acc.cpu().numpy())
        all_labels.extend(labels.numpy())
        if i == 1 or i % 25 == 0 or i == n_batches:
            print(f"      {desc}: {i}/{n_batches} batches", flush=True)
    return np.array(all_labels), np.array(all_probs)

def metrics_from(labels, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    out = {"fn": int(fn), "fp": int(fp), "tn": int(tn), "tp": int(tp),
           "recall": recall_score(labels, preds, zero_division=0), "threshold": float(threshold)}
    if len(set(labels)) > 1:
        out["f1"] = f1_score(labels, preds)
        out["precision"] = precision_score(labels, preds, zero_division=0)
        out["auc"] = roc_auc_score(labels, probs)
    return out

def plot_v2b_curves(history, path):
    df = pd.DataFrame(history).reset_index(drop=True)
    df["x"] = range(1, len(df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    ax0 = axes[0]
    ax0.plot(df["x"], df["train_loss"], color="tab:red", label="train loss")
    ax0.set_xlabel("Epoch (cumule sur les rounds)")
    ax0.set_ylabel("Train loss", color="tab:red")
    ax0.set_title("Train loss & lambda(t)")
    ax0b = ax0.twinx()
    ax0b.plot(df["x"], df["lambda"], color="tab:blue", linestyle=":", label="lambda")
    ax0b.set_ylabel("lambda", color="tab:blue")
    ax0b.set_ylim(0, 1.05)

    ax1 = axes[1]
    for col, label in [("val_f1", "F1"), ("val_auc", "AUC"),
                        ("val_recall", "Recall"), ("val_precision", "Precision")]:
        ax1.plot(df["x"], df[col], label=label)
    ax1.set_ylim(0, 1.02)
    ax1.set_title("Validation metrics")
    ax1.set_xlabel("Epoch (cumule sur les rounds)")
    ax1.legend()

    starts = df.groupby("round")["x"].min().values[1:]
    for b in starts:
        for ax in (ax0, ax1):
            ax.axvline(b - 0.5, linestyle="--", color="gray", alpha=0.5)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def load_teacher_or_train(dataset_name, fraction, labeled_df, val_loader, images_dir, batch_size):
    ckpt = BASELINE_RUNS_ROOT / f"{dataset_name}_{fraction}pct" / "best_model.pt"
    model = tb.build_model()
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        print(f"  Teacher round 1 = checkpoint baseline {ckpt.name} (reutilise, gratuit)")
        return model
    print(f"  [!] Pas de checkpoint baseline pour {dataset_name}_{fraction}pct -- "
          f"teacher entraine a partir du labellise seul.")
    combined = labeled_df.assign(is_pseudo=0)
    model, _ = train_student(dataset_name, combined, images_dir, val_loader, batch_size)
    return model

def run_config(dataset_name, fraction, batch_size):
    t0 = time.time()
    tb.set_seed(SEED)
    out_dir = V2B_RUNS_ROOT / f"{dataset_name}_{fraction}pct"
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = tb.DATA_ROOT / dataset_name / "images"

    df = pd.read_csv(tb.DATA_ROOT / dataset_name / "annotations.csv")
    labeled_df = df[(df["split"] == "train") & (df["label"].isin([0, 1])) & (df["label_tier"] <= fraction)].copy()
    pool_df = df[(df["split"] == "train") & (df["label"].isin([0, 1])) & (df["label_tier"] > fraction)].copy()
    val_df = df[(df["split"] == "val") & (df["label"].isin([0, 1]))].copy()
    test_df = df[(df["split"] == "test") & (df["label"].isin([0, 1]))].copy()

    labeled_counts = labeled_df["label"].value_counts().to_dict()
    majority_class = 0 if labeled_counts.get(0, 0) >= labeled_counts.get(1, 0) else 1

    print(f"  Labellise: {len(labeled_df)} {labeled_counts} | Pool non-labellise: {len(pool_df)} | "
          f"Val: {len(val_df)} | Test: {len(test_df)} | classe majoritaire: {majority_class}")

    _, eval_tf = tb.build_transforms()
    val_loader = DataLoader(EvalDataset(val_df, images_dir, eval_tf), batch_size=batch_size,
                             shuffle=False, **val_loader_kwargs())
    pool_loader = DataLoader(EvalDataset(pool_df, images_dir, eval_tf), batch_size=batch_size,
                              shuffle=False, **eval_loader_kwargs())
    test_loader = DataLoader(EvalDataset(test_df, images_dir, eval_tf), batch_size=batch_size,
                              shuffle=False, **eval_loader_kwargs())

    teacher = load_teacher_or_train(dataset_name, fraction, labeled_df, val_loader, images_dir, batch_size)

    rounds_log = []
    student = teacher
    full_history = []

    for r in range(1, N_ROUNDS + 1):
        tau_h = max(TAU_FLOOR, TAU_HEALTHY_START - (r - 1) * TAU_DECAY)
        tau_i = max(TAU_FLOOR, TAU_INFECTED_START - (r - 1) * TAU_DECAY)
        print(f"\n  === Round {r}/{N_ROUNDS} | tau_healthy={tau_h:.2f} tau_infected={tau_i:.2f} ===")

        temperature = fit_temperature(teacher, val_loader)
        print(f"    Temperature calibree: {temperature:.3f}")

        print(f"    Prediction du teacher sur le pool ({len(pool_df)} images), patientez...", flush=True)
        prob_inf = predict_prob_infected(teacher, pool_loader, temperature)
        pseudo_df, sel_info = select_pseudo_labels(pool_df, prob_inf, tau_h, tau_i, majority_class)
        print(f"    Pseudo-labels retenus: {sel_info['n_infected_selected']} infected + "
              f"{sel_info['n_healthy_selected']} healthy "
              f"(avant cap: {sel_info['n_infected_before_cap']} inf / "
              f"{sel_info['n_healthy_before_cap']} heal)")

        combined = pd.concat([
            labeled_df[["filename", "label"]].assign(is_pseudo=0),
            pseudo_df[["filename", "label"]].assign(is_pseudo=1),
        ], ignore_index=True)

        student, hist = train_student(dataset_name, combined, images_dir, val_loader, batch_size)
        for h in hist:
            h["round"] = r
        full_history.extend(hist)

        val_m = tb.evaluate(student, val_loader)
        test_m = tb.evaluate(student, test_loader)
        print(f"    Round {r} student -- val F1 {val_m['f1']:.4f} AUC {val_m['auc']:.4f} | "
              f"test F1 {test_m['f1']:.4f} Recall {test_m['recall']:.4f} FN {test_m['fn']}")

        rounds_log.append({"round": r, "tau_healthy": tau_h, "tau_infected": tau_i,
                            "temperature": temperature, **sel_info,
                            "n_labeled": len(labeled_df), "n_pseudo": len(pseudo_df),
                            "val_metrics": val_m, "test_metrics_std_eval": test_m})
        teacher = student
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    print("\n  --- Evaluation finale (TTA 11 vues) ---")
    if TTA_ENABLED:
        val_labels, val_probs = tta_predict(student, val_loader)
        test_labels, test_probs = tta_predict(student, test_loader)
    else:
        val_labels, val_probs = tb.get_predictions(student, val_loader)
        test_labels, test_probs = tb.get_predictions(student, test_loader)

    opt_thr = tb.find_optimal_threshold(val_labels, val_probs)
    test_tta_05 = metrics_from(test_labels, test_probs, 0.5)
    test_tta_opt = metrics_from(test_labels, test_probs, opt_thr)
    print(f"    TTA test seuil 0.5 : F1 {test_tta_05.get('f1'):.4f} "
          f"Recall {test_tta_05['recall']:.4f} FN {test_tta_05['fn']} AUC {test_tta_05.get('auc'):.4f}")

    baseline_summary_path = BASELINE_RUNS_ROOT / f"{dataset_name}_{fraction}pct" / "run_summary.json"
    baseline_test = None
    if baseline_summary_path.exists():
        baseline_test = json.loads(baseline_summary_path.read_text())["test_metrics"]
        print(f"    Baseline supervisee (rappel) : F1 {baseline_test['f1']:.4f} "
              f"Recall {baseline_test['recall']:.4f} FN {baseline_test['fn']} AUC {baseline_test['auc']:.4f}")
        print(f"    -> delta F1 (V2b TTA - baseline) : "
              f"{test_tta_05.get('f1', 0) - baseline_test['f1']:+.4f}")

    print("  --- Generation des visualisations (student final) ---")
    plot_v2b_curves(full_history, out_dir / "training_curves.png")
    tb.plot_confusion_matrix(test_labels, test_probs, out_dir / "confusion_matrix_test_tta.png",
                              "Confusion matrix (test TTA, seuil 0.5)")
    tb.plot_confusion_matrix(test_labels, (test_probs >= opt_thr).astype(float),
                              out_dir / "confusion_matrix_test_tta_optimal.png",
                              "Confusion matrix (test TTA, seuil optimal)")
    tb.plot_roc_curve(test_labels, test_probs, out_dir / "roc_curve.png")
    tb.plot_pr_curve(test_labels, test_probs, out_dir / "pr_curve.png")
    tb.generate_gradcam_samples(student, test_df, images_dir, eval_tf, out_dir / "gradcam_samples.png")

    torch.save(student.state_dict(), out_dir / "best_model.pt")
    pd.DataFrame(full_history).to_csv(out_dir / "history.csv", index=False)

    summary = {
        "dataset": dataset_name, "fraction": fraction, "method": "V2b pseudo-labeling",
        "n_labeled": len(labeled_df), "n_pool": len(pool_df),
        "n_val": len(val_df), "n_test": len(test_df),
        "batch_size": batch_size, "n_rounds": N_ROUNDS,
        "config": {"tau_healthy_start": TAU_HEALTHY_START, "tau_infected_start": TAU_INFECTED_START,
                    "tau_decay": TAU_DECAY, "tau_floor": TAU_FLOOR,
                    "majority_cap_ratio": MAJORITY_CAP_RATIO, "lambda_max": LAMBDA_MAX,
                    "ramp_T": RAMP_T, "tta_enabled": TTA_ENABLED},
        "rounds": rounds_log,
        "final_tta_test_metrics": test_tta_05,
        "final_tta_test_metrics_optimal_threshold": test_tta_opt,
        "optimal_threshold": opt_thr,
        "baseline_test_metrics": baseline_test,
        "total_minutes": (time.time() - t0) / 60,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  Resume -> {out_dir / 'run_summary.json'} ({summary['total_minutes']:.1f} min)")

def main():
    args = sys.argv[1:]
    V2B_RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    log_file = open(V2B_RUNS_ROOT / "v2b_log.txt", "a", encoding="utf-8")
    sys.stdout = tb.Tee(sys.__stdout__, log_file)
    torch.backends.cudnn.benchmark = True

    if len(args) == 2:
        configs = [(args[0], int(args[1]))]
    else:
        configs = [(d, f) for d in ACTIVE_DATASETS for f in FRACTIONS]

    grand_t0 = time.time()
    print(f"\n\n########## V2b PSEUDO-LABELING: {time.strftime('%Y-%m-%d %H:%M:%S')} ##########")
    print(f"Configs a traiter: {configs}")

    for i, (dataset_name, fraction) in enumerate(configs, start=1):
        out_dir = V2B_RUNS_ROOT / f"{dataset_name}_{fraction}pct"
        print(f"\n{'='*70}\n[{i}/{len(configs)}] V2b {dataset_name} ({fraction}%)\n{'='*70}")
        if (out_dir / "run_summary.json").exists():
            print("  Deja termine -> saute.")
            continue
        raw = max(len(pd.read_csv(tb.DATA_ROOT / dataset_name / "annotations.csv")
                       .query("split=='train' and label in [0,1] and label_tier<=@fraction")) // 4, 4)
        batch_size = min(tb.BATCH_SIZE, raw)
        print(f"  Batch size: {batch_size}")
        try:
            run_config(dataset_name, fraction, batch_size)
        except Exception:
            print(f"  ERREUR sur {dataset_name} ({fraction}%) -- passage au suivant.")
            traceback.print_exc()
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    print(f"\n{'='*70}\nV2b TERMINE en {(time.time()-grand_t0)/60:.1f} min\n{'='*70}")
    sys.stdout = sys.__stdout__
    log_file.close()

if __name__ == "__main__":
    main()
