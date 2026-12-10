import gc
import json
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
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

DATA_ROOT = Path(__file__).parent.parent / "data_processed"
RUNS_ROOT = Path(__file__).parent / "runs_focal_only"
FOCAL_GAMMA = 2.0

DATASETS_TO_RUN = [
    "iml", "nih", "bbbc041", "plasmocount",
]
LABEL_FRACTION = 100
WEIGHTED_SAMPLER_DATASETS = {"iml", "bbbc041", "plasmocount"}

SEED = 2024
IMAGE_SIZE = 224

BATCH_SIZE = 64
NUM_WORKERS = 8
PREFETCH_FACTOR = 2

N_GRADCAM_SAMPLES = 8

PHASE1_EPOCHS = 5
PHASE1_LR = 1e-3

PHASE2_EPOCHS = 20
PHASE2_LR = 1e-4
EARLY_STOP_PATIENCE = 7
WEIGHT_DECAY = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class Tee:

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

class MalariaDataset(Dataset):
    def __init__(self, df: pd.DataFrame, images_dir: Path, transform):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
        self._warned_files = set()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx, _depth=0):
        row = self.df.iloc[idx]
        path = self.images_dir / row["filename"]
        try:
            img = Image.open(path).convert("RGB")
        except (OSError, ValueError) as e:
            if row["filename"] not in self._warned_files:
                self._warned_files.add(row["filename"])
                print(f"  [WARN] image illisible ignoree: {path} ({e})")
            if _depth > 20:
                raise RuntimeError("Trop d'images corrompues consecutives -- verifier le dataset.")
            return self.__getitem__(np.random.randint(0, len(self)), _depth=_depth + 1)
        img = self.transform(img)
        return img, int(row["label"])

def build_transforms():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, eval_tf

def load_splits(dataset_name: str, fraction: int):
    csv_path = DATA_ROOT / dataset_name / "annotations.csv"
    df = pd.read_csv(csv_path)

    train_df = df[(df["split"] == "train") & (df["label"].isin([0, 1]))]
    if fraction != 100:
        train_df = train_df[train_df["label_tier"] <= fraction]

    val_df = df[(df["split"] == "val") & (df["label"].isin([0, 1]))]
    test_df = df[(df["split"] == "test") & (df["label"].isin([0, 1]))]

    return train_df, val_df, test_df

def build_model():
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[2] = nn.Sequential(
        nn.Linear(768, 512),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(512, 2),
    )
    return model.to(DEVICE)

def freeze_backbone(model, unfreeze_stages=None):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if unfreeze_stages:
        for i in unfreeze_stages:
            for p in model.features[i].parameters():
                p.requires_grad = True

@torch.no_grad()
def get_predictions(model, loader):
    model.eval()
    all_probs, all_labels = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_probs)

def compute_metrics(labels, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    return {
        "f1": f1_score(labels, preds),
        "recall": recall_score(labels, preds),
        "precision": precision_score(labels, preds),
        "auc": roc_auc_score(labels, probs),
        "fn": int(fn), "fp": int(fp), "tn": int(tn), "tp": int(tp),
        "threshold": float(threshold),
    }

def find_optimal_threshold(labels, probs):
    fpr, tpr, thresholds = roc_curve(labels, probs)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return float(thresholds[best_idx])

def evaluate(model, loader):
    labels, probs = get_predictions(model, loader)
    return compute_metrics(labels, probs)

def save_progress(history, output_dir, dataset_name, fraction, phase_name, epoch, epochs, batch_size):
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    status = {
        "dataset": dataset_name, "label_fraction": fraction, "batch_size": batch_size,
        "phase": phase_name, "epoch": epoch, "epochs_total": epochs,
        "state": "in_progress", "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(output_dir / "status.json", "w") as f:
        json.dump(status, f, indent=2)

def train_one_phase(model, train_loader, val_loader, epochs, lr, scheduler_type,
                     early_stop_patience, criterion, scaler, phase_name, history,
                     output_dir=None, dataset_name=None, fraction=None, batch_size=None):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = None
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = -1.0
    best_state = None
    epochs_no_improve = 0
    phase_t0 = time.time()

    for epoch in range(epochs):
        model.train()
        epoch_t0 = time.time()
        running_loss = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            with torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * imgs.size(0)

        if scheduler:
            scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        val_metrics = evaluate(model, val_loader)
        elapsed = time.time() - epoch_t0

        print(f"  epoch {epoch+1:>2}/{epochs} | loss {train_loss:.4f} | "
              f"val F1 {val_metrics['f1']:.4f} AUC {val_metrics['auc']:.4f} "
              f"Recall {val_metrics['recall']:.4f} FN {val_metrics['fn']} | {elapsed:.1f}s")

        history.append({
            "phase": phase_name, "epoch": epoch + 1, "train_loss": train_loss,
            "val_f1": val_metrics["f1"], "val_auc": val_metrics["auc"],
            "val_recall": val_metrics["recall"], "val_precision": val_metrics["precision"],
            "val_fn": val_metrics["fn"], "epoch_seconds": elapsed,
        })

        if output_dir is not None:
            save_progress(history, output_dir, dataset_name, fraction, phase_name,
                           epoch + 1, epochs, batch_size)

        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                print(f"  early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    phase_seconds = time.time() - phase_t0
    return model, phase_seconds

def plot_training_curves(history, path):
    df = pd.DataFrame(history)
    df["global_epoch"] = range(1, len(df) + 1)
    phase_boundary = (df["phase"] == "phase1").sum()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(df["global_epoch"], df["train_loss"], color="tab:red")
    axes[0].axvline(phase_boundary + 0.5, linestyle="--", color="gray", alpha=0.6)
    axes[0].set_title("Train loss")
    axes[0].set_xlabel("Epoch (global)")
    axes[0].set_ylabel("Loss")

    for col, label in [("val_f1", "F1"), ("val_auc", "AUC"),
                        ("val_recall", "Recall"), ("val_precision", "Precision")]:
        axes[1].plot(df["global_epoch"], df[col], label=label)
    axes[1].axvline(phase_boundary + 0.5, linestyle="--", color="gray", alpha=0.6)
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch (global)")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_confusion_matrix(labels, probs, path, title):
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["healthy", "infected"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["healthy", "infected"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_roc_curve(labels, probs, path):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curve (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_pr_curve(labels, probs, path):
    precision, recall, _ = precision_recall_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def generate_gradcam_samples(model, test_df, images_dir, eval_tf, path, n=N_GRADCAM_SAMPLES):
    target_layer = model.features[7][-1]
    cam = GradCAM(model=model, target_layers=[target_layer])

    sample_df = test_df.sample(n=min(n, len(test_df)), random_state=SEED)
    fig, axes = plt.subplots(2, (len(sample_df) + 1) // 2, figsize=(3 * ((len(sample_df) + 1) // 2), 6))
    axes = axes.flatten()

    for ax, (_, row) in zip(axes, sample_df.iterrows()):
        img = Image.open(images_dir / row["filename"]).convert("RGB")
        input_tensor = eval_tf(img).unsqueeze(0).to(DEVICE)
        rgb_img = np.array(img.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32) / 255.0

        grayscale_cam = cam(input_tensor=input_tensor)[0]
        overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        ax.imshow(overlay)
        ax.set_title(row["label_name"], fontsize=9)
        ax.axis("off")

    for ax in axes[len(sample_df):]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    del cam

def run_dataset(dataset_name: str, fraction: int, batch_size: int = BATCH_SIZE):
    total_t0 = time.time()
    set_seed(SEED)

    output_dir = RUNS_ROOT / f"{dataset_name}_{fraction}pct"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = DATA_ROOT / dataset_name / "images"

    train_df, val_df, test_df = load_splits(dataset_name, fraction)
    print(f"Dataset: {dataset_name} | Fraction: {fraction}% | Batch size: {batch_size}")
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Train label distribution: {train_df['label_name'].value_counts().to_dict()}")

    train_tf, eval_tf = build_transforms()
    train_ds = MalariaDataset(train_df, images_dir, train_tf)
    val_ds = MalariaDataset(val_df, images_dir, eval_tf)
    test_ds = MalariaDataset(test_df, images_dir, eval_tf)

    loader_kwargs = dict(num_workers=NUM_WORKERS, pin_memory=True,
                          persistent_workers=NUM_WORKERS > 0, prefetch_factor=PREFETCH_FACTOR)

    if dataset_name in WEIGHTED_SAMPLER_DATASETS:
        class_counts = train_df["label"].value_counts().to_dict()
        weights = train_df["label"].map(lambda l: 1.0 / class_counts[l]).values
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, **loader_kwargs)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kwargs)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)

    model = build_model()
    criterion = FocalLoss(gamma=FOCAL_GAMMA)
    scaler = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    history = []

    print("\n--- Phase 1: head only ---")
    freeze_backbone(model, unfreeze_stages=None)
    model, phase1_seconds = train_one_phase(
        model, train_loader, val_loader, PHASE1_EPOCHS, PHASE1_LR,
        scheduler_type=None, early_stop_patience=PHASE1_EPOCHS,
        criterion=criterion, scaler=scaler, phase_name="phase1", history=history,
        output_dir=output_dir, dataset_name=dataset_name, fraction=fraction, batch_size=batch_size)
    print(f"  Phase 1 duree: {phase1_seconds/60:.1f} min")

    print("\n--- Phase 2: fine-tune stages 5-7 ---")
    freeze_backbone(model, unfreeze_stages=[5, 6, 7])
    model, phase2_seconds = train_one_phase(
        model, train_loader, val_loader, PHASE2_EPOCHS, PHASE2_LR,
        scheduler_type="cosine", early_stop_patience=EARLY_STOP_PATIENCE,
        criterion=criterion, scaler=scaler, phase_name="phase2", history=history,
        output_dir=output_dir, dataset_name=dataset_name, fraction=fraction, batch_size=batch_size)
    print(f"  Phase 2 duree: {phase2_seconds/60:.1f} min")

    print("\n--- Recherche du seuil optimal (indice de Youden, sur val) ---")
    val_labels, val_probs = get_predictions(model, val_loader)
    optimal_threshold = find_optimal_threshold(val_labels, val_probs)
    print(f"  Seuil optimal: {optimal_threshold:.4f} (0.5 par defaut)")

    print("\n--- Test set evaluation ---")
    test_labels, test_probs = get_predictions(model, test_loader)
    test_metrics_default = compute_metrics(test_labels, test_probs, threshold=0.5)
    test_metrics_optimal = compute_metrics(test_labels, test_probs, threshold=optimal_threshold)
    print("  Seuil 0.5:")
    for k, v in test_metrics_default.items():
        print(f"    {k}: {v}")
    print("  Seuil optimal:")
    for k, v in test_metrics_optimal.items():
        print(f"    {k}: {v}")

    print("\n--- Generation des rapports/visualisations ---")
    plot_training_curves(history, output_dir / "training_curves.png")
    plot_confusion_matrix(val_labels, val_probs, output_dir / "confusion_matrix_val.png", "Confusion matrix (val, best epoch)")
    plot_confusion_matrix(test_labels, test_probs, output_dir / "confusion_matrix_test.png", "Confusion matrix (test, seuil 0.5)")
    plot_confusion_matrix(test_labels, (test_probs >= optimal_threshold).astype(float),
                           output_dir / "confusion_matrix_test_optimal.png", "Confusion matrix (test, seuil optimal)")
    plot_roc_curve(test_labels, test_probs, output_dir / "roc_curve.png")
    plot_pr_curve(test_labels, test_probs, output_dir / "pr_curve.png")
    generate_gradcam_samples(model, test_df, images_dir, eval_tf, output_dir / "gradcam_samples.png")
    print("  Visualisations sauvegardees.")

    np.savez_compressed(output_dir / "raw_scores.npz",
                        val_labels=val_labels, val_probs=val_probs,
                        test_labels=test_labels, test_probs=test_probs)
    print("  Scores bruts sauvegardes (raw_scores.npz).")

    total_seconds = time.time() - total_t0
    torch.save(model.state_dict(), output_dir / "best_model.pt")

    summary = {
        "dataset": dataset_name, "label_fraction": fraction,
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "optimal_threshold": optimal_threshold,
        "test_metrics": test_metrics_default,
        "test_metrics_optimal_threshold": test_metrics_optimal,
        "timing_seconds": {
            "phase1": phase1_seconds, "phase2": phase2_seconds, "total": total_seconds,
        },
        "hyperparameters": {
            "image_size": IMAGE_SIZE, "batch_size": batch_size, "num_workers": NUM_WORKERS,
            "seed": SEED, "weighted_sampler": dataset_name in WEIGHTED_SAMPLER_DATASETS,
            "phase1_epochs": PHASE1_EPOCHS, "phase1_lr": PHASE1_LR,
            "phase2_epochs": PHASE2_EPOCHS, "phase2_lr": PHASE2_LR,
            "early_stop_patience": EARLY_STOP_PATIENCE, "weight_decay": WEIGHT_DECAY,
            "unfreeze_stages_phase2": [5, 6, 7], "optimizer": "Adam",
            "scheduler_phase2": "cosine", "mixed_precision": DEVICE.type == "cuda",
            "criterion": f"FocalLoss(gamma={FOCAL_GAMMA})",
        },
    }
    with open(output_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(output_dir / "status.json", "w") as f:
        json.dump({"dataset": dataset_name, "label_fraction": fraction, "batch_size": batch_size,
                    "state": "completed", "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

    print(f"\nTemps total: {total_seconds/60:.1f} min "
          f"(Phase 1: {phase1_seconds/60:.1f} min, Phase 2: {phase2_seconds/60:.1f} min)")
    print(f"Checkpoint -> {output_dir / 'best_model.pt'}")

def run_dataset_with_oom_retry(dataset_name: str, fraction: int, start_batch_size: int):
    batch_size = start_batch_size
    while True:
        try:
            run_dataset(dataset_name, fraction, batch_size=batch_size)
            return batch_size
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size <= 8:
                print(f"  OOM persistant meme a batch_size={batch_size} -- abandon de {dataset_name}.")
                raise
            batch_size //= 2
            print(f"  [OOM] Manque de VRAM -- nouvel essai sur {dataset_name} avec batch_size={batch_size}.")

def main():
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = RUNS_ROOT / "training_log.txt"
    log_file = open(log_path, "a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    torch.backends.cudnn.benchmark = True

    grand_t0 = time.time()
    print(f"\n\n########## NOUVELLE SESSION: {time.strftime('%Y-%m-%d %H:%M:%S')} ##########")

    current_batch_size = BATCH_SIZE

    for i, dataset_name in enumerate(DATASETS_TO_RUN, start=1):
        output_dir = RUNS_ROOT / f"{dataset_name}_{LABEL_FRACTION}pct"
        summary_path = output_dir / "run_summary.json"

        print(f"\n{'='*70}")
        print(f"[{i}/{len(DATASETS_TO_RUN)}] {dataset_name} ({LABEL_FRACTION}%)")
        print(f"{'='*70}")

        if summary_path.exists():
            print(f"  Deja termine (run_summary.json present) -> saute.")
            continue

        try:
            current_batch_size = run_dataset_with_oom_retry(dataset_name, LABEL_FRACTION, current_batch_size)
        except Exception:
            print(f"  ERREUR sur {dataset_name} -- passage au suivant.")
            traceback.print_exc()
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    grand_total = time.time() - grand_t0
    print(f"\n{'='*70}")
    print(f"BOUCLE TERMINEE en {grand_total/60:.1f} min")
    print(f"{'='*70}")

    sys.stdout = sys.__stdout__
    log_file.close()

if __name__ == "__main__":
    main()
