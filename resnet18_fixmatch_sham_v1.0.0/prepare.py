"""Stage the v1.0.0 splits and adapt copied training code for ResNet-18.

This script never starts training and never edits the tagged release or images.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RELEASE = ROOT / "malaria_ssl_budget_matched_reproducibility-v1.0.0"
IMAGES = ROOT / "malaria-data-v1.0.0" / "processing" / "data_processed"
COMMIT = "0e3a83d0fa5db71fec55933c7032604a57b26812"
SEEDS = (7, 42, 123, 314, 2024)

OLD_MODEL = '''def build_model():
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
'''

NEW_MODEL = '''def build_model():
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Sequential(
        nn.Linear(512, 512),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(512, 2),
    )
    return model.to(DEVICE)

def freeze_backbone(model, unfreeze_stages=None):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    if unfreeze_stages is not None:
        if unfreeze_stages != [5, 6, 7]:
            raise ValueError(f"Unsupported frozen-stage mapping: {unfreeze_stages}")
        for layer in (model.layer3, model.layer4):
            for p in layer.parameters():
                p.requires_grad = True
'''


def replace_once(text: str, old: str, new: str, path: Path) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one exact adaptation site in {path}: {old[:70]!r}")
    return text.replace(old, new, 1)


def adapt(workspace: Path) -> None:
    training = workspace / "training"
    baseline = training / "train_baseline.py"
    text = baseline.read_text()
    text = replace_once(
        text,
        "from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny",
        "from torchvision.models import ResNet18_Weights, resnet18",
        baseline,
    )
    text = replace_once(text, OLD_MODEL, NEW_MODEL, baseline)
    text = replace_once(
        text, "target_layer = model.features[7][-1]",
        "target_layer = model.layer4[-1]", baseline,
    )
    baseline.write_text(text)

    for name in ("train_v2b_fixmatch.py", "train_v2b_sham.py"):
        path = training / name
        text = replace_once(
            path.read_text(),
            "EARLY_STOP_PATIENCE = tb.EARLY_STOP_PATIENCE",
            "EARLY_STOP_PATIENCE = PHASE2_EPOCHS + 1  # fixed updates in both arms",
            path,
        )
        text = replace_once(
            text, '    print("\\n--- Phase 2:',
            '    phase1_updates = int(optimizer.state[model.fc[-1].weight]["step"].item())\n\n'
            '    print("\\n--- Phase 2:', path,
        )
        text = replace_once(
            text, '    if best_state is not None:\n        model.load_state_dict(best_state)',
            '    phase2_updates = int(optimizer.state[model.fc[-1].weight]["step"].item())\n\n'
            '    if best_state is not None:\n        model.load_state_dict(best_state)', path,
        )
        text = replace_once(
            text, '"n_labeled": len(labeled_df), "n_unlabeled": len(unlabeled_df),',
            '"n_labeled": len(labeled_df), "n_unlabeled": len(unlabeled_df),\n'
            '        "phase1_updates": phase1_updates, "phase2_updates": phase2_updates,', path,
        )
        text = replace_once(
            text, 'scaler = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))',
            'scaler = torch.amp.GradScaler(enabled=False)  # bf16 needs no loss scaling', path,
        )
        old_autocast = 'torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda"))'
        if text.count(old_autocast) != 2:
            raise RuntimeError(f"Expected two autocast sites in {path}")
        text = text.replace(
            old_autocast,
            'torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, '
            'enabled=(DEVICE.type == "cuda"))',
        )
        text = replace_once(
            text, '"phase1_updates": phase1_updates, "phase2_updates": phase2_updates,',
            '"phase1_updates": phase1_updates, "phase2_updates": phase2_updates,\n'
            '        "precision": "cuda_bfloat16_no_grad_scaler",', path,
        )
        path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append",
                        help="Stage selected seeds; default: all five")
    args = parser.parse_args()
    actual = subprocess.check_output(
        ["git", "-C", str(RELEASE), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != COMMIT:
        parser.error(f"Release commit mismatch: {actual}")
    for seed in args.seed or SEEDS:
        workspace = HERE / "workspaces" / f"seed{seed}"
        if workspace.exists():
            print(f"Already staged: {workspace}")
            continue
        workspace.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            sys.executable, str(RELEASE / "scripts" / "prepare_training_workspace.py"),
            "--seed", str(seed), "--images-root", str(IMAGES),
            "--output", str(workspace),
        ], check=True)
        adapt(workspace)
        print(f"ResNet-18 adaptation ready: {workspace}")


if __name__ == "__main__":
    main()
