"""Read-only protocol checks plus new traceability files for completed pairs."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PROTOCOL_SHA = "ff3d9b0c2c1d4ea2f735bea3252a0d2bb14dd289e08ff29675429457c2d73c34"
RELEASE_MANIFEST_SHA = "e4588ec35dd85310152376c28d71c4c2a6f0116a27d55120cc7046719a7c1dbc"
WEIGHT_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
ARMS = (("fixmatch", "runs_v2b_fixmatch"), ("sham", "runs_sham_fixmatch"))
FIELDS = ("image_id", "image_relpath", "dataset", "split", "label", "prob_infected",
          "seed", "budget_pct", "regime", "checkpoint_sha256")


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_code(root: Path, selections: list[tuple[int, str, int]]) -> None:
    if sha(root / "PROTOCOL_2026-11-28.md") != PROTOCOL_SHA:
        raise RuntimeError("Dated common protocol changed")
    if sha(root / "reference_release_v1.0.0" / "MANIFEST_SHA256.txt") != RELEASE_MANIFEST_SHA:
        raise RuntimeError("v1.0.0 release manifest changed")
    manifest = json.loads((root / "training_code_sha256.json").read_text())
    for seed in {seed for seed, _, _ in selections}:
        for name in ("train_baseline.py", "train_v2b.py",
                     "train_v2b_fixmatch.py", "train_v2b_sham.py"):
            rel = f"workspaces/seed{seed}/training/{name}"
            if sha(root / rel) != manifest[rel]:
                raise RuntimeError(f"Training code differs from completed 1/10% runs: {rel}")
    if sha(root / "cache/hub/checkpoints/resnet18-f37072fd.pth") != WEIGHT_SHA:
        raise RuntimeError("ResNet-18 ImageNet weight SHA-256 mismatch")


def reference_rows(csv_path: Path, dataset: str) -> dict[str, list[dict[str, str]]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    selected = {split: [r for r in rows if r["split"] == split and r["label"] in ("0", "1")]
                for split in ("val", "test")}
    ids = [f"{dataset}:{r['filename']}" for split in ("val", "test") for r in selected[split]]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate validation/test image ID")
    return selected


def identified_rows(root: Path, seed: int, dataset: str, budget: int, arm: str,
                    refs: dict[str, list[dict[str, str]]], output: Path,
                    checkpoint_hash: str) -> list[dict[str, str]]:
    rows = []
    with np.load(output / "raw_scores_tta.npz", allow_pickle=False) as score:
        for split in ("val", "test"):
            labels = score[f"{split}_labels"]
            probs = score[f"{split}_probs"]
            expected = refs[split]
            if len(labels) != len(expected) or len(probs) != len(expected):
                raise RuntimeError(f"{arm} {split} count differs from frozen split")
            if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
                raise RuntimeError(f"{arm} {split} has invalid probabilities")
            for ref, label, prob in zip(expected, labels, probs):
                if int(label) != int(ref["label"]):
                    raise RuntimeError(f"{arm} {split} label order differs at {ref['filename']}")
                rows.append({
                    "image_id": f"{dataset}:{ref['filename']}",
                    "image_relpath": f"data_images/{dataset}/images/{ref['filename']}",
                    "dataset": dataset, "split": split, "label": str(int(label)),
                    "prob_infected": repr(float(prob)), "seed": str(seed),
                    "budget_pct": str(budget), "regime": arm,
                    "checkpoint_sha256": checkpoint_hash,
                })
    return rows


def write_or_check_predictions(path: Path, rows: list[dict[str, str]]) -> None:
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            actual = list(csv.DictReader(handle))
        if actual != rows:
            raise RuntimeError(f"Existing identified predictions differ: {path}")
        return
    with gzip.open(path, "xt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def verify_pair_full(root: Path, workspace: Path, dataset: str,
                     budget: int, counts: dict) -> None:
    seed = int(workspace.name.removeprefix("seed"))
    split = workspace / "data_processed" / dataset / "annotations.csv"
    refs = reference_rows(split, dataset)
    if (len(refs["val"]), len(refs["test"])) != (counts["val"], counts["test"]):
        raise RuntimeError("Frozen validation/test count differs")
    arms = {}
    expected_ids = {(split_name, f"{dataset}:{r['filename']}")
                    for split_name in ("val", "test") for r in refs[split_name]}
    for arm, dirname in ARMS:
        output = workspace / "training" / dirname / f"{dataset}_{budget}pct"
        summary_path = output / "run_summary.json"
        summary = json.loads(summary_path.read_text())
        if summary.get("dataset") != dataset or int(summary.get("fraction", -1)) != budget:
            raise RuntimeError(f"{arm} summary identity differs")
        if (summary.get("phase1_updates"), summary.get("phase2_updates")) != \
           (counts["phase1_updates"], counts["phase2_updates"]):
            raise RuntimeError(f"{arm} actual Adam steps differ")
        for field in ("final_tta_test_metrics_0.5", "final_tta_test_metrics_f1max"):
            if not all(math.isfinite(float(x)) for x in summary[field].values()
                       if isinstance(x, (int, float))):
                raise RuntimeError(f"{arm} has non-finite metrics")
        checkpoint = output / "best_model.pt"
        checkpoint_hash = sha(checkpoint)
        rows = identified_rows(root, seed, dataset, budget, arm, refs, output, checkpoint_hash)
        if {(r["split"], r["image_id"]) for r in rows} != expected_ids:
            raise RuntimeError(f"{arm} image IDs missing or duplicated")
        named = output / "predictions_identified.csv.gz"
        write_or_check_predictions(named, rows)
        arms[arm] = {
            "checkpoint_sha256": checkpoint_hash,
            "raw_scores_sha256": sha(output / "raw_scores_tta.npz"),
            "predictions_identified_sha256": sha(named),
            "run_summary_sha256": sha(summary_path),
            "phase1_adam_steps": summary["phase1_updates"],
            "phase2_adam_steps": summary["phase2_updates"],
            "prediction_rows": len(rows),
        }
    if (arms["fixmatch"]["phase1_adam_steps"], arms["fixmatch"]["phase2_adam_steps"]) != \
       (arms["sham"]["phase1_adam_steps"], arms["sham"]["phase2_adam_steps"]):
        raise RuntimeError("FixMatch–sham actual Adam step mismatch")
    audit = {
        "status": "PASS", "seed": seed, "dataset": dataset, "budget_pct": budget,
        "protocol_sha256": PROTOCOL_SHA, "release_manifest_sha256": RELEASE_MANIFEST_SHA,
        "split_sha256": sha(split), "arms": arms,
    }
    dest = root / "audits" / f"seed{seed}" / f"{dataset}_{budget}pct.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if json.loads(dest.read_text()) != audit:
            raise RuntimeError(f"Existing pair audit differs: {dest}")
    else:
        with dest.open("x", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(f"Verified IDs, labels, checkpoints and Adam steps: seed{seed} {dataset} {budget}%")
