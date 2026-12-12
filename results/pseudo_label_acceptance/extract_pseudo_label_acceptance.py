#!/usr/bin/env python3
"""Extract phase-2 mask rates from retained common-protocol runs only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SEEDS = (7, 42, 123, 314, 2024)
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
BUDGETS = (1, 3, 5, 7, 10)
ARMS = ("fixmatch", "sham")
ARCHITECTURES = ("ResNet-18", "ConvNeXt-Tiny")
OUT_FIELDS = ["architecture", "dataset", "budget_pct", "seed", "phase2_epoch",
              "mask_rate", "lambda_u", "checkpoint_sha256", "source_history_sha256"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def convnext_sha(run_dir: Path) -> str:
    summary = run_dir / "run_summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    value = data.get("checkpoint_sha256")
    if not value:
        raise ValueError(f"missing checkpoint_sha256 in {summary}")
    return value


def add_history(rows: list[dict], architecture: str, dataset: str, budget: int,
                seed: int, arm: str, history: Path, checkpoint: str,
                checkpoint_path: Path) -> None:
    if not history.is_file():
        raise FileNotFoundError(history)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if len(checkpoint) != 64:
        raise ValueError(f"invalid checkpoint SHA for {checkpoint_path}: {checkpoint!r}")
    actual_checkpoint_sha = sha256(checkpoint_path)
    if actual_checkpoint_sha != checkpoint:
        raise ValueError(f"checkpoint SHA mismatch for {checkpoint_path}: "
                         f"manifest={checkpoint}, actual={actual_checkpoint_sha}")
    history_rows = read_csv(history)
    phase2 = [r for r in history_rows if r.get("phase") == "phase2"]
    if len(phase2) != 20:
        raise ValueError(f"expected 20 phase2 rows in {history}, got {len(phase2)}")
    epochs = []
    history_sha = sha256(history)
    for row in phase2:
        raw_epoch = int(row["epoch"])
        epoch = raw_epoch - 5 if raw_epoch >= 6 else raw_epoch
        if epoch not in range(1, 21):
            raise ValueError(f"unexpected phase2 epoch {raw_epoch} in {history}")
        mask = float(row["mask_rate"])
        lam = float(row["lambda_u"])
        if not (math.isfinite(mask) and 0.0 <= mask <= 1.0):
            raise ValueError(f"invalid mask_rate {row.get('mask_rate')} in {history}")
        if not math.isfinite(lam):
            raise ValueError(f"invalid lambda_u in {history}")
        epochs.append(epoch)
        rows.append({"architecture": architecture, "dataset": dataset,
                     "budget_pct": budget, "seed": seed, "phase2_epoch": epoch,
                     "mask_rate": format(mask, ".17g"), "lambda_u": format(lam, ".17g"),
                     "checkpoint_sha256": checkpoint, "source_history_sha256": history_sha,
                     "_history": str(history), "_checkpoint": str(checkpoint_path),
                     "_arm": arm})
    if sorted(epochs) != list(range(1, 21)):
        raise ValueError(f"phase2 epochs are not exactly 1..20 in {history}: {epochs}")


def load_convnext(root: Path, rows: list[dict]) -> None:
    campaign = root / "convnext_resnet_matched_campaign_2026-11-28" / "pairs"
    pilot = root / "convnext_resnet_matched_pilot_2026-11-28" / "runs"
    mid = root / "convnext_common_midbudgets_2026-12-02" / "pairs"
    for budget in (1, 10):
        for seed in SEEDS:
            for dataset in DATASETS:
                for arm in ("fixmatch",):
                    run = (pilot / arm if (seed, dataset, budget) == (42, "iml", 1)
                           else campaign / f"seed{seed}" / f"{dataset}_{budget}pct" / "runs" / arm)
                    add_history(rows, "ConvNeXt-Tiny", dataset, budget, seed, arm,
                                run / "history.csv", convnext_sha(run), run / "best_model.pt")
    for budget in (3, 5, 7):
        for seed in SEEDS:
            for dataset in DATASETS:
                for arm in ("fixmatch",):
                    run = mid / f"seed{seed}" / f"{dataset}_{budget}pct" / "runs" / arm
                    add_history(rows, "ConvNeXt-Tiny", dataset, budget, seed, arm,
                                run / "history.csv", convnext_sha(run), run / "best_model.pt")


def load_resnet_manifest(root: Path, manifest: Path, checkpoint_base: Path,
                         allowed_budgets: set[int], rows: list[dict]) -> None:
    seen = set()
    for item in read_csv(manifest):
        seed, dataset = int(item["seed"]), item["source"]
        budget, arm = int(item["budget_pct"]), item["arm"]
        key = (seed, dataset, budget, arm)
        if key in seen:
            raise ValueError(f"duplicate checkpoint manifest key {key} in {manifest}")
        seen.add(key)
        if budget not in allowed_budgets or arm != "fixmatch":
            continue
        if checkpoint_base == root and item["path"].startswith("../"):
            # The 1/10 manifest stores paths relative to the repository root
            # while the literal ../ prefix denotes the raw_predictions parent.
            checkpoint_path = (root / item["path"][3:]).resolve()
        else:
            checkpoint_path = (manifest.parent / item["path"]).resolve()
        if not checkpoint_path.exists() and checkpoint_base != root:
            checkpoint_path = (checkpoint_base / item["path"]).resolve()
        add_history(rows, "ResNet-18", dataset, budget, seed, arm,
                    checkpoint_path.parent / "history.csv", item["sha256"], checkpoint_path)
    expected_manifest = {(s, d, b, a) for s in SEEDS for d in DATASETS
                         for b in allowed_budgets for a in ARMS}
    if seen & expected_manifest != expected_manifest:
        raise ValueError(f"manifest {manifest} does not cover all expected keys")


def validate(rows: list[dict], expected_runs: set[tuple]) -> list[str]:
    errors = []
    run_keys = {(r["architecture"], r["dataset"], int(r["budget_pct"]),
                 int(r["seed"]), r["_arm"]) for r in rows}
    obs_keys = [(r["architecture"], r["dataset"], r["budget_pct"], r["seed"],
                r["_arm"], r["phase2_epoch"]) for r in rows]
    if run_keys != expected_runs:
        errors.append(f"run key set mismatch: {len(run_keys)} vs {len(expected_runs)}")
    if len(run_keys) != 200:
        errors.append(f"expected 200 unique runs, got {len(run_keys)}")
    if len(rows) != 4000:
        errors.append(f"expected 4000 observations, got {len(rows)}")
    counts = Counter((r["architecture"], r["dataset"], int(r["budget_pct"]),
                     int(r["seed"]), r["_arm"]) for r in rows)
    if any(v != 20 for v in counts.values()) or len(counts) != 200:
        errors.append(f"not exactly 20 observations per run: {dict(Counter(counts.values()))}")
    if len(set(obs_keys)) != len(obs_keys):
        errors.append("duplicate observation keys")
    for r in rows:
        if any(r.get(k, "") == "" for k in OUT_FIELDS):
            errors.append("missing output value")
        mask = float(r["mask_rate"])
        if not math.isfinite(mask) or not 0 <= mask <= 1:
            errors.append(f"mask_rate outside [0,1]: {mask}")
    sha_keys = {(r["architecture"], r["dataset"], int(r["budget_pct"]),
                int(r["seed"]), r["_arm"], r["checkpoint_sha256"],
                r["source_history_sha256"]) for r in rows}
    if len(sha_keys) != 200:
        errors.append("checkpoint or history SHA is not constant within every run")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiences-root", type=Path,
                    default=Path(__file__).resolve().parents[3])
    ap.add_argument("--output-dir", type=Path,
                    default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    root = args.experiences_root.resolve()
    repo = root / "malaria_common_protocol_reproducibility"
    rows: list[dict] = []
    load_convnext(root, rows)
    load_resnet_manifest(root, repo / "raw_predictions/resnet18_1_10_false/checkpoint_manifest.csv",
                         root, {1, 10}, rows)
    imported = root / "resnet18_second_pc_import_2026-12-08"
    load_resnet_manifest(repo, repo / "raw_predictions/resnet18_3_5_7_false/checkpoint_manifest.csv",
                         imported, {3, 5, 7}, rows)
    expected = {(a, d, b, s, "fixmatch") for a in ARCHITECTURES for d in DATASETS
                for b in BUDGETS for s in SEEDS}
    errors = validate(rows, expected)
    if errors:
        raise SystemExit("VALIDATION FAILED\n" + "\n".join(errors))
    rows.sort(key=lambda r: (ARCHITECTURES.index(r["architecture"]), DATASETS.index(r["dataset"]),
                             int(r["budget_pct"]), int(r["seed"]), r["_arm"], int(r["phase2_epoch"])))
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pseudo_label_acceptance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r[k] for k in OUT_FIELDS} for r in rows)
    coverage = ["| architecture | budget_pct | runs | observations |",
                "|---|---:|---:|---:|"]
    for architecture in ARCHITECTURES:
        for budget in BUDGETS:
            subset = [r for r in rows if r["architecture"] == architecture
                      and int(r["budget_pct"]) == budget]
            coverage.append(f"| {architecture} | {budget} | "
                            f"{len({(r['dataset'], int(r['seed'])) for r in subset})} | "
                            f"{len(subset)} |")
    report_text = """# Pseudo-label acceptance export validation

Generated from retained common-protocol histories only. No model, image, NPZ
prediction, training, or GPU inference was used.

- Unique FixMatch training runs: **200** (2 architectures × 5 budgets × 4 datasets × 5 seeds).
- Phase-2 observations: **4,000** (20 per run).
- Missing values: **0**.
- Duplicate run/epoch keys: **0**.
- `mask_rate` values outside [0, 1]: **0**.
- Authorized checkpoint/history correspondence: **200/200**.
- Only the 200 retained FixMatch runs are represented in this CSV.

## Definition and comparability

ResNet-18 computes `mask = (conf >= 0.95)`, accumulates `mask.mean()` for
each unlabeled minibatch, and writes `mask_rate = mask_sum / mask_cnt`.
ConvNeXt-Tiny uses the same 0.95 cutoff, accumulates the minibatch
`mask.mean()`, and writes `mask_rate = mask_sum / steps_unlabeled`.
Sham histories were not exported because they have no pseudo-label acceptance and
the requested CSV has no arm column; their retained checkpoints were still
required by the manifests, but do not contribute observations here.

Thus FixMatch values are comparable summaries of the same quantity: an
arithmetic mean of minibatch acceptance fractions. They are not exact
image-weighted pool rates, do not provide class-specific acceptance, and do
not measure pseudo-label correctness. The CSV normalizes source-history
global epochs 6--25 to `phase2_epoch` 1--20.
"""
    report_text += "\n## Coverage by architecture and budget\n\n" + "\n".join(coverage) + "\n"
    report_text += """

## Input provenance

ResNet-18 1/10% histories were resolved through the authorized
`raw_predictions/resnet18_1_10_false/checkpoint_manifest.csv`; ResNet-18
3/5/7% histories through
`raw_predictions/resnet18_3_5_7_false/checkpoint_manifest.csv`. ConvNeXt
histories came from the retained 1/10% campaign plus its retained IML pilot,
and the retained 3/5/7% campaign. For every exported run the checkpoint file
was present and its SHA-256 matched the authorized manifest or run summary;
the source history SHA-256 was computed from the exact CSV read.
"""
    (out / "validation_report.md").write_text(report_text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
