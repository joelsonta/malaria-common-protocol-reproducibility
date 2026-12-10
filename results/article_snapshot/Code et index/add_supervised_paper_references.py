#!/usr/bin/env python3
"""Attach the verified 100% transfer scores to a new paper input configuration."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from compare_fixmatch_architectures_auc import (
    DATASETS, DIRECTIONS, PRECISION, PROTOCOL_SHA, SEEDS, SELECTION,
    frozen_splits, sha256_file,
)

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "fullbudget_100pct_crossdomain_2026-12-10"
IMPORT = ROOT / "resnet18_second_pc_import_2026-12-08" / "outputs" / "100pct_supervised"
RUNS = {
    "convnext": ROOT / "fullbudget_100pct_preparation_2026-12-03" / "runs" / "convnext",
    "resnet": IMPORT / "resnet18_100pct_supervised_outputs" / "runs" / "resnet",
}
ARCH = {"convnext": "convnext_tiny", "resnet": "resnet18"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def audited_metrics(arch):
    folder = EVAL / arch
    exits = (EVAL / f"{arch}.exit").read_text().strip()
    check(exits == "0", f"{arch}: evaluation did not exit successfully")
    expected = {"metrics.csv"}
    expected.update(f"source_validation/seed{seed}/{source}.npz" for seed in SEEDS for source in DATASETS)
    expected.update(f"scores/seed{seed}/{s}_to_{t}.npz" for seed in SEEDS for s, t in DIRECTIONS)
    manifest = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(name in expected and name not in manifest, f"{arch}: invalid manifest entry {name}")
        check(sha256_file(folder / name) == digest, f"{arch}: hash mismatch for {name}")
        manifest[name] = digest
    check(manifest.keys() == expected, f"{arch}: incomplete evaluation manifest")
    return folder / "metrics.csv", manifest


def assemble(arch, splits):
    metrics, manifest = audited_metrics(arch)
    expected = {(seed, src, tgt) for seed in SEEDS for src, tgt in DIRECTIONS}
    metadata, training, seen = [], {}, set()
    for row in rows(metrics):
        seed, source, target = int(row["seed"]), row["source"], row["target"]
        key = seed, source, target
        check(key in expected and key not in seen and row["architecture"] == arch
              and int(row["budget_pct"]) == 100, f"{arch}: invalid metric row {key}")
        seen.add(key)
        for metric in ("auc", "ap", "f1_zeroshot", "source_threshold"):
            check(0 <= float(row[metric]) <= 1, f"{arch}: invalid {metric} at {key}")
        folder = RUNS[arch] / f"seed{seed}" / source
        if (seed, source) not in training:
            summary = json.loads((folder / "run_summary.json").read_text())
            history = rows(folder / "history.csv")
            check(summary["architecture"] == arch and summary["seed"] == seed
                  and summary["dataset"] == source and summary["budget_pct"] == 100
                  and summary["regime"] == "supervised" and summary["n_unlabeled"] == 0
                  and summary["precision"] == PRECISION
                  and summary["split_sha256"] == splits[seed, source][0]
                  and summary["checkpoint_sha256"] == sha256_file(folder / "best_model.pt"),
                  f"{arch}: inconsistent supervised training summary at {key}")
            check([int(r["phase"]) for r in history] == [1]*5 + [2]*20
                  and [int(r["epoch"]) for r in history] == list(range(1, 26))
                  and all(math.isfinite(float(r["loss"])) for r in history),
                  f"{arch}: invalid supervised history at {key}")
            check(int(history[4]["adam_steps"]) == summary["phase1_actual_adam_steps"]
                  and int(history[-1]["adam_steps"]) == summary["phase2_actual_adam_steps"],
                  f"{arch}: Adam step mismatch at {key}")
            training[seed, source] = summary
        summary = training[seed, source]
        checkpoint = summary["checkpoint_sha256"]
        check(row["checkpoint_sha256"] == checkpoint, f"{arch}: checkpoint mismatch at {key}")
        metadata.append(dict(
            architecture=ARCH[arch], context="transfer", budget=100, seed=seed,
            source=source, target=target, arm="supervised", protocol_sha256=PROTOCOL_SHA,
            results_sha256=manifest["metrics.csv"], precision=PRECISION,
            phase1_epochs=5, phase2_epochs=20,
            phase1_adam_steps=summary["phase1_actual_adam_steps"],
            phase2_adam_steps=summary["phase2_actual_adam_steps"],
            source_split_sha256=splits[seed, source][0], target_split_sha256=splits[seed, target][0],
            target_test_ids_sha256=splits[seed, target][1], checkpoint_sha256=checkpoint,
            score_checkpoint_sha256=row["checkpoint_sha256"], sampler="weighted",
            checkpoint_selection=SELECTION, status="complete",
            raw_score_sha256=manifest[f"scores/seed{seed}/{source}_to_{target}.npz"],
            source_validation_sha256=manifest[f"source_validation/seed{seed}/{source}.npz"],
        ))
    check(seen == expected, f"{arch}: missing transfer directions")
    return metrics, metadata


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    base = args.config.resolve().parent
    out = args.output.resolve()
    check(not out.exists() and not out.is_relative_to(base) and not out.is_relative_to(EVAL),
          "Choose a new output directory outside the existing inputs and evaluation")
    config = json.loads(args.config.read_text())
    for key in ("release", "protocol"):
        config[key] = str((base / config[key]).resolve())
    for spec in config["inputs"]:
        for key in ("results", "metadata"):
            spec[key] = str((base / spec[key]).resolve())
    splits = frozen_splits(Path(config["release"]))
    reference = {arch: assemble(arch, splits) for arch in ARCH}
    config.setdefault("notes", []).extend([
        "Some historical ResNet scores were checked by label order. Image IDs are unavailable in those archives.",
        "Corrected NIH ResNet transfer used cuDNN benchmark=True. ConvNeXt 1% and 10% transfer used False.",
        "Verified 100% references are available for transfer. No compatible source-test scores at 100% were supplied.",
        "Secondary Holm family B contains AUC and AP at both budgets. The AUC-only Holm correction is exploratory.",
    ])
    out.mkdir(parents=True, exist_ok=False)
    for arch, (metrics, metadata) in reference.items():
        meta = out / f"{ARCH[arch]}_100pct_transfer_metadata.csv"
        with meta.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metadata[0]))
            writer.writeheader()
            writer.writerows(metadata)
        config["inputs"].append(dict(
            architecture=ARCH[arch], context="transfer", format="supervised",
            results=str(metrics), metadata=meta.name,
            metrics={"auc": "auc", "ap": "ap", "f1_zeroshot": "f1_zeroshot"},
        ))
    (out / "inputs.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
