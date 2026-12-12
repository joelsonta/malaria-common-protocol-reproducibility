#!/usr/bin/env python3
"""Assemble paper inputs from saved predictions. No training or model inference.

Usage:
  malaria-v1-training-py312/bin/python prepare_fixmatch_paper_inputs.py --output paper_inputs

By default, outputs lacking per-image IDs or a checkpoint link are omitted.
--allow-legacy-order explicitly accepts order-based ResNet evidence. The
evidence grade remains visible in the metadata and the generated audit report.
"""
from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from compare_fixmatch_architectures_auc import (
    ARMS, BUDGETS, DATASETS, PRECISION, PROTOCOL_SHA, SEEDS, SELECTION,
    frozen_splits, sha256_file,
)

RELEASE = "malaria_ssl_budget_matched_reproducibility-v1.0.0"
PROTOCOL = "convnext_resnet_matched_pilot_2026-11-28/PROTOCOL_2026-11-28.md"
CONV = "convnext_resnet_matched_campaign_2026-11-28"
RES = "resnet18_fixmatch_sham_v1.0.0"
IMPORT = "resnet18_second_pc_import_2026-12-08"
NIH = "resnet18_nih_weighted_crossdomain_2026-12-09"
MID = f"{IMPORT}/outputs/midbudget_training_3_5_7"
CORRECTED = f"{IMPORT}/outputs/nih_weighted/resnet18_nih_weighted_rerun_outputs"
RUNS = dict(fixmatch="runs_v2b_fixmatch", sham="runs_sham_fixmatch")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, strict=True))


def write_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def threshold(labels, probs):
    precision, recall, values = precision_recall_curve(labels, probs)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    return float(values[np.argmax(f1)])


def checked_prob(values, expected):
    values = np.asarray(values, dtype=float)
    require(values.shape == (len(expected),) and np.isfinite(values).all()
            and np.all((values >= 0) & (values <= 1)), "Invalid probabilities")
    return values


def score_metrics(test, val, source_threshold, transfer):
    labels, probs = test
    result = dict(auc=roc_auc_score(labels, probs), ap=average_precision_score(labels, probs),
                  f1_zeroshot=f1_score(labels, probs >= source_threshold, zero_division=0))
    if transfer:
        result["f1_recal"] = f1_score(labels, probs >= threshold(*val), zero_division=0)
    return result


def sampler(code, dataset):
    tree = ast.parse(code.read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                t.id == "WEIGHTED_SAMPLER_DATASETS" for t in node.targets):
            require(dataset in ast.literal_eval(node.value), f"Non-weighted sampler: {code}/{dataset}")
            return
    raise ValueError(f"Sampler declaration unavailable: {code}")


class Inputs:
    def __init__(self, root, legacy):
        self.root = root
        self.legacy = legacy
        self.release = root / RELEASE
        self.splits = frozen_splits(self.release)
        require(sha256_file(root / PROTOCOL) == PROTOCOL_SHA, "Unexpected protocol SHA-256")
        self.np_sources = {"nih": root / NIH / "results",
                           "old": root / RES / "crossdomain_results"}

    @lru_cache(maxsize=None)
    def split(self, seed, dataset):
        split_sha, _, _ = self.splits[seed, dataset]
        path = self.release / f"data/splits/seed{seed}/{dataset}/annotations.csv.gz"
        raw = gzip.decompress(path.read_bytes())
        require(hashlib.sha256(raw).hexdigest() == split_sha, f"Changed split: {path}")
        data = defaultdict(dict)
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
            if row["label"] not in ("0", "1") or row["split"] not in ("test", "val"):
                continue
            image_id = f"{dataset}:{row['filename']}"
            require(image_id not in data[row["split"]], f"Duplicate frozen ID: {image_id}")
            data[row["split"]][image_id] = int(row["label"])
        return data

    @lru_cache(maxsize=None)
    def manifest(self, directory):
        result = {}
        for row in csv_rows(directory / "checkpoint_manifest.csv"):
            key = (int(row["seed"]), row["source"], int(row["budget_pct"]), row["arm"])
            require(key not in result, f"Duplicate manifest key: {key}")
            result[key] = row["sha256"]
        return result

    @lru_cache(maxsize=None)
    def training(self, arch, seed, source, budget, arm):
        root = self.root
        label_steps = self.splits[seed, source][2][budget] if budget in BUDGETS else None
        if label_steps is None:
            rel = f"data/splits/seed{seed}/{source}/annotations.csv.gz"
            tiers = [int(r["label_tier"]) for r in csv_rows(self.release / rel)
                     if r["split"] == "train" and r["label"] in ("0", "1")]
            labeled = sum(tier <= budget for tier in tiers)
            label_steps = (5 * math.ceil(labeled / 16), 20 * math.ceil((len(tiers) - labeled) / 32))
        if arch == "convnext_tiny":
            folder = root / CONV / f"pairs/seed{seed}/{source}_{budget}pct/runs/{arm}"
        else:
            campaign = CORRECTED if source == "nih" else MID if budget not in BUDGETS else RES
            workspace = root / campaign / f"workspaces/seed{seed}"
            folder = workspace / "training" / RUNS[arm] / f"{source}_{budget}pct"
            code = workspace / "training/train_baseline.py"
            if source == "nih":
                code = root / IMPORT / f"codes/ResNet_NIH_weighted/workspaces/seed{seed}/training/train_baseline.py"
            if not code.is_file() and campaign == MID:
                code = root / "resnet18_common_midbudgets_2026-11-29" / f"workspaces/seed{seed}/training/train_baseline.py"
            sampler(code, source)
            staged = (root / RES / f"workspaces/seed{seed}" if source == "nih" else workspace)
            require(sha256_file(staged / f"data_processed/{source}/annotations.csv")
                    == self.splits[seed, source][0], f"Staged source split mismatch: {folder}")
        summary = json_file(folder / "run_summary.json")
        require(summary["precision"] == PRECISION and summary["dataset"] == source
                and int(summary.get("budget_pct", summary.get("fraction"))) == budget,
                f"Wrong training summary: {folder}")
        ckpt = sha256_file(folder / "best_model.pt")
        if arch == "convnext_tiny":
            require(summary["seed"] == seed and summary["regime"] == arm
                    and summary["protocol_sha256"] == PROTOCOL_SHA
                    and summary["checkpoint_sha256"] == ckpt
                    and summary["checkpoint_selection"] == SELECTION
                    and summary["split_sha256"] == self.splits[seed, source][0]
                    and json_file(folder.parents[1] / "verification.json")["status"] == "PASS",
                    f"ConvNeXt run provenance mismatch: {folder}")
            steps = (summary["phase1_actual_adam_steps"], summary["phase2_actual_adam_steps"])
        else:
            steps = (summary["phase1_updates"], summary["phase2_updates"])
        history = csv_rows(folder / "history.csv")
        require([r["phase"] for r in history] == ["phase1"] * 5 + ["phase2"] * 20
                and [int(r["epoch"]) for r in history] == list(range(1, 26))
                and all(math.isfinite(float(r["train_loss"])) for r in history)
                and steps == label_steps, f"Training history or Adam-step mismatch: {folder}")
        return folder, summary, ckpt, steps

    def named_csv(self, path, seed, source, target, budget, arm, ckpt, transfer,
                  audited_training_export=False):
        expected = self.split(seed, target)
        split_col = "target_split" if transfer else "split"
        threshold_col = "source_threshold" if transfer else "source_validation_threshold"
        groups, thresholds = defaultdict(dict), set()
        for row in csv_rows(path):
            part, image_id = row[split_col], row["image_id"]
            identity = ((row["source_dataset"], row["target_dataset"], row["target"])
                        == (source, target, target) if transfer else row["dataset"] == source)
            protocol = audited_training_export or row["protocol_sha256"] == PROTOCOL_SHA
            require(part in ("val", "test") and image_id not in groups[part]
                    and expected[part].get(image_id) == int(row["label"])
                    and row["checkpoint_sha256"] == ckpt and protocol
                    and int(row["seed"]) == seed and int(row["budget_pct"]) == budget
                    and row["regime"] == arm and identity,
                    f"Unexpected row in {path}: {image_id}")
            groups[part][image_id] = float(row["prob_infected"])
            if not audited_training_export:
                thresholds.add(float(row[threshold_col]))
        require(audited_training_export or len(thresholds) == 1, f"Missing or conflicting thresholds: {path}")
        data = {}
        for part in ("val", "test"):
            labels = expected[part]
            require(set(groups[part]) == set(labels), f"Incomplete image IDs: {path}/{part}")
            data[part] = (list(labels.values()),
                          checked_prob([groups[part][name] for name in labels], labels))
        return data, thresholds.pop() if thresholds else None

    def npz(self, path, seed, target, ckpt=None, code_sha=None):
        expected = self.split(seed, target)
        data = {}
        with np.load(path, allow_pickle=False) as z:
            for part in ("val", "test"):
                labels = expected[part]
                if ckpt is None:
                    require(self.legacy, f"No image IDs in legacy NPZ: {path}")
                    require(np.array_equal(z[f"{part}_labels"], list(labels.values())),
                            f"Frozen label order mismatch: {path}/{part}")
                    probs = checked_prob(z[f"{part}_probs"], labels)
                else:
                    ids = z[f"{part}_ids"].tolist()
                    actual = dict(zip(ids, z[f"{part}_labels"].tolist(), strict=True))
                    require(len(ids) == len(actual) and actual == labels, f"ID/label mismatch: {path}/{part}")
                    ordered = dict(zip(ids, z[f"{part}_probs"].tolist(), strict=True))
                    probs = checked_prob([ordered[name] for name in labels], labels)
                data[part] = (list(labels.values()), probs)
            if ckpt is not None:
                require(str(z["checkpoint_sha256"]) == ckpt and str(z["protocol_sha256"]) == PROTOCOL_SHA
                        and str(z["code_sha256"]) == code_sha and int(z["tta_views"]) == 11,
                        f"Checkpoint, protocol, evaluator or TTA mismatch: {path}")
            cutoff = float(z["source_threshold"]) if "source_threshold" in z else None
        return data, cutoff

    def arm(self, arch, seed, source, target, budget, arm):
        cross = source != target
        folder, summary, ckpt, steps = self.training(arch, seed, source, budget, arm)
        evidence, benchmark = "image_ids_and_checkpoint", "Not recorded"
        if arch == "convnext_tiny":
            src_path = folder / "predictions.csv.gz"
            data, cutoff = self.named_csv(src_path, seed, source, source, budget, arm, ckpt, False)
            require(math.isclose(threshold(*data["val"]), cutoff, abs_tol=1e-7, rel_tol=0)
                    and cutoff == summary["source_validation_f1max_threshold"], f"Source threshold mismatch: {folder}")
            score_path = src_path
            if cross:
                score_path = self.root / CONV / f"crossdomain/scores/seed{seed}/{arm}/{source}_to_{target}_{budget}pct.csv.gz"
                side = json_file(score_path.with_suffix(".json"))
                require(side["source_validation_prediction_sha256"] == sha256_file(src_path)
                        and side["source_validation_split_sha256"] == self.splits[seed, source][0]
                        and side["target_split_sha256"] == self.splits[seed, target][0]
                        and side["checkpoint_sha256"] == ckpt and side["tta_views"] == 11,
                        f"Transfer metadata mismatch: {score_path}")
                benchmark = side["cudnn_benchmark"]
                data, recorded = self.named_csv(score_path, seed, source, target, budget, arm, ckpt, True)
                require(recorded == cutoff == side["source_threshold"], f"Transfer threshold mismatch: {score_path}")
        else:
            cutoff = float(summary["f1max_threshold"])
            require(math.isfinite(cutoff) and 0 <= cutoff <= 1, f"Invalid source threshold: {folder}")
            if not cross:
                named = folder / "predictions_identified.csv.gz"
                if budget not in BUDGETS and source != "nih" and named.is_file():
                    audit = json_file(self.root / MID / f"audits/seed{seed}/{source}_{budget}pct.json")
                    arm_audit = audit["arms"][arm]
                    require(audit["status"] == "PASS" and audit["seed"] == seed
                            and audit["dataset"] == source and audit["budget_pct"] == budget
                            and audit["protocol_sha256"] == PROTOCOL_SHA
                            and audit["split_sha256"] == self.splits[seed, source][0]
                            and arm_audit["checkpoint_sha256"] == ckpt
                            and arm_audit["predictions_identified_sha256"] == sha256_file(named),
                            f"Training export audit mismatch: {named}")
                    score_path = named
                    data, _ = self.named_csv(named, seed, source, source, budget, arm,
                                             ckpt, False, audited_training_export=True)
                else:
                    score_path = folder / "raw_scores_tta.npz"
                    data, _ = self.npz(score_path, seed, source)
                    evidence = "legacy_label_order_training_directory"
                require(math.isclose(threshold(*data["val"]), cutoff, abs_tol=1e-7, rel_tol=0),
                        f"Source validation threshold mismatch: {folder}")
            else:
                corrected = source == "nih"
                directory = self.np_sources["nih" if corrected else "old"]
                require(self.manifest(directory)[seed, source, budget, arm] == ckpt,
                        f"Checkpoint differs from evaluation manifest: {folder}")
                score_path = directory / f"scores/seed{seed}/{arm}/{source}_to_{target}_{budget}pct.npz"
                if corrected:
                    code = self.root / NIH / "crossdomain_nih.py"
                    require((self.root / NIH / "FROZEN_SHA256.txt").read_text().split()[0] == sha256_file(code),
                            "Corrected NIH evaluator fingerprint mismatch")
                    data, recorded = self.npz(score_path, seed, target, ckpt, sha256_file(code))
                    with np.load(score_path, allow_pickle=False) as z:
                        require(str(z["source_validation_id"]) == f"seed{seed}/{source}/val",
                                f"Source validation identifier mismatch: {score_path}")
                    source_val = self.split(seed, source)["val"]
                    with np.load(folder / "raw_scores_tta.npz", allow_pickle=False) as z:
                        require(np.array_equal(z["val_labels"], list(source_val.values())),
                                f"Source validation label order mismatch: {folder}")
                        val_probs = checked_prob(z["val_probs"], source_val)
                    require(math.isclose(threshold(list(source_val.values()), val_probs),
                                         cutoff, abs_tol=1e-7, rel_tol=0),
                            f"Source validation threshold mismatch: {folder}")
                    benchmark = True
                else:
                    require((directory / "evaluation.exit").read_text().strip() == "0",
                            "Legacy evaluation has no successful exit")
                    data, recorded = self.npz(score_path, seed, target)
                    evidence = "legacy_label_order_checkpoint_manifest"
                    benchmark = False
                require(math.isclose(recorded, cutoff, abs_tol=1e-7, rel_tol=0),
                        f"Transfer threshold mismatch: {score_path}")
        metrics = score_metrics(data["test"], data["val"], cutoff, cross)
        meta = dict(architecture=arch, context="transfer" if cross else "in_domain", budget=budget,
                    seed=seed, source=source, target=target, arm=arm, protocol_sha256=PROTOCOL_SHA,
                    precision=PRECISION, phase1_epochs=5, phase2_epochs=20,
                    phase1_adam_steps=steps[0], phase2_adam_steps=steps[1],
                    source_split_sha256=self.splits[seed, source][0],
                    target_split_sha256=self.splits[seed, target][0],
                    target_test_ids_sha256=self.splits[seed, target][1],
                    checkpoint_sha256=ckpt, score_checkpoint_sha256=ckpt, sampler="weighted",
                    checkpoint_selection=SELECTION, status="complete", score_evidence=evidence,
                    cudnn_benchmark=benchmark, raw_score_path=str(score_path.relative_to(self.root)),
                    raw_score_sha256=sha256_file(score_path))
        return metrics, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-legacy-order", action="store_true")
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    protected = [root / name for name in (RELEASE, CONV, RES, IMPORT, NIH, "fullbudget_100pct_crossdomain_2026-12-10")]
    require(not out.exists() and not any(out.is_relative_to(p) for p in protected),
            "Choose a new directory outside the input trees")
    reader = Inputs(root, args.allow_legacy_order)
    groups = defaultdict(lambda: ([], []))
    issues = []
    for arch in ("resnet18", "convnext_tiny"):
        for context in ("in_domain", "transfer"):
            budgets = (1, 3, 5, 7, 10) if context == "in_domain" and arch == "resnet18" else BUDGETS
            for budget in budgets:
                for seed in SEEDS:
                    for source in DATASETS:
                        targets = [t for t in DATASETS if t != source] if context == "transfer" else [source]
                        for target in targets:
                            try:
                                left, right = [reader.arm(arch, seed, source, target, budget, arm) for arm in ARMS]
                                require(set(left[0]) == set(right[0]), "Arm metric mismatch")
                            except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
                                issues.append(dict(architecture=arch, context=context, budget=budget,
                                                   seed=seed, source=source, target=target, issue=str(error)))
                                continue
                            scores, metadata = groups[arch, context]
                            metadata.extend([left[1], right[1]])
                            identity = (dict(dataset=source) if context == "in_domain" else
                                        dict(source=source, target=target))
                            for metric in left[0]:
                                scores.append(dict(seed=seed, **identity, budget_pct=budget, metric=metric,
                                                   fixmatch=left[0][metric], sham=right[0][metric]))
    out.mkdir(parents=True, exist_ok=False)
    config = dict(release=str(root / RELEASE), protocol=str(root / PROTOCOL), inputs=[])
    for (arch, context), (scores, metadata) in sorted(groups.items()):
        prefix = f"{arch}_{context}"
        results, meta_path = out / f"{prefix}.csv", out / f"{prefix}_metadata.csv"
        write_csv(results, scores)
        sha = sha256_file(results)
        write_csv(meta_path, [dict(m, results_sha256=sha) for m in metadata])
        config["inputs"].append(dict(architecture=arch, context=context, results=results.name,
                                     metadata=meta_path.name))
    (out / "inputs.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    audit = {"legacy_order_allowed": args.allow_legacy_order, "omitted_pairs": issues,
             "notes": ["Corrected NIH transfers use cuDNN benchmark=True; ConvNeXt 1/10% transfers use False.",
                       "Legacy order does not independently establish image identity or checkpoint per prediction.",
                       "Supervised 100% references use separate inputs and are not used in the paired contrasts."]}
    (out / "consolidation_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    for arch in ("resnet18", "convnext_tiny"):
        count = sum(row["metric"] == "auc" for row in groups.get((arch, "transfer"), ([], []))[0])
        print(f"{arch}: {count}/120 paired transfer AUC cells")
    if issues:
        print(f"{len(issues)} omitted pairs; see {out / 'consolidation_audit.json'}")


if __name__ == "__main__":
    main()
