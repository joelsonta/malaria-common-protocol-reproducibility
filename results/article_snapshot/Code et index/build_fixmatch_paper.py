#!/usr/bin/env python3
"""Build paper assets from existing evaluation scores.

Usage:
  malaria-v1-training-py312/bin/python build_fixmatch_paper.py --config inputs.json --output paper_assets

The JSON configuration uses paths relative to itself. Example input entry:
{
  "release": "malaria_ssl_budget_matched_reproducibility-v1.0.0",
  "protocol": "convnext_resnet_matched_pilot_2026-11-28/PROTOCOL_2026-11-28.md",
  "inputs": [{
    "architecture": "convnext_tiny",
    "context": "transfer",
    "results": "convnext_resnet_matched_campaign_2026-11-28/crossdomain/paired_seed_metrics.csv",
    "metadata": "REPLACE_WITH_AUDITED_CONVNEXT_TRANSFER_METADATA.csv"
  }]
}

Add entries for each architecture and context. A paired CSV uses
seed, budget_pct, metric, fixmatch, sham, and either dataset (in_domain)
or source and target (transfer). Set "columns" to map logical names to
different headers (e.g. {"source": "dataset"}). Logical names for these
two keys are source and budget, not dataset and budget_pct.
Use "budgets" and "sources" to select subsets from separate score files.
For ResNet, exclude NIH from the old inputs and supply the corrected
NIH scores in separate entries; never attach corrected metadata to old scores.
Use "metric_aliases" only for documented metric names and threshold modes.
Optional 100% entries use "format": "supervised" and "metrics", e.g.
{"auc": "auc", "f1_zeroshot": "f1_zeroshot"} for a wide metrics CSV.
The in-domain supervised defaults to seed and source (configurable).

Metadata CSV columns are listed in load_input under meta_fields. Optional
"metadata_columns" maps to different headers. Each row is evidence from
audited training/evaluation artifacts for one seed, source, target and arm.
For in-domain rows, set target=source. The metadata budget header defaults
to budget, and results_sha256 binds the metadata to the exact score CSV.
Phase epoch counts must be observed, and Adam steps must be actual counts.
The shared protocol fingerprint identifies the base settings. The supervised
100% exception is checked against its separately specified batch rule.
If provenance was not recorded, leave the corresponding input unavailable.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from compare_fixmatch_architectures_auc import (
    ARMS, DATASETS, DIRECTIONS, PRECISION, PROTOCOL_SHA, SEEDS, SELECTION,
    frozen_splits, sha256_file, t_test,
)

ARCH = {"resnet18": "ResNet-18", "convnext_tiny": "ConvNeXt-Tiny"}
BUDGETS = (1, 10)
METRICS = ("auc", "ap", "f1_zeroshot", "f1_recal")
LABEL = {"auc": "ROC-AUC", "ap": "Average precision", "f1_zeroshot": "Source validation threshold",
         "f1_recal": "Target validation threshold"}
COLORS = {"resnet18": "#0072B2", "convnext_tiny": "#D55E00", "contrast": "#333333",
          "fixmatch": "#0072B2", "sham": "#D55E00", "supervised": "#009E73"}
ISSUES = []


def issue(message):
    if message not in ISSUES:
        ISSUES.append(message)
        print(f"WARNING: {message}", file=sys.stderr)


def read_csv(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or set(columns.values()) - set(names):
            raise ValueError(f"{path}: missing or duplicate columns: {set(columns.values()) - set(names)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed CSV row")
            yield {key: row[name].strip() for key, name in columns.items()}


def split_inputs(release):
    contracts = frozen_splits(release)
    details = []
    counts = {}
    for seed in SEEDS:
        for dataset in DATASETS:
            path = release / f"data/splits/seed{seed}/{dataset}/annotations.csv.gz"
            raw = gzip.decompress(path.read_bytes())
            if hashlib.sha256(raw).hexdigest() != contracts[seed, dataset][0]:
                raise ValueError(f"Split changed during read: {path}")
            frame = pd.read_csv(io.BytesIO(raw))
            frame = frame[frame.label.isin([0, 1])]
            train = frame[frame.split == "train"]
            counts[seed, dataset] = {b: int((train.label_tier <= b).sum())
                                      for b in (1, 3, 5, 7, 10, 100)}
            for part in ("train", "val", "test"):
                for label in (0, 1):
                    block = frame[(frame.split == part) & (frame.label == label)]
                    details.append(dict(seed=seed, dataset=dataset, split=part, label=label,
                                        budget_pct=None, n=len(block)))
                    if part == "train":
                        for budget in counts[seed, dataset]:
                            details.append(dict(seed=seed, dataset=dataset, split="train labeled",
                                                label=label, budget_pct=budget,
                                                n=int((block.label_tier <= budget).sum())))
    return contracts, counts, pd.DataFrame(details)


def digest(value):
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def parse_score(value):
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"Invalid metric value: {value}")
    return result


def load_input(spec, base, contracts, counts):
    arch, context = spec["architecture"], spec["context"]
    kind = spec.get("format", "paired")
    if arch not in ARCH or context not in ("in_domain", "transfer") or kind not in ("paired", "supervised"):
        raise ValueError(f"Invalid source configuration: {spec}")
    allowed = ({100} if kind == "supervised" else
               {1, 3, 5, 7, 10} if arch == "resnet18" and context == "in_domain" else {1, 10})
    selected = set(spec.get("budgets", sorted(allowed)))
    sources = set(spec.get("sources", DATASETS))
    if not selected or not selected <= allowed or not sources or not sources <= set(DATASETS):
        raise ValueError("Invalid budget or source filter")
    path = base / spec["results"]
    meta_path = base / spec["metadata"]
    result_sha = sha256_file(path)
    keys = dict(seed="seed", source="dataset" if context == "in_domain" and kind == "paired" else "source")
    if kind == "paired" or context == "transfer":
        keys["budget"] = "budget_pct"
    if context == "transfer":
        keys["target"] = "target"
    fields = (dict(keys, metric="metric", fixmatch="fixmatch", sham="sham")
              if kind == "paired" else dict(keys, **spec["metrics"]))
    fields.update(spec.get("columns", {}))
    metric_aliases = {"auc": "auc", "ap": "ap",
                      "f1_zeroshot": "f1_zeroshot", "f1_recal": "f1_recal"}
    if context == "in_domain":
        # ResNet paired_seeds.csv reports F1 with its source validation threshold.
        metric_aliases["f1"] = "f1_zeroshot"
    metric_aliases.update(spec.get("metric_aliases", {}))

    def key(row):
        source = row["source"]
        return (int(row.get("budget", "100")), int(row["seed"]), source,
                row["target"] if context == "transfer" else source)

    def valid_key(k):
        budget, seed, source, target = k
        if seed not in SEEDS or source not in DATASETS or target not in DATASETS:
            raise ValueError(f"Unexpected seed or dataset: {k}")
        if context == "transfer" and source == target:
            raise ValueError(f"Within-domain row in transfer input: {k}")
        return budget in selected and source in sources

    scores, seen = {}, set()
    for row in read_csv(path, fields):
        k = key(row)
        if not valid_key(k):
            continue
        if kind == "paired":
            metric = metric_aliases.get(row["metric"].lower())
            if metric is None:
                continue
            entries = [(metric, arm, row[arm]) for arm in ARMS]
        else:
            entries = [(metric, "supervised", row[metric]) for metric in spec["metrics"]]
        for metric, arm, value in entries:
            item = (*k, arm, metric)
            if item in seen or metric not in METRICS:
                raise ValueError(f"{path}: duplicate key or unknown metric {item}")
            seen.add(item)
            if not value:
                issue(f"{path}: blank score {item}")
                continue
            scores[item] = parse_score(value)

    meta_fields = (
        "architecture context budget seed source target arm protocol_sha256 results_sha256 "
        "precision phase1_epochs phase2_epochs phase1_adam_steps phase2_adam_steps "
        "source_split_sha256 target_split_sha256 target_test_ids_sha256 checkpoint_sha256 "
        "score_checkpoint_sha256 sampler checkpoint_selection status"
    ).split()
    meta_columns = {name: name for name in meta_fields}
    meta_columns.update(spec.get("metadata_columns", {}))
    metadata = {}
    expected_arms = ARMS if kind == "paired" else ("supervised",)
    expected = {(b, s, d, t, arm) for b in selected for s in SEEDS
                for d in sources for t in DATASETS if (d != t if context == "transfer" else d == t)
                for arm in expected_arms}
    for row in read_csv(meta_path, meta_columns):
        k = tuple([int(row["budget"]), int(row["seed"]), row["source"], row["target"], row["arm"]])
        if not valid_key(k[:4]):
            continue
        if k not in expected or k in metadata:
            raise ValueError(f"{meta_path}: unexpected or duplicate metadata key {k}")
        budget, seed, source, target, _ = k
        source_sha = contracts[seed, source][0]
        target_sha, test_sha, _ = contracts[seed, target]
        labeled = counts[seed, source][budget]
        total = counts[seed, source][100]
        planned = (5 * math.ceil(labeled / 16),
                   20 * math.ceil(labeled / 16 if budget == 100 else (total - labeled) / 32))
        required = {"architecture": arch, "context": context, "protocol_sha256": PROTOCOL_SHA,
                    "results_sha256": result_sha, "precision": PRECISION,
                    "phase1_epochs": "5", "phase2_epochs": "20", "source_split_sha256": source_sha,
                    "target_split_sha256": target_sha, "target_test_ids_sha256": test_sha,
                    "checkpoint_selection": SELECTION, "sampler": "weighted"}
        for field, value in required.items():
            if row[field] != value:
                raise ValueError(f"{meta_path}: {k}: incompatible {field}")
        if row["status"].lower() not in ("complete", "pass"):
            raise ValueError(f"{meta_path}: {k}: incomplete run")
        if (not digest(row["checkpoint_sha256"])
                or row["score_checkpoint_sha256"] != row["checkpoint_sha256"]):
            raise ValueError(f"{meta_path}: {k}: unverified score checkpoint")
        observed = tuple(int(row[f"phase{p}_adam_steps"]) for p in (1, 2))
        if observed != planned:
            raise ValueError(f"{meta_path}: {k}: Adam steps {observed} differ from {planned}")
        metadata[k] = dict(row, planned1=planned[0], planned2=planned[1])

    if not scores:
        issue(f"{path}: no matching scores")
    if expected - metadata.keys():
        issue(f"{meta_path}: missing metadata for {len(expected - metadata.keys())} arms")
    records = []
    for k, value in scores.items():
        if k[:5] not in metadata:
            issue(f"{path}: omitting unverified score {k}")
            continue
        budget, seed, source, target, arm, metric = k
        records.append(dict(architecture=arch, context=context, budget_pct=budget, seed=seed,
                            source=source, target=target, arm=arm, metric=metric, score=value))
    training = [dict(architecture=arch, budget_pct=k[0], seed=k[1], dataset=k[2], arm=k[4],
                     checkpoint_sha256=m["checkpoint_sha256"], sampler=m["sampler"],
                     adam_phase1_planned=m["planned1"], adam_phase2_planned=m["planned2"],
                     adam_phase1_observed=int(m["phase1_adam_steps"]),
                     adam_phase2_observed=int(m["phase2_adam_steps"]))
                for k, m in metadata.items()]
    return records, training


def estimate(values):
    values = list(values)
    result = t_test(values)
    if result["p_raw"] is None:
        result.update(ci_low=np.nan, ci_high=np.nan, t=np.nan)
    return result


def holm(pvalues):
    if any(p is None or not math.isfinite(p) for p in pvalues.values()):
        return {}
    adjusted, running = {}, 0.0
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda pair: pair[1])):
        running = min(1.0, max(running, (len(pvalues) - i) * p))
        adjusted[key] = running
    return adjusted


def select(scores, arch, context, budget, metric, regime="paired"):
    arms = ARMS if regime == "paired" else ("supervised",)
    dirs = sorted(DIRECTIONS) if context == "transfer" else [(d, d) for d in DATASETS]
    keys = [(arch, context, budget, seed, src, dst, arm, metric)
            for seed in SEEDS for src, dst in dirs for arm in arms]
    missing = sum(k not in scores for k in keys)
    if missing:
        issue(f"Incomplete {arch}/{context}/{budget}%/{metric}/{regime}: {missing}/{len(keys)} scores missing")
        return None
    return pd.DataFrame([(*k, scores[k]) for k in keys], columns=SCORE_COLUMNS)


SCORE_COLUMNS = ("architecture", "context", "budget_pct", "seed", "source", "target", "arm", "metric", "score")


def transfer(scores):
    by_seed, by_direction = {}, []
    for arch in ARCH:
        for budget in BUDGETS:
            for metric in METRICS:
                block = select(scores, arch, "transfer", budget, metric)
                if block is None:
                    continue
                paired = block.pivot(index=["seed", "source", "target"], columns="arm", values="score")
                delta = paired.fixmatch - paired.sham
                by_seed[arch, budget, metric] = delta.groupby("seed").mean().reindex(SEEDS)
                for (source, target), values in delta.groupby(level=["source", "target"]):
                    by_direction.append(dict(architecture=arch, budget_pct=budget, metric=metric,
                                             source=source, target=target, **estimate(values)))
    estimates = {key: estimate(series) for key, series in by_seed.items()}
    corrections = {}
    for arch in ARCH:
        a, b = ((arch, budget, "auc") for budget in BUDGETS)
        family = {(arch, budget, metric) for budget in BUDGETS for metric in ("auc", "ap")}
        if family <= estimates.keys():
            contrast = (arch, "1 minus 10", "auc")
            estimates[contrast] = estimate(by_seed[a] - by_seed[b])
            family.add(contrast)
            corrections.update(holm({key: estimates[key]["p_raw"] for key in family}))
        else:
            issue(f"{arch}: architecture Holm family unavailable (requires AUC and AP at both budgets)")
    for budget in BUDGETS:
        for metric in ("auc", "ap"):
            a, b = ("resnet18", budget, metric), ("convnext_tiny", budget, metric)
            if a in by_seed and b in by_seed:
                key = ("contrast", budget, metric)
                by_seed[key] = by_seed[a] - by_seed[b]
                estimates[key] = estimate(by_seed[key])
            else:
                issue(f"Architecture contrast unavailable at {budget}%/{metric}")
    contrast_keys = [("contrast", b, "auc") for b in BUDGETS]
    if all(key in estimates for key in contrast_keys):
        corrections.update(holm({key: estimates[key]["p_raw"] for key in contrast_keys}))
    family_b = [("contrast", b, metric) for b in BUDGETS for metric in ("auc", "ap")]
    plan_adjusted = {}
    if all(key in estimates for key in family_b):
        plan_adjusted = holm({key: estimates[key]["p_raw"] for key in family_b})
    if len(plan_adjusted) != len(family_b):
        issue("Secondary Holm family B unavailable (requires four valid AUC and AP contrasts)")
    rows = []
    for (arch, budget, metric), result in estimates.items():
        family = (("Exploratory AUC-only Holm (2)" if metric == "auc" else "Secondary family B")
                  if arch == "contrast" else
                  "Per-architecture Holm (5)" if metric in ("auc", "ap") else "Descriptive")
        key = arch, budget, metric
        rows.append(dict(architecture=arch, budget_pct=budget, metric=metric,
                         family=family, p_holm=corrections.get(key),
                         p_holm_secondary_family_b=plan_adjusted.get(key), **result))
    return by_seed, pd.DataFrame(by_direction), pd.DataFrame(rows)


def domain(scores):
    rows = []
    for arch in ARCH:
        budgets = (1, 3, 5, 7, 10, 100) if arch == "resnet18" else (1, 10, 100)
        for budget in budgets:
            for metric in ("auc", "f1_zeroshot"):
                block = select(scores, arch, "in_domain", budget, metric,
                               "supervised" if budget == 100 else "paired")
                if block is None:
                    continue
                for arm, data in block.groupby("arm"):
                    seeds = data.groupby("seed").score.mean().reindex(SEEDS)
                    rows.append(dict(architecture=arch, budget_pct=budget, metric=metric,
                                     arm=arm, **{f"seed_{s}": seeds[s] for s in SEEDS}, **estimate(seeds)))
    return pd.DataFrame(rows)


def export(frame, out, name, latex=False):
    frame.to_csv(out / f"{name}.csv", index=False, na_rep="Not recorded", float_format="%.12g")
    if not latex:
        return
    frame = frame.copy().fillna("Not recorded")
    if not len(frame.columns):
        frame = pd.DataFrame({"Status": ["No compatible data"]})
    escapes = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
               "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
               "^": r"\textasciicircum{}"}
    def escape(value):
        value = f"{value:.6g}" if isinstance(value, float) else str(value)
        return "".join(escapes.get(ch, ch) for ch in value)
    lines = [r"\begin{tabular}{" + "l" * len(frame.columns) + "}", r"\hline"]
    lines.append(" & ".join(map(escape, frame.columns)) + r" \\")
    lines.append(r"\hline")
    lines.extend(" & ".join(map(escape, row)) + r" \\" for row in frame.itertuples(index=False, name=None))
    lines.extend([r"\hline", r"\end{tabular}"])
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figure(fig, out, name, values):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    export(values, out, f"{name}_values")


def protocol_figure(out):
    nodes = [
        ("Frozen splits", "Four datasets • five seeds\nBinary labels • training label budgets"),
        ("Architectures", "ResNet-18: head + layer3 and layer4\nConvNeXt-Tiny: head + features 5, 6 and 7"),
        ("Common training", "BF16 • Adam • 5 head-only + 20 fine-tuning epochs\nSame number of Adam steps within each pair"),
        ("Paired arms", "FixMatch: supervised + pseudo-label loss\nSham: same supervised branch, zero pseudo-label loss"),
        ("Evaluation", "In-domain: held-out source test\nTransfer: three held-out target tests per source"),
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_axis_off()
    for i, (title, detail) in enumerate(nodes):
        y = .92 - .20 * i
        ax.text(.5, y, title + "\n" + detail, ha="center", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.5", fc="#EFF6FA", ec="#0072B2"))
        if i < len(nodes) - 1:
            ax.annotate("", (.5, y - .125), (.5, y - .075), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="#555555"))
    save_figure(fig, out, "figure_1_protocol", pd.DataFrame(nodes, columns=["stage", "description"]))


def draw_error(ax, x, y, low, high, color, horizontal=False):
    if math.isfinite(low) and math.isfinite(high):
        if horizontal:
            ax.hlines(y, low, high, color=color, linewidth=1.4)
        else:
            ax.vlines(x, low, high, color=color, linewidth=1.4)


def domain_figure(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for col, (arch, title) in enumerate(ARCH.items()):
        for row, (metric, ylabel) in enumerate((("auc", "ROC-AUC"), ("f1_zeroshot", "F1"))):
            ax = axes[row, col]
            ax.set(title=title, ylabel=ylabel, xlabel="Labels in training split (%)", xscale="log")
            ticks = [1, 3, 5, 7, 10, 100] if arch == "resnet18" else [1, 10, 100]
            ax.set_xticks(ticks, labels=[str(x) for x in ticks])
            ax.set_xlim(.87, 115)
            ax.grid(axis="y", alpha=.2)
            block = data[(data.architecture == arch) & (data.metric == metric)] if len(data) else data
            if block.empty:
                ax.text(.5, .5, "No compatible data", transform=ax.transAxes, ha="center")
            for arm, factor, marker, label in (("fixmatch", .96, "o", "FixMatch"),
                                                ("sham", 1.04, "s", "Sham"),
                                                ("supervised", 1, "D", "Supervised")):
                points = [r for r in block.itertuples() if r.arm == arm]
                for p in points:
                    draw_error(ax, p.budget_pct * factor, p.mean, p.ci_low, p.ci_high, COLORS[arm])
                if points:
                    ax.scatter([p.budget_pct * factor for p in points], [p.mean for p in points],
                               label=label, color=COLORS[arm], marker=marker)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
    save_figure(fig, out, "figure_2_in_domain", data)


def forest(by_seed, out, modes, name):
    fig, axes = plt.subplots(1, len(modes), figsize=(6 * len(modes) + 1, 4.3),
                             squeeze=False, layout="constrained")
    output = []
    for ax, metric in zip(axes[0], modes):
        groups = (*ARCH, "contrast") if metric == "auc" else tuple(ARCH)
        labels = []
        for y, (budget, arch) in enumerate((b, a) for b in BUDGETS for a in groups):
            labels.append(f"{budget}% · {ARCH.get(arch, 'ResNet − ConvNeXt')}")
            values = by_seed.get((arch, budget, metric))
            if values is None:
                ax.text(.98, y, "Unavailable", transform=ax.get_yaxis_transform(), ha="right",
                        va="center", fontsize=8, color="#666666")
                continue
            result = estimate(values)
            color = COLORS[arch]
            draw_error(ax, result["mean"], y, result["ci_low"], result["ci_high"], color, True)
            ax.scatter(values, y + np.linspace(-.18, .18, len(SEEDS)), s=14, color=color, alpha=.55)
            ax.scatter(result["mean"], y, marker="D", color=color, s=37, zorder=3)
            output.append(dict(architecture=arch, budget_pct=budget, metric=metric,
                               **{f"seed_{s}": values[s] for s in SEEDS}, **result))
        ax.set_yticks(range(len(labels)), labels=labels)
        ax.invert_yaxis()
        ax.axvline(0, color="#555555", linewidth=.8)
        ax.set(title=LABEL[metric], xlabel="ROC-AUC difference" if metric == "auc" else "F1 difference")
    save_figure(fig, out, name, pd.DataFrame(output))


def heatmap(directions, out):
    data = directions[directions.metric == "auc"].copy() if len(directions) else directions
    limit = max((abs(x) for x in data["mean"]), default=0) if "mean" in data else 0
    limit = limit or .01
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E6E6E6")
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    titles = {"iml": "IML", "nih": "NIH", "bbbc041": "BBBC041", "plasmocount": "PlasmoCount"}
    for i, arch in enumerate(ARCH):
        for j, budget in enumerate(BUDGETS):
            ax = axes[i, j]
            matrix = np.full((4, 4), np.nan)
            for r in data.itertuples():
                if r.architecture == arch and r.budget_pct == budget:
                    matrix[DATASETS.index(r.source), DATASETS.index(r.target)] = r.mean
            image = ax.imshow(matrix, cmap=cmap, vmin=-limit, vmax=limit)
            ticks = [titles[d] for d in DATASETS]
            ax.set_xticks(range(4), labels=ticks, rotation=35, ha="right")
            ax.set_yticks(range(4), labels=ticks)
            ax.set(title=f"{ARCH[arch]} · {budget}%", xlabel="Target dataset", ylabel="Source dataset")
    fig.colorbar(image, ax=axes, label="Descriptive mean Δ ROC-AUC")
    save_figure(fig, out, "figure_4_transfer_directions", data.assign(scale_limit=limit))


def training_tables(training, counts):
    settings = [
        ("Precision", "CUDA BF16, no gradient scaler"), ("Schedule", "5 + 20 fixed epochs"),
        ("Adam", "Phase 1: LR 0.001; phase 2: LR 0.0001; weight decay 0.0001"),
        ("Scheduler", "None in phase 1; cosine annealing in phase 2 (20 epochs)"),
        ("Batch sizes", "Labeled: 16; unlabeled: 32 in phase 2"),
        ("Augmentation", "Weak: flips; strong: weak + RandAugment (2, 9)"),
        ("Checkpoint", SELECTION),
        ("ResNet-18", "Head; then head plus layer3 and layer4"),
        ("ConvNeXt-Tiny", "Head; then head plus features 5, 6 and 7"),
        ("FixMatch", "Focal supervised loss and pseudo-label loss (confidence ≥ 0.95)"),
        ("Sham", "Same supervised branch; pseudo-label loss weight 0"),
        ("100% reference", "Supervised; phase 2 uses the labeled loader"),
        ("Adam steps", "Phase 1: 5 × ceil(labeled / 16). Phase 2: 20 × ceil(unlabeled / 32)"),
        ("Adam steps at 100%", "Phase 2: 20 × ceil(labeled / 16)"),
        ("Planned and observed steps", "See supplement_adam_steps for every seed, dataset and arm"),
    ]
    recorded = {(r["architecture"], r["budget_pct"], r["seed"], r["dataset"], r["arm"]): r
                for r in training}
    rows = []
    for arch in ARCH:
        for budget in ((1, 3, 5, 7, 10, 100) if arch == "resnet18" else (1, 10, 100)):
            for seed, dataset in counts:
                labeled, total = counts[seed, dataset][budget], counts[seed, dataset][100]
                for arm in (("supervised",) if budget == 100 else ARMS):
                    key = arch, budget, seed, dataset, arm
                    rows.append(recorded.get(key, dict(
                        architecture=arch, budget_pct=budget, seed=seed, dataset=dataset, arm=arm,
                        adam_phase1_planned=5 * math.ceil(labeled / 16),
                        adam_phase2_planned=20 * math.ceil(labeled / 16 if budget == 100 else
                                                         (total - labeled) / 32),
                        adam_phase1_observed=None, adam_phase2_observed=None)))
    details = pd.DataFrame(rows)
    for (arch, budget), block in details.groupby(["architecture", "budget_pct"]):
        for phase in (1, 2):
            planned = block[f"adam_phase{phase}_planned"]
            observed = block[f"adam_phase{phase}_observed"].dropna()
            recorded_range = (f"{int(observed.min())}–{int(observed.max())}"
                              if len(observed) else "Not recorded")
            settings.append((f"{ARCH[arch]} · {budget}% · phase {phase} Adam steps",
                             f"Planned {planned.min()}–{planned.max()}; observed {recorded_range} "
                             f"({len(observed)}/{len(block)} runs recorded)"))
    return pd.DataFrame(settings, columns=["setting", "value"]), details


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True, help="JSON manifest described in source comments")
    cli.add_argument("--output", type=Path, required=True, help="New directory outside raw results")
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    for note in cfg.get("notes", []):
        issue(note)
    base = args.config.resolve().parent
    release = (base / cfg["release"]).resolve()
    if sha256_file(base / cfg["protocol"]) != PROTOCOL_SHA:
        raise ValueError("Frozen 28 November protocol fingerprint mismatch")
    out = args.output.resolve()
    protected = [release, *((base / spec["results"]).resolve().parent for spec in cfg["inputs"])]
    if any(out.is_relative_to(folder) for folder in protected) or out.exists():
        raise ValueError("Output must be a new directory outside the raw inputs and release")
    contracts, counts, splits = split_inputs(release)
    training, scores = {}, {}
    for spec in cfg["inputs"]:
        try:
            records, steps = load_input(spec, base, contracts, counts)
        except (OSError, ValueError, csv.Error) as error:
            issue(f"Input omitted ({spec['results']}): {error}")
            continue
        local = {tuple(row[k] for k in SCORE_COLUMNS[:-1]): row["score"] for row in records}
        duplicate = scores.keys() & local.keys()
        if duplicate:
            raise ValueError(f"Duplicate scores across input files: {sorted(duplicate)[:3]}")
        scores.update(local)
        for row in steps:
            key = tuple(row[k] for k in ("architecture", "budget_pct", "seed", "dataset", "arm"))
            if key in training and training[key] != row:
                raise ValueError(f"Inconsistent checkpoint or training metadata across inputs: {key}")
            training[key] = row
    by_seed, directions, global_scores = transfer(scores)
    in_domain = domain(scores)
    settings, steps = training_tables(training.values(), counts)
    split_summary = splits.groupby(["dataset", "split", "label", "budget_pct"], dropna=False).n.agg(
        min_n="min", median_n="median", max_n="max", n_seeds="size").reset_index()
    split_summary["varies_between_seeds"] = split_summary.min_n != split_summary.max_n
    primary = global_scores[(global_scores.metric == "auc") &
                            global_scores.budget_pct.isin(BUDGETS)].copy() if len(global_scores) else global_scores
    if primary.empty:
        primary = pd.DataFrame(columns=["architecture", "budget_pct", "metric", "family"])
    for arch in (*ARCH, "contrast"):
        for budget in BUDGETS:
            if not ((primary.architecture == arch) & (primary.budget_pct == budget)).any():
                primary.loc[len(primary), ["architecture", "budget_pct", "metric", "family"]] = [
                    arch, budget, "auc", "Unavailable"]
    plt.rcParams.update({"svg.hashsalt": "fixmatch-paper", "pdf.fonttype": 42, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    out.mkdir(parents=True, exist_ok=False)
    protocol_figure(out)
    domain_figure(in_domain, out)
    forest(by_seed, out, ("auc",), "figure_3_transfer_auc")
    heatmap(directions, out)
    forest(by_seed, out, ("f1_zeroshot", "f1_recal"), "figure_5_transfer_f1")
    tables = {
        "table_1_splits": split_summary, "table_2_training": settings, "table_3_transfer_auc": primary,
        "supplement_splits_by_seed": splits, "supplement_adam_steps": steps,
        "supplement_absolute_scores": pd.DataFrame([(*k, v) for k, v in sorted(scores.items())],
                                                  columns=SCORE_COLUMNS),
        "supplement_direction_effects": directions, "supplement_transfer_global": global_scores,
    }
    for name, frame in tables.items():
        export(frame, out, name, latex=True)
    export(pd.DataFrame({"issue": ISSUES}), out, "input_issues")


if __name__ == "__main__":
    main()
