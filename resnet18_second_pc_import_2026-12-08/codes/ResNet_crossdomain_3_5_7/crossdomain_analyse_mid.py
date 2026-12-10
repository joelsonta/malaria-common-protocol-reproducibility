"""Paired cross-domain analysis for the frozen ResNet 3/5/7% family; no training."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from analyse_pairs_mid import HERE, SEEDS, DATASETS, BUDGETS, split_contract
from crossdomain_mid import OUT, PREPROCESSING, PROTOCOL_SHA, checkpoint, scores_path, source_threshold

METRICS = ("auc", "ap", "f1_zeroshot", "f1_recal")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def threshold_f1(labels: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thresholds = precision_recall_curve(labels, probs)
    if not len(thresholds):
        return 0.5
    f = np.divide(2 * prec[:-1] * rec[:-1], prec[:-1] + rec[:-1],
                  out=np.zeros(len(thresholds)), where=(prec[:-1] + rec[:-1]) > 0)
    return float(thresholds[np.argmax(f)])


def read_scores(seed: int, source: str, target: str, budget: int, arm: str,
                contract: dict, ckpt_sha: str, code_sha: str,
                source_thr: float) -> dict:
    path = scores_path(seed, source, target, budget, arm)
    with np.load(path, allow_pickle=False) as z:
        required = {"val_labels", "val_probs", "val_ids", "test_labels", "test_probs",
                    "test_ids", "source_threshold", "checkpoint_sha256", "code_sha256", "tta_views",
                    "source_validation_id", "protocol_sha256", "preprocessing_json"}
        if set(z.files) != required:
            raise ValueError(f"Wrong score fields: {path}")
        arrays = {name: z[name].copy() for name in z.files}
    for split in ("val", "test"):
        if not np.array_equal(arrays[f"{split}_labels"], contract[split]) \
           or not np.array_equal(arrays[f"{split}_ids"], contract[f"{split}_ids"]):
            raise ValueError(f"Frozen target ID/label/order mismatch: {path}/{split}")
        p = arrays[f"{split}_probs"]
        if len(p) != len(contract[split]) or not np.isfinite(p).all() \
           or np.any((p < 0) | (p > 1)):
            raise ValueError(f"Invalid probabilities: {path}/{split}")
        if len(set(map(str, arrays[f"{split}_ids"]))) != len(p):
            raise ValueError(f"Duplicate IDs: {path}/{split}")
    if set(map(str, arrays["val_ids"])) & set(map(str, arrays["test_ids"])):
        raise ValueError(f"Val/test ID overlap: {path}")
    if str(arrays["checkpoint_sha256"]) != ckpt_sha \
       or str(arrays["code_sha256"]) != code_sha \
       or float(arrays["source_threshold"]) != source_thr \
       or int(arrays["tta_views"]) != 11 \
       or str(arrays["source_validation_id"]) != f"seed{seed}/{source}/val" \
       or str(arrays["protocol_sha256"]) != PROTOCOL_SHA \
       or str(arrays["preprocessing_json"]) != PREPROCESSING:
        raise ValueError(f"Checkpoint, source threshold, code or TTA mismatch: {path}")
    return arrays


def metrics(arr: dict, threshold: float) -> dict[str, float]:
    y = arr["test_labels"]
    p = arr["test_probs"]
    target_threshold = threshold_f1(arr["val_labels"], arr["val_probs"])
    return {"auc": float(roc_auc_score(y, p)),
            "ap": float(average_precision_score(y, p)),
            "f1_zeroshot": float(f1_score(y, p >= threshold, zero_division=0)),
            "f1_recal": float(f1_score(y, p >= target_threshold, zero_division=0))}


def summary(values: list[float]) -> dict:
    if len(values) != 5 or not all(math.isfinite(x) for x in values):
        raise ValueError("Five finite seed effects required")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = 2.776 * sd / math.sqrt(5)
    p = float(2 * stats.t.sf(abs(mean) / (sd / math.sqrt(5)), 4)) if sd else (1.0 if mean == 0 else 0.0)
    return {"mean": mean, "ci_low": mean-half, "ci_high": mean+half,
            "p_raw": p, "n_seeds": 5}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    expected = {(seed, source, target, budget, arm)
                for seed in SEEDS for source in DATASETS for target in DATASETS
                if source != target for budget in BUDGETS for arm in ("fixmatch", "sham")}
    actual = set((OUT / "scores").rglob("*.npz"))
    paths = {scores_path(*cell) for cell in expected}
    if actual != paths:
        raise ValueError(f"Expected 360 score files; missing={len(paths-actual)}, extra={len(actual-paths)}")
    contracts = {(seed, ds): split_contract(seed, ds) for seed in SEEDS for ds in DATASETS}
    code_sha = sha(HERE / "crossdomain_mid.py")
    effects = {}
    paired = []
    for seed, source, target, budget in sorted({x[:4] for x in expected}):
        arms = {}
        for arm in ("fixmatch", "sham"):
            c = contracts[seed, target]
            ckpt_sha = sha(checkpoint(seed, source, budget, arm))
            threshold = source_threshold(seed, source, budget, arm, contracts[seed, source])
            arr = read_scores(seed, source, target, budget, arm, c, ckpt_sha, code_sha, threshold)
            arms[arm] = (arr, metrics(arr, threshold))
        a, b = arms["fixmatch"][0], arms["sham"][0]
        for split in ("val", "test"):
            if not np.array_equal(a[f"{split}_ids"], b[f"{split}_ids"]) \
               or not np.array_equal(a[f"{split}_labels"], b[f"{split}_labels"]):
                raise ValueError(f"Unpaired target IDs or labels: {seed}/{source}->{target}/{budget}")
        for metric in METRICS:
            fm, sham = arms["fixmatch"][1][metric], arms["sham"][1][metric]
            delta = fm-sham
            effects[seed, source, target, budget, metric] = delta
            paired.append({"seed": seed, "source": source, "target": target,
                           "budget_pct": budget, "metric": metric, "fixmatch": fm,
                           "sham": sham, "delta": delta, "n_test": len(a["test_labels"])})
    directions = []
    globals_ = []
    for budget in BUDGETS:
        for metric in METRICS:
            for source in DATASETS:
                for target in DATASETS:
                    if source == target: continue
                    vals = [effects[s, source, target, budget, metric] for s in SEEDS]
                    directions.append({"source": source, "target": target, "budget_pct": budget,
                                       "metric": metric, **summary(vals)})
            seed_means = [statistics.mean(effects[s, source, target, budget, metric]
                           for source in DATASETS for target in DATASETS if source != target)
                          for s in SEEDS]
            globals_.append({"budget_pct": budget, "metric": metric,
                             **summary(seed_means), "p_holm": "", "holm_significant": "outside_family"})
    family = sorted((r for r in globals_ if r["metric"] in ("auc", "ap")), key=lambda r:r["p_raw"])
    if len(family) != 6: raise ValueError("Expected six tests in frozen Holm family")
    adjusted = 0.0
    rejecting = True
    for i, row in enumerate(family):
        remaining = 6-i
        adjusted = min(1.0, max(adjusted, remaining*row["p_raw"]))
        row["p_holm"] = adjusted
        row["holm_significant"] = bool(rejecting and row["p_raw"] <= 0.05/remaining)
        rejecting = rejecting and row["holm_significant"]
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "paired_seed_metrics.csv", paired)
    write_csv(OUT / "direction_effects.csv", directions)
    write_csv(OUT / "global_effects.csv", globals_)
    lines = ["# ResNet-18 FixMatch − sham : transfert inter-domaines 3/5/7 %", "",
             "360/360 évaluations, 180 cellules appariées, cinq seeds, 12 directions, aucune donnée manquante.",
             "Seuil zero-shot défini sur la validation source ; TTA 11 vues ; positif = infected (1).", "",
             "| Budget | Mesure | Différence [IC95 %] | p Holm |", "| --- | --- | ---: | ---: |"]
    for row in globals_:
        p = f"{row['p_holm']:.4g}" if isinstance(row["p_holm"], float) else "hors famille"
        lines.append(f"| {row['budget_pct']} % | {row['metric']} | {row['mean']:+.4f} "
                     f"[{row['ci_low']:+.4f} ; {row['ci_high']:+.4f}] | {p} |")
    lines.extend(["", "Les effets par direction sont exploratoires. Les runs ResNet NIH utilisent encore un sampler différent de ConvNeXt ; comparaison d'architecture NIH suspendue.", ""])
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "analysis_complete.json").write_text(json.dumps({"score_files":360,"paired_cells":180,
        "directions":12,"budgets":3,"seeds":5,"missing":0},indent=2)+"\n")
    print("360/360 score files and 180/180 paired cells verified; Holm family complete", flush=True)


if __name__ == "__main__": main()
