"""Analyse read-only des 40 paires ResNet-18, selon analyse_sham.py v1.0.0.

Écrit uniquement dans analysis_results/. Ne charge jamais les checkpoints.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


HERE = Path(__file__).resolve().parent
RELEASE = HERE / "reference_release_v1.0.0"
OUT = HERE / "analysis_results"
SEEDS = (42, 2024, 123, 314, 7)
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
BUDGETS = (3, 5, 7)
ARMS = {"fixmatch": "runs_v2b_fixmatch", "sham": "runs_sham_fixmatch"}
METRICS = ("auc", "ap", "f1")
T95_N5 = 2.776  # exact constant used by release analysis/analyse_sham.py


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_contract(seed: int, dataset: str) -> dict:
    gz_path = RELEASE / "data" / "splits" / f"seed{seed}" / dataset / "annotations.csv.gz"
    staged = HERE / "workspaces" / f"seed{seed}" / "data_processed" / dataset / "annotations.csv"
    with gzip.open(gz_path, "rb") as handle:
        released_bytes = handle.read()
    if staged.read_bytes() != released_bytes:
        raise ValueError(f"Staged split differs from v1.0.0: {seed}/{dataset}")
    rows = list(csv.DictReader(released_bytes.decode("utf-8-sig").splitlines()))
    retained = {split: [r for r in rows if r["split"] == split and r["label"] in ("0", "1")]
                for split in ("train", "val", "test")}
    out = {split: np.asarray([int(r["label"]) for r in part], dtype=np.int64)
           for split, part in retained.items()}
    out["test_ids_sha256"] = sha256("\n".join(r["filename"] for r in retained["test"]).encode())
    out["val_ids"] = np.asarray([f"{dataset}:{r['filename']}" for r in retained["val"]])
    out["test_ids"] = np.asarray([f"{dataset}:{r['filename']}" for r in retained["test"]])
    out["split_csv_sha256"] = sha256(released_bytes)
    out["tiers"] = retained["train"]
    return out


def read_run(seed: int, dataset: str, budget: int, arm: str, contract: dict) -> dict:
    path = HERE / "workspaces" / f"seed{seed}" / "training" / ARMS[arm] / f"{dataset}_{budget}pct"
    summary_path = path / "run_summary.json"
    score_path = path / "raw_scores_tta.npz"
    checkpoint_path = path / "best_model.pt"
    missing = [str(p) for p in (summary_path, score_path, checkpoint_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing artifacts: " + ", ".join(missing))
    summary = json.loads(summary_path.read_text())
    if summary["dataset"] != dataset or int(summary["fraction"]) != budget:
        raise ValueError(f"Wrong run identity: {summary_path}")
    if summary.get("precision") != "cuda_bfloat16_no_grad_scaler":
        raise ValueError(f"Unexpected run protocol: {summary_path}")
    labeled = sum(int(r["label_tier"]) <= budget for r in contract["tiers"])
    unlabeled = len(contract["tiers"]) - labeled
    expected_steps = (5 * math.ceil(labeled / 16), 20 * math.ceil(unlabeled / 32))
    observed_steps = (summary["phase1_updates"], summary["phase2_updates"])
    if (summary["n_labeled"], summary["n_unlabeled"]) != (labeled, unlabeled):
        raise ValueError(f"Training pools differ from split: {summary_path}")
    if observed_steps != expected_steps:
        raise ValueError(f"Adam updates differ from budget: {summary_path}")
    with np.load(score_path, allow_pickle=False) as scores:
        arrays = {name: scores[name].copy() for name in
                  ("val_labels", "val_probs", "test_labels", "test_probs")}
    for split in ("val", "test"):
        labels = arrays[f"{split}_labels"]
        probs = arrays[f"{split}_probs"]
        if not np.array_equal(labels, contract[split]):
            raise ValueError(f"{arm} {split} labels/order differ from release split: {score_path}")
        if len(probs) != len(labels) or not np.isfinite(probs).all() or not ((0 <= probs) & (probs <= 1)).all():
            raise ValueError(f"Invalid {split} probabilities: {score_path}")
    labels, probs = arrays["test_labels"], arrays["test_probs"]
    threshold = float(summary["f1max_threshold"])
    metrics = {
        "auc": float(roc_auc_score(labels, probs)),
        "ap": float(average_precision_score(labels, probs)),
        "f1": float(f1_score(labels, probs >= threshold)),
    }
    reported = summary["final_tta_test_metrics_f1max"]
    for metric in ("auc", "f1"):
        if not math.isclose(metrics[metric], reported[metric], abs_tol=1e-6):
            raise ValueError(f"Recomputed {metric} differs from summary: {summary_path}")
    return {"metrics": metrics, "threshold": threshold, "labels": labels,
            "val_labels": arrays["val_labels"], "updates": observed_steps,
            "score_path": score_path}


def paired_stats(values: list[float]) -> dict:
    if len(values) != 5 or not all(math.isfinite(x) for x in values):
        raise ValueError("Five finite seed-level differences are required")
    mean = st.mean(values)
    sd = st.stdev(values)
    half = T95_N5 * sd / math.sqrt(5)
    p = float(2 * stats.t.sf(abs(mean) / (sd / math.sqrt(5)), df=4)) if sd else (1.0 if mean == 0 else 0.0)
    return {"n_seeds": 5, "mean": mean, "ci_low": mean - half,
            "ci_high": mean + half, "ci_half_width": half, "sd": sd, "p_raw": p}


def holm_four(rows: list[dict]) -> None:
    family = [r for r in rows if r["metric"] in ("auc", "f1")]
    if len(family) != 4:
        raise ValueError("Expected the release's four-test confirmatory family")
    running = 0.0
    still_rejecting = True
    for index, row in enumerate(sorted(family, key=lambda r: r["p_raw"])):
        remaining = 4 - index
        running = min(1.0, max(running, remaining * row["p_raw"]))
        row["p_holm"] = running
        row["holm_significant"] = bool(still_rejecting and row["p_raw"] <= 0.05 / remaining)
        if not row["holm_significant"]:
            still_rejecting = False
    for row in rows:
        if row["metric"] == "ap":
            row["p_holm"] = ""
            row["holm_significant"] = "secondary_outside_family"


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    # Strict completeness: a missing or mismatched pair aborts rather than changing n.
    contracts = {(seed, ds): split_contract(seed, ds) for seed in SEEDS for ds in DATASETS}
    seed_rows = []
    deltas = defaultdict(dict)
    checked = 0
    for seed in SEEDS:
        for dataset in DATASETS:
            contract = contracts[(seed, dataset)]
            for budget in BUDGETS:
                fm = read_run(seed, dataset, budget, "fixmatch", contract)
                sh = read_run(seed, dataset, budget, "sham", contract)
                if not np.array_equal(fm["labels"], sh["labels"]) or not np.array_equal(fm["val_labels"], sh["val_labels"]):
                    raise ValueError(f"Arms evaluated different examples: {seed}/{dataset}/{budget}")
                if fm["updates"] != sh["updates"]:
                    raise ValueError(f"Unequal actual Adam steps: {seed}/{dataset}/{budget}")
                for metric in METRICS:
                    delta = fm["metrics"][metric] - sh["metrics"][metric]
                    deltas[(dataset, budget, metric)][seed] = delta
                    seed_rows.append({"seed": seed, "dataset": dataset, "budget_pct": budget,
                                      "metric": metric, "fixmatch": fm["metrics"][metric],
                                      "sham": sh["metrics"][metric], "delta": delta,
                                      "n_test": len(fm["labels"]),
                                      "split_csv_sha256": contract["split_csv_sha256"],
                                      "test_ids_sha256": contract["test_ids_sha256"]})
                checked += 1
    dataset_rows = []
    global_rows = []
    for budget in BUDGETS:
        for metric in METRICS:
            for dataset in DATASETS:
                vals = [deltas[(dataset, budget, metric)][seed] for seed in SEEDS]
                dataset_rows.append({"dataset": dataset, "budget_pct": budget,
                                     "metric": metric, **paired_stats(vals),
                                     "family": "exploratory_dataset"})
            per_seed = [st.mean(deltas[(dataset, budget, metric)][seed] for dataset in DATASETS)
                        for seed in SEEDS]
            global_rows.append({"budget_pct": budget, "metric": metric,
                                **paired_stats(per_seed),
                                "family": "confirmatory_holm4" if metric in ("auc", "f1") else "secondary_outside_holm"})
    holm_four(global_rows)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "paired_seeds.csv", seed_rows,
              ["seed", "dataset", "budget_pct", "metric", "fixmatch", "sham", "delta",
               "n_test", "split_csv_sha256", "test_ids_sha256"])
    write_csv(OUT / "paired_by_dataset.csv", dataset_rows,
              ["dataset", "budget_pct", "metric", "n_seeds", "mean", "ci_low", "ci_high",
               "ci_half_width", "sd", "p_raw", "family"])
    write_csv(OUT / "paired_global.csv", global_rows,
              ["budget_pct", "metric", "n_seeds", "mean", "ci_low", "ci_high",
               "ci_half_width", "sd", "p_raw", "p_holm", "holm_significant", "family"])
    print(f"Verified {checked}/40 complete pairs, {checked*2}/80 runs; no missing data.")
    print("All staged CSVs match v1.0.0; both arms' ordered val/test labels match their release split.")
    print("Actual Adam updates match within every pair. Output:", OUT)
    for row in global_rows:
        print(f"{row['budget_pct']}% {row['metric']:3} {row['mean']:+.6f} "
              f"[{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] "
              f"p={row['p_raw']:.4g} Holm={row['p_holm']}")


if __name__ == "__main__":
    main()
