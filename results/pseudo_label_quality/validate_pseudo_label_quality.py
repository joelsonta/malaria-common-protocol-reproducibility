#!/usr/bin/env python3
"""CPU-only final audit of all per-image pseudo-label inference outputs."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import pandas as pd

import evaluate_pseudo_label_quality as ev

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "results"


def close(a, b, tol=2e-7):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def main():
    runs = ev.resnet_checkpoints(ROOT) + ev.convnext_checkpoints(ROOT)
    expected = {(r["architecture"], r["dataset"], int(r["budget_pct"]), int(r["seed"])): r for r in runs}
    if len(expected) != 200:
        raise ValueError(f"authorized checkpoint matrix has {len(expected)} keys, expected 200")

    table_path = OUT / "pseudo_label_quality_summary.csv"
    if not table_path.is_file():
        raise FileNotFoundError(f"aggregate summary missing: {table_path}")
    table = list(csv.DictReader(table_path.open(newline="", encoding="utf-8")))
    table_keys = [(r["architecture"], r["dataset"], int(r["budget_pct"]), int(r["seed"])) for r in table]
    if len(table) != 200 or len(set(table_keys)) != 200 or set(table_keys) != set(expected):
        raise ValueError("aggregate summary must contain exactly one row for each of 200 authorized checkpoints")

    predictions = list(OUT.rglob("*.csv.gz"))
    summaries = list(OUT.rglob("*.summary.json"))
    if len(predictions) != 200 or len(summaries) != 200:
        raise ValueError(f"expected 200 prediction archives and 200 run summaries; got {len(predictions)} and {len(summaries)}")

    for key, run in expected.items():
        arch, dataset, budget, seed = key
        path = OUT / arch.lower().replace("-", "").replace(" ", "_") / f"{dataset}_{budget}pct_seed{seed}.csv.gz"
        meta_path = path.with_suffix(".summary.json")
        if not path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"missing per-run outputs for {key}")
        checkpoint_sha = ev.sha(run["checkpoint"])
        split_path = (ROOT / "malaria_common_protocol_reproducibility"
                      / "malaria_ssl_budget_matched_reproducibility-v1.0.0" / "data" / "splits"
                      / f"seed{seed}" / dataset / "annotations.csv.gz")
        split_sha = ev.sha(split_path)
        history_sha = ev.sha(run["history"])
        raw = gzip.open(split_path, "rb").read()
        full = pd.read_csv(io.BytesIO(raw))
        pool = full[(full["label"].isin([0, 1])) & (full["split"] == "train")
                    & (full["label_tier"] > budget)]
        expected_labels = dict(zip(pool["filename"].astype(str), pool["label"].astype(int)))
        with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ev.PRED_FIELDS:
                raise ValueError(f"unexpected columns in {path}: {reader.fieldnames}")
            records = list(reader)
        ids = [r["image_id"] for r in records]
        if len(records) != len(expected_labels) or len(set(ids)) != len(ids):
            raise ValueError(f"count or duplicate-ID mismatch in {path}")
        if set(ids) != set(expected_labels):
            raise ValueError(f"image ID set differs from frozen unlabeled split in {path}")
        confidence = []; pseudo = []; labels = []; accepted = []
        for r in records:
            if (r["architecture"], r["dataset"], int(r["budget_pct"]), int(r["seed"])) != key:
                raise ValueError(f"run-key mismatch in {path}")
            name = r["image_id"]
            label = int(r["label_true"]); pred = int(r["pseudo_label"])
            conf = float(r["confidence"]); accept = int(r["accepted"])
            if label != expected_labels[name] or pred not in (0, 1) or not math.isfinite(conf) or not .5 <= conf <= 1:
                raise ValueError(f"invalid label/pseudo-label/confidence in {path}: {name}")
            if accept != int(conf >= ev.TAU):
                raise ValueError(f"acceptance threshold mismatch in {path}: {name}")
            if r["checkpoint_sha256"] != checkpoint_sha or r["split_sha256"] != split_sha \
               or r["source_history_sha256"] != history_sha:
                raise ValueError(f"provenance SHA mismatch in {path}: {name}")
            confidence.append(conf); pseudo.append(pred); labels.append(label); accepted.append(bool(accept))
        conf = pd.Series(confidence).to_numpy(); pred = pd.Series(pseudo).to_numpy()
        y = pd.Series(labels).to_numpy(); acc = pd.Series(accepted).to_numpy(dtype=bool)
        n, nacc = len(y), int(acc.sum())
        precision = float((pred[acc] == y[acc]).mean()) if nacc else ""
        meanconf = float(conf.mean())
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("checkpoint_sha256") != checkpoint_sha or metadata.get("split_sha256") != split_sha \
           or metadata.get("history_sha256") != history_sha or int(metadata.get("n_unlabeled", -1)) != n \
           or int(metadata.get("n_accepted", -1)) != nacc or not close(metadata.get("mean_confidence_all"), meanconf):
            raise ValueError(f"per-run metadata does not match predictions in {meta_path}")
        row = next(r for r in table if (r["architecture"], r["dataset"], int(r["budget_pct"]), int(r["seed"])) == key)
        if int(row["n_unlabeled"]) != n or int(row["n_accepted"]) != nacc \
           or not close(row["acceptance_rate_image_weighted"], nacc / n) \
           or not close(row["precision_accepted_overall"], precision) \
           or not close(row["mean_confidence_all"], meanconf):
            raise ValueError(f"aggregated metrics do not match per-image predictions for {key}")

    report = OUT / "final_validation.md"
    report.write_text("""# Final validation: pseudo-label quality inference

- Authorized FixMatch checkpoints: **200/200 verified**.
- Aggregate summary rows: **200**, with unique architecture/dataset/budget/seed keys.
- Per-image archives and run summaries: **200 + 200**.
- For every archive: IDs and labels match the frozen unlabeled training split; no missing or duplicate IDs.
- For every row: checkpoint, split and source-history hashes match; acceptance equals confidence ≥ 0.95.
- Aggregate accepted counts, image-weighted acceptance, accepted-label precision and mean confidence match the per-image records.
- Audit used CPU only; no training or GPU inference was run.

The separate `validation_report.md` documents the inference method and the
distinction between sample-weighted re-evaluation acceptance and the training
history's mean-of-minibatch `mask_rate`.
""", encoding="utf-8")
    print("PASS: 200 checkpoints, 200 per-image archives, 200 aggregate rows; IDs, labels, SHAs and aggregate metrics agree.")


if __name__ == "__main__":
    main()
