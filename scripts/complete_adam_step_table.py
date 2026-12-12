#!/usr/bin/env python3
"""Complete the article Adam-step table from frozen pair audits and score metadata.

This only reads existing audit JSON and prediction sidecars; it does not train,
run inference, or inspect/change model checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
ARMS = ("fixmatch", "sham")
SEEDS = (42, 2024, 123, 314, 7)
BUDGETS = (3, 5, 7)
FIELDS = (
    "architecture", "budget_pct", "seed", "dataset", "arm",
    "checkpoint_sha256", "sampler", "adam_phase1_planned",
    "adam_phase2_planned", "adam_phase1_observed", "adam_phase2_observed",
)


def fail(message: str) -> None:
    raise SystemExit(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-root", type=Path, default=ROOT / "results/article_snapshot/Protocole et vérifications/convnext_3_5_7/pair_audits")
    parser.add_argument("--scores-root", type=Path, default=ROOT / "raw_predictions/convnext_3_5_7/scores")
    parser.add_argument("--table", type=Path, default=ROOT / "results/article_snapshot/Tableaux/supplement_adam_steps.csv")
    args = parser.parse_args()

    with args.table.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            fail(f"Unexpected Adam table schema: {reader.fieldnames}")
        rows = list(reader)

    key_fields = ("architecture", "budget_pct", "seed", "dataset", "arm")
    keys = {tuple(row[k] for k in key_fields) for row in rows}
    if len(keys) != len(rows):
        fail("The existing Adam table has duplicate run keys")
    # Rebuild this exact slice on every invocation so the script is idempotent.
    rows = [row for row in rows if not (
        row["architecture"] == "convnext_tiny" and int(row["budget_pct"]) in BUDGETS
    )]
    keys = {tuple(row[k] for k in key_fields) for row in rows}

    audits = sorted(args.audit_root.glob("seed*/*pct/verification.json"))
    expected_pairs = len(SEEDS) * len(DATASETS) * len(BUDGETS)
    if len(audits) != expected_pairs:
        fail(f"Expected {expected_pairs} ConvNeXt 3/5/7 pair audits; found {len(audits)}")
    added = 0
    for audit_path in audits:
        budget_dir = audit_path.parent.name
        dataset, budget_name = budget_dir.rsplit("_", 1)
        seed = int(audit_path.parents[1].name.removeprefix("seed"))
        budget = int(budget_name.removesuffix("pct"))
        if dataset not in DATASETS or seed not in SEEDS or budget not in BUDGETS:
            fail(f"Unexpected audit path: {audit_path}")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("status") != "PASS" or audit.get("n_arms") != 2 or not audit.get("losses_finite"):
            fail(f"Pair audit did not pass: {audit_path}")
        phase1 = int(audit["phase1_adam_steps_each"])
        phase2 = int(audit["phase2_adam_steps_each"])
        checkpoint_by_arm: dict[str, str] = {}
        for arm in ARMS:
            hashes = set()
            for target in DATASETS:
                if target == dataset:
                    continue
                sidecar = args.scores_root / f"seed{seed}" / arm / f"{dataset}_to_{target}_{budget}pct.csv.json"
                if not sidecar.is_file():
                    fail(f"Missing score metadata: {sidecar}")
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                expected = (seed, dataset, target, budget, arm)
                observed = (int(meta["seed"]), meta["source"], meta["target"], int(meta["budget_pct"]), meta["arm"])
                if observed != expected:
                    fail(f"Mismatched score metadata in {sidecar}: {observed} != {expected}")
                hashes.add(meta["checkpoint_sha256"])
            if len(hashes) != 1:
                fail(f"Checkpoint SHA differs across target directions: seed={seed}, {dataset}, {budget}%, {arm}")
            checkpoint_by_arm[arm] = hashes.pop()
        for arm in ARMS:
            key = ("convnext_tiny", str(budget), str(seed), dataset, arm)
            if key in keys:
                fail(f"ConvNeXt Adam row already exists: {key}")
            keys.add(key)
            rows.append({
                "architecture": "convnext_tiny", "budget_pct": str(budget),
                "seed": str(seed), "dataset": dataset, "arm": arm,
                "checkpoint_sha256": checkpoint_by_arm[arm], "sampler": "weighted",
                # The pair audit is PASS only after checking actual Adam calls
                # against the schedule expected from the frozen run config.
                "adam_phase1_planned": str(phase1), "adam_phase2_planned": str(phase2),
                "adam_phase1_observed": str(phase1), "adam_phase2_observed": str(phase2),
            })
            added += 1

    if added != 120:
        fail(f"Expected to add 120 audited arm rows; added {added}")
    order_arch = {name: i for i, name in enumerate(("resnet18", "convnext_tiny", "resnet18_100", "convnext_tiny_100"))}
    order_ds = {name: i for i, name in enumerate(DATASETS)}
    order_arm = {"fixmatch": 0, "sham": 1, "supervised": 2}
    rows.sort(key=lambda r: (order_arch.get(r["architecture"], 99), int(r["budget_pct"]), int(r["seed"]), order_ds.get(r["dataset"], 99), order_arm.get(r["arm"], 99)))
    with args.table.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    def tex_escape(value: str) -> str:
        return value.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
    tex = [r"\begin{tabular}{" + "l" * len(FIELDS) + "}", r"\hline",
           " & ".join(tex_escape(x) for x in FIELDS) + r" \\", r"\hline"]
    for row in rows:
        tex.append(" & ".join(tex_escape(row[k]) for k in FIELDS) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    args.table.with_suffix(".tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"Added {added} ConvNeXt 3/5/7 arm rows; table now has {len(rows)} rows.")


if __name__ == "__main__":
    main()
