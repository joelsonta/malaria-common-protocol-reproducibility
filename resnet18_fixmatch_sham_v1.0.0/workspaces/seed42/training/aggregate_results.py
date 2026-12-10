import json
from pathlib import Path

import pandas as pd

RUNS_ROOT = Path(__file__).parent / "runs"

def main():
    rows = []
    for summary_path in sorted(RUNS_ROOT.glob("*/run_summary.json")):
        with open(summary_path) as f:
            s = json.load(f)

        default = s["test_metrics"]
        optimal = s.get("test_metrics_optimal_threshold", default)
        timing = s["timing_seconds"]

        rows.append({
            "dataset": s["dataset"],
            "label_fraction": s["label_fraction"],
            "n_train": s["n_train"], "n_val": s["n_val"], "n_test": s["n_test"],
            "f1": default["f1"], "recall": default["recall"],
            "precision": default["precision"], "auc": default["auc"],
            "fn": default["fn"], "fp": default["fp"],
            "optimal_threshold": s.get("optimal_threshold", 0.5),
            "recall_opt": optimal["recall"], "fn_opt": optimal["fn"],
            "f1_opt": optimal["f1"], "precision_opt": optimal["precision"],
            "total_minutes": round(timing["total"] / 60, 1),
        })

    if not rows:
        print(f"Aucun run_summary.json trouve sous {RUNS_ROOT}")
        return

    df = pd.DataFrame(rows).sort_values(["label_fraction", "dataset"])
    out_path = RUNS_ROOT / "aggregated_results.csv"
    df.to_csv(out_path, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(df.to_string(index=False))
    print(f"\nSauvegarde -> {out_path}")

if __name__ == "__main__":
    main()
