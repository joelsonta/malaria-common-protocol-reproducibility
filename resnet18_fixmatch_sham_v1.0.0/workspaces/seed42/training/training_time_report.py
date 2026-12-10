import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
FIXMATCH = ROOT / "runs_v2b_fixmatch"

def run_seconds(summary_path):
    d = json.loads(summary_path.read_text())
    if "timing_seconds" in d:
        return float(d["timing_seconds"].get("total", 0))
    if "total_minutes" in d:
        return float(d["total_minutes"]) * 60.0
    return 0.0

def scan(root, phase_label, rows):
    if not root.exists():
        return
    for summ in sorted(root.glob("*/run_summary.json")):
        run = summ.parent.name
        ds = run.rsplit("_", 1)[0]
        secs = run_seconds(summ)
        rows.append((ds, phase_label, run, secs))

def fmt(secs):
    h = int(secs // 3600); m = int((secs % 3600) // 60)
    return f"{h}h{m:02d}"

def main():
    include_ecartes = "--ecartes" in sys.argv
    rows = []
    scan(RUNS, "baseline", rows)
    scan(FIXMATCH, "ssl", rows)
    if include_ecartes:
        for eco in (ROOT.parent / "datasets_ecartes").glob("*"):
            scan(eco / "training_runs", f"ecarte:{eco.name}:baseline", rows)
            scan(eco / "fixmatch_runs", f"ecarte:{eco.name}:ssl", rows)

    if not rows:
        print("Aucun run_summary.json trouve.")
        return

    from collections import defaultdict
    bykey = defaultdict(float); bynb = defaultdict(int)
    for ds, phase, run, secs in rows:
        bykey[(ds, phase)] += secs; bynb[(ds, phase)] += 1

    print(f"{'dataset':<14}{'phase':<10}{'#runs':>6}{'temps':>10}")
    print("-" * 42)
    for (ds, phase) in sorted(bykey):
        print(f"{ds:<14}{phase:<10}{bynb[(ds,phase)]:>6}{fmt(bykey[(ds,phase)]):>10}")

    total = sum(secs for *_, secs in rows)
    print("-" * 42)
    print(f"{'TOTAL':<14}{'':<10}{len(rows):>6}{fmt(total):>10}   ({total/3600:.2f} h)")

if __name__ == "__main__":
    main()
