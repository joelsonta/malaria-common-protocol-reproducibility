import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
FIXMATCH = ROOT / "runs_v2b_fixmatch"
OUT_DIR = ROOT / "figures"

ACTIVE_DATASETS = ["iml", "nih", "bbbc041", "plasmocount"]
SSL_FRACTIONS = [1, 3, 5, 7, 10]
BASELINE_FRACTIONS = [1, 3, 5, 7, 10, 100]

def _load(path, keys):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d

def baseline_metric(ds, f, metric):
    d = _load(RUNS / f"{ds}_{f}pct" / "run_summary.json", ["test_metrics"])
    return d.get(metric) if d else None

def ssl_metric(ds, f, metric):
    d = _load(FIXMATCH / f"{ds}_{f}pct" / "run_summary.json", ["final_tta_test_metrics_f1max"])
    return d.get(metric) if d else None

def plot_metric(metric, ylabel, outname):
    n = len(ACTIVE_DATASETS)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)

    for idx, ds in enumerate(ACTIVE_DATASETS):
        ax = axes[idx // ncols][idx % ncols]

        bx = [f for f in BASELINE_FRACTIONS if baseline_metric(ds, f, metric) is not None]
        by = [baseline_metric(ds, f, metric) for f in bx]
        sx = [f for f in SSL_FRACTIONS if ssl_metric(ds, f, metric) is not None]
        sy = [ssl_metric(ds, f, metric) for f in sx]

        if bx:
            ax.plot(bx, by, "o-", label="baseline supervise", color="#555555")
        if sx:
            ax.plot(sx, sy, "s-", label="SSL (FixMatch+Focal)", color="#c0392b")
        top = baseline_metric(ds, 100, metric)
        if top is not None:
            ax.axhline(top, ls="--", lw=1, color="#999999", label="plafond 100% sup.")

        ax.set_title(ds)
        ax.set_xlabel("% de labels")
        ax.set_ylabel(ylabel)
        ax.set_xticks(BASELINE_FRACTIONS)
        ax.grid(True, alpha=0.3)
        if bx or sx:
            ax.legend(fontsize=8)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(f"Efficacite-label : {ylabel} vs fraction de labels (par dataset)")
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / outname
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {out}")

def main():
    plot_metric("auc", "ROC-AUC", "label_efficiency_auc.png")
    plot_metric("f1", "F1", "label_efficiency_f1.png")

if __name__ == "__main__":
    main()
