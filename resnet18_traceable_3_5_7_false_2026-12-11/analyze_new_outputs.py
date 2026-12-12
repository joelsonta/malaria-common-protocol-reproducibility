"""Audit and analyze only this run's 360 traceable NPZ outputs; no inference or training."""
from __future__ import annotations
import csv, hashlib, json, math, statistics
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
import crossdomain as ev

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ANALYSIS = OUT / "analysis"
METRICS = ("auc", "ap", "f1_zeroshot", "f1_recal")
REQUIRED = {"val_labels", "val_probs", "val_ids", "test_labels", "test_probs", "test_ids",
            "source_threshold", "checkpoint_sha256", "code_sha256", "tta_views",
            "source_validation_id", "protocol_sha256", "preprocessing_json"}

def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros_like(thresholds), where=(precision[:-1] + recall[:-1]) > 0)
    return float(thresholds[np.argmax(f1)])

def summary(vals: list[float]) -> dict:
    if len(vals) != 5 or not np.isfinite(vals).all():
        raise ValueError("Expected five finite seed-level effects")
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals)
    half = 2.776 * sd / math.sqrt(5)
    p = float(2 * stats.t.sf(abs(mean) / (sd / math.sqrt(5)), 4)) if sd else (1.0 if mean == 0 else 0.0)
    return {"n_seeds": 5, "mean": mean, "ci95_low": mean-half, "ci95_high": mean+half, "p_raw": p}

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty result: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def main() -> None:
    if ANALYSIS.exists():
        raise FileExistsError(f"Refusing to overwrite existing analysis: {ANALYSIS}")
    expected = {(s, src, tgt, b, arm) for s in ev.SEEDS for src in ev.DATASETS
                for tgt in ev.DATASETS if src != tgt for b in ev.BUDGETS
                for arm in ("fixmatch", "sham")}
    expected_paths = {ev.scores_path(*key) for key in expected}
    actual_paths = set((OUT / "scores").rglob("*.npz"))
    if actual_paths != expected_paths:
        raise ValueError(f"Expected 360 NPZs; missing={len(expected_paths-actual_paths)}, extra={len(actual_paths-expected_paths)}")
    if len(expected) != 360:
        raise AssertionError(f"Unexpected design size: {len(expected)}")
    contracts = {(s, ds): ev.split_contract(s, ds) for s in ev.SEEDS for ds in ev.DATASETS}
    code_sha = sha(Path(ev.__file__))
    deltas: dict[tuple, float] = {}
    paired_rows = []
    for seed, source, target, budget in sorted({key[:4] for key in expected}):
        arm_data = {}
        source_thr = {}
        for arm in ("fixmatch", "sham"):
            ckpt_sha = sha(ev.checkpoint(seed, source, budget, arm))
            threshold = ev.source_threshold(seed, source, budget, arm, contracts[seed, source])
            source_thr[arm] = threshold
            path = ev.scores_path(seed, source, target, budget, arm)
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) != REQUIRED:
                    raise ValueError(f"Wrong NPZ schema: {path}")
                arr = {k: z[k].copy() for k in z.files}
            for split in ("val", "test"):
                if not np.array_equal(arr[f"{split}_labels"], contracts[seed, target][split]) or \
                   not np.array_equal(arr[f"{split}_ids"], contracts[seed, target][f"{split}_ids"]):
                    raise ValueError(f"Target split/ID mismatch: {path} {split}")
                probs = arr[f"{split}_probs"]
                ids = arr[f"{split}_ids"]
                if len(probs) != len(arr[f"{split}_labels"]) or not np.isfinite(probs).all() or \
                   np.any((probs < 0) | (probs > 1)) or len(set(map(str, ids))) != len(ids):
                    raise ValueError(f"Invalid probabilities or duplicate IDs: {path} {split}")
            if set(map(str, arr["val_ids"])) & set(map(str, arr["test_ids"])):
                raise ValueError(f"Validation/test IDs overlap: {path}")
            if str(arr["checkpoint_sha256"]) != ckpt_sha or str(arr["code_sha256"]) != code_sha or \
               float(arr["source_threshold"]) != threshold or int(arr["tta_views"]) != 11 or \
               str(arr["source_validation_id"]) != f"seed{seed}/{source}/val" or \
               str(arr["protocol_sha256"]) != ev.PROTOCOL_SHA or \
               str(arr["preprocessing_json"]) != ev.PREPROCESSING:
                raise ValueError(f"Checkpoint/config/source-threshold provenance mismatch: {path}")
            target_thr = f1_threshold(arr["val_labels"], arr["val_probs"])
            y, p = arr["test_labels"], arr["test_probs"]
            scores = {"auc": float(roc_auc_score(y, p)),
                      "ap": float(average_precision_score(y, p)),
                      "f1_zeroshot": float(f1_score(y, p >= threshold, zero_division=0)),
                      "f1_recal": float(f1_score(y, p >= target_thr, zero_division=0))}
            arm_data[arm] = (arr, scores, target_thr, ckpt_sha)
        fm, sham = arm_data["fixmatch"], arm_data["sham"]
        for split in ("val", "test"):
            if not np.array_equal(fm[0][f"{split}_ids"], sham[0][f"{split}_ids"]) or \
               not np.array_equal(fm[0][f"{split}_labels"], sham[0][f"{split}_labels"]):
                raise ValueError(f"FixMatch/sham not paired by image ID: {seed}/{source}->{target}/{budget}")
        for metric in METRICS:
            delta = fm[1][metric] - sham[1][metric]
            deltas[seed, source, target, budget, metric] = delta
            paired_rows.append({"seed": seed, "source": source, "target": target,
                "budget_pct": budget, "metric": metric, "fixmatch": fm[1][metric], "sham": sham[1][metric],
                "delta_fixmatch_minus_sham": delta, "n_test": len(fm[0]["test_labels"]),
                "fixmatch_checkpoint_sha256": fm[3], "sham_checkpoint_sha256": sham[3],
                "source_threshold_fixmatch": source_thr["fixmatch"], "source_threshold_sham": source_thr["sham"],
                "target_validation_threshold_fixmatch": fm[2], "target_validation_threshold_sham": sham[2]})
    direction_rows=[]
    global_rows=[]
    for budget in ev.BUDGETS:
        for metric in METRICS:
            for source in ev.DATASETS:
                for target in ev.DATASETS:
                    if source == target: continue
                    vals=[deltas[s,source,target,budget,metric] for s in ev.SEEDS]
                    direction_rows.append({"source":source,"target":target,"budget_pct":budget,"metric":metric,**summary(vals)})
            seed_means=[statistics.mean(deltas[s,src,tgt,budget,metric]
                        for src in ev.DATASETS for tgt in ev.DATASETS if src != tgt) for s in ev.SEEDS]
            row={"budget_pct":budget,"metric":metric,**summary(seed_means),"p_holm":"","holm_significant":"outside_family"}
            global_rows.append(row)
    family=sorted((r for r in global_rows if r["metric"] in ("auc","ap")),key=lambda r:r["p_raw"])
    if len(family)!=6: raise ValueError("Expected frozen six-test family: AUC/AP × budgets 3/5/7")
    running=0.0; keep_rejecting=True
    for i,row in enumerate(family):
        row["p_holm"]=min(1.0,max(running,(6-i)*row["p_raw"]))
        row["holm_significant"]=bool(keep_rejecting and row["p_raw"]<=0.05/(6-i))
        running=row["p_holm"]; keep_rejecting=keep_rejecting and row["holm_significant"]
    ANALYSIS.mkdir(parents=True)
    write_csv(ANALYSIS/"paired_seed_metrics.csv",paired_rows)
    write_csv(ANALYSIS/"direction_effects.csv",direction_rows)
    write_csv(ANALYSIS/"global_effects.csv",global_rows)
    lines=["# ResNet-18 FixMatch − sham: transfert inter-domaines 3/5/7 %","",
           "Calculé exclusivement depuis les 360 NPZ de cette réévaluation (aucune prédiction antérieure).",
           "Unité statistique: cinq seeds; par seed, poids égal pour les 12 directions.",
           "IC 95 % non ajustés: Student t, df=4. Famille confirmatoire Holm: six tests bilatéraux, AUC et AP × trois budgets.",
           "F1 zero-shot et F1 recalibré sont exploratoires; recalibrage cible déterminé uniquement sur la validation cible.",
           "Les sorties et checkpoints sont identifiés par SHA-256; FixMatch/sham appariés par ID d’image.","",
           "| Budget | Mesure | Effet moyen [IC 95 %] | p brute | p Holm |","|---:|---|---:|---:|---:|"]
    for r in global_rows:
        ph=f"{r['p_holm']:.5g}" if isinstance(r['p_holm'],float) else "hors famille"
        lines.append(f"| {r['budget_pct']} % | {r['metric']} | {r['mean']:+.4f} [{r['ci95_low']:+.4f}; {r['ci95_high']:+.4f}] | {r['p_raw']:.5g} | {ph} |")
    (ANALYSIS/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (ANALYSIS/"analysis_complete.json").write_text(json.dumps({"input_npz_count":360,"paired_cells":180,
        "directions":12,"budgets":[3,5,7],"seeds":list(ev.SEEDS),"holm_family":"two-sided paired-seed t-tests: ROC-AUC and AP × 3 budgets; Holm m=6",
        "input_directory":str(OUT/"scores")},indent=2)+"\n")
    manifest=[]
    for p in sorted(ANALYSIS.iterdir()):
        if p.is_file(): manifest.append(f"{sha(p)}  {p.name}")
    (ANALYSIS/"SHA256SUMS").write_text("\n".join(manifest)+"\n",encoding="utf-8")
    print("Analysis complete: 360 NPZ audited; paired metrics, CIs and Holm family generated.",flush=True)

if __name__ == "__main__": main()
