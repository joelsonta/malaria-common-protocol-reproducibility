"""Paired cross-domain analysis, matching v1.0.0 analyse_crossdomain_sham.py."""

from __future__ import annotations

import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from analyse_pairs import BUDGETS, DATASETS, HERE, RELEASE, SEEDS, split_contract
from crossdomain_evaluate import OUT, scores_path


METRICS = ("auc", "ap", "f1_zeroshot", "f1_recal")
SPECIES = {"iml": "vivax", "bbbc041": "vivax", "nih": "falciparum", "plasmocount": "falciparum"}
T95_N5 = 2.776


def threshold_f1max(labels: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(labels, probs)
    if len(thr) == 0:
        return 0.5
    f1 = np.divide(2 * prec[:-1] * rec[:-1], prec[:-1] + rec[:-1],
                   out=np.zeros_like(prec[:-1]), where=(prec[:-1] + rec[:-1]) > 0)
    return float(thr[np.argmax(f1)])


def summarize(values: list[float]) -> dict:
    if len(values) != 5 or not all(math.isfinite(x) for x in values):
        raise ValueError("Five finite seed-level values are required")
    mean = st.mean(values)
    sd = st.stdev(values)
    half = T95_N5 * sd / math.sqrt(5)
    p = float(2 * stats.t.sf(abs(mean) / (sd / math.sqrt(5)), df=4)) if sd else (1.0 if mean == 0 else 0.0)
    return {"n_seeds": 5, "mean": mean, "ci_low": mean-half, "ci_high": mean+half,
            "ci_half_width": half, "sd": sd, "p_raw": p}


def read_scores(seed: int, source: str, target: str, budget: int, arm: str, contract: dict) -> dict:
    path = scores_path(seed, source, target, budget, arm)
    with np.load(path, allow_pickle=False) as z:
        val_lab, val_prob = z["val_labels"], z["val_probs"]
        test_lab, test_prob = z["test_labels"], z["test_probs"]
        threshold_src = float(z["source_threshold"])
    if not np.array_equal(val_lab, contract["val"]) or not np.array_equal(test_lab, contract["test"]):
        raise ValueError(f"Target labels/order differ from release split: {path}")
    if not np.isfinite(val_prob).all() or not np.isfinite(test_prob).all():
        raise ValueError(f"Non-finite scores: {path}")
    threshold_tgt = threshold_f1max(val_lab, val_prob)
    metrics = {
        "auc": float(roc_auc_score(test_lab, test_prob)),
        "ap": float(average_precision_score(test_lab, test_prob)),
        "f1_zeroshot": float(f1_score(test_lab, test_prob >= threshold_src)),
        "f1_recal": float(f1_score(test_lab, test_prob >= threshold_tgt)),
    }
    return {"metrics": metrics, "val_labels": val_lab, "test_labels": test_lab,
            "n_test": len(test_lab), "source_threshold": threshold_src,
            "target_threshold": threshold_tgt}


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def reference_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(line for line in handle
                                   if not line.lstrip().startswith(("#", '"#'))))


def holm_five(rows: list[dict]) -> None:
    family = [r for r in rows if r["kind"] == "global" and r["metric"] in ("auc", "ap")]
    family += [r for r in rows if r["kind"] == "budget_contrast"]
    if len(family) != 5:
        raise ValueError("Expected the release's five-test confirmatory family")
    running = 0.0
    still_rejecting = True
    for i, row in enumerate(sorted(family, key=lambda r: r["p_raw"])):
        remaining = 5-i
        running = min(1.0, max(running, remaining*row["p_raw"]))
        row["p_holm"] = running
        row["holm_significant"] = bool(still_rejecting and row["p_raw"] <= 0.05/remaining)
        if not row["holm_significant"]:
            still_rejecting = False
    for row in rows:
        if "p_holm" not in row:
            row["p_holm"] = ""
            row["holm_significant"] = "outside_family"


def main() -> None:
    directions = [(s,t) for s in DATASETS for t in DATASETS if s != t]
    expected = [(seed,s,t,b,arm) for seed in SEEDS for b in BUDGETS
                for s,t in directions for arm in ("fixmatch","sham")]
    missing = [str(scores_path(*x)) for x in expected if not scores_path(*x).is_file()]
    if missing:
        OUT.mkdir(exist_ok=True)
        (OUT/"missing_data.txt").write_text("\n".join(missing)+"\n")
        raise RuntimeError(f"{len(missing)}/240 score archives missing; see missing_data.txt")
    contracts = {(seed,ds): split_contract(seed,ds) for seed in SEEDS for ds in DATASETS}
    per_seed_rows = []
    deltas = defaultdict(dict)
    for seed,s,t,b,arm in expected:
        if arm == "sham":
            continue
        contract = contracts[seed,t]
        fm = read_scores(seed,s,t,b,"fixmatch",contract)
        sh = read_scores(seed,s,t,b,"sham",contract)
        if not np.array_equal(fm["test_labels"],sh["test_labels"]) or not np.array_equal(fm["val_labels"],sh["val_labels"]):
            raise ValueError(f"Arms have different target examples: seed{seed} {s}->{t} {b}%")
        for metric in METRICS:
            delta = fm["metrics"][metric]-sh["metrics"][metric]
            deltas[b,s,t,metric][seed] = delta
            per_seed_rows.append({"seed":seed,"source":s,"target":t,"budget_pct":b,
                                  "metric":metric,"fixmatch":fm["metrics"][metric],
                                  "sham":sh["metrics"][metric],"delta":delta,
                                  "n_test":fm["n_test"],
                                  "target_split_sha256":contract["split_csv_sha256"],
                                  "target_test_ids_sha256":contract["test_ids_sha256"]})
    direction_rows = []
    global_rows = []
    seed_global = {}
    for budget in BUDGETS:
        for metric in METRICS:
            for source,target in directions:
                vals = [deltas[budget,source,target,metric][seed] for seed in SEEDS]
                direction_rows.append({"source":source,"target":target,"budget_pct":budget,
                                       "species_group":"same" if SPECIES[source]==SPECIES[target] else "different",
                                       "metric":metric,**summarize(vals),"family":"exploratory_direction"})
            per_seed = [st.mean(deltas[budget,s,t,metric][seed] for s,t in directions) for seed in SEEDS]
            seed_global[budget,metric] = dict(zip(SEEDS,per_seed))
            global_rows.append({"kind":"global","budget_pct":budget,"metric":metric,
                                **summarize(per_seed),
                                "family":"holm5_confirmatory" if metric in ("auc","ap")
                                else ("secondary_prespecified" if budget==1 and metric=="f1_zeroshot"
                                      else "exploratory")})
    contrast = [seed_global[1,"auc"][seed]-seed_global[10,"auc"][seed] for seed in SEEDS]
    global_rows.append({"kind":"budget_contrast","budget_pct":"1-minus-10","metric":"auc",
                        **summarize(contrast),"family":"holm5_confirmatory"})
    holm_five(global_rows)

    # Compare estimates with the deposited ConvNeXt tables; this is descriptive
    # because architecture, training precision and stopping schedule all differ.
    ref_dir = reference_csv(RELEASE/"results"/"tables"/"supplementary"/"T11b_crossdomain_sham_par_direction.csv")
    ref_lookup = {(r["direction"],int(r["palier"]),r["metrique"]):r for r in ref_dir}
    comparisons = []
    for row in direction_rows:
        key=(f"{row['source']}->{row['target']}",row["budget_pct"],row["metric"])
        ref=ref_lookup.get(key)
        if ref is None:
            raise ValueError(f"ConvNeXt direction reference missing: {key}")
        conv=float(ref["effet_moyen"]);half=float(ref["ic95_demi_largeur"])
        comparisons.append({"direction":key[0],"budget_pct":key[1],"metric":key[2],
                            "resnet_delta":row["mean"],"resnet_ci_low":row["ci_low"],
                            "resnet_ci_high":row["ci_high"],
                            "convnext_delta":conv,"convnext_ci_low":conv-half,
                            "convnext_ci_high":conv+half,
                            "difference_of_estimates_descriptive":row["mean"]-conv})
    ref_global = reference_csv(RELEASE/"results"/"tables"/"supplementary"/"T11_crossdomain_sham.csv")
    lookup = {(r["perimetre"],r["palier"],r["metrique_ou_test"]):r for r in ref_global}
    global_comp=[]
    for row in global_rows:
        if row["kind"]=="global": key=("global",str(row["budget_pct"]),row["metric"])
        else: key=("contraste_budget","1-10","auc")
        ref=lookup.get(key)
        if ref is None:
            raise ValueError(f"ConvNeXt global reference missing: {key}")
        conv=float(ref["effet_ou_p"]);half=float(ref["ic95_demi_largeur"])
        global_comp.append({"kind":row["kind"],"budget_pct":row["budget_pct"],"metric":row["metric"],
                            "resnet_delta":row["mean"],"resnet_ci_low":row["ci_low"],"resnet_ci_high":row["ci_high"],
                            "resnet_p_raw":row["p_raw"],"resnet_p_holm":row["p_holm"],
                            "resnet_holm_significant":row["holm_significant"],
                            "convnext_delta":conv,"convnext_ci_low":conv-half,"convnext_ci_high":conv+half,
                            "convnext_p_raw":ref["p_ou_verdict"]})
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/"paired_seed_metrics.csv",per_seed_rows,list(per_seed_rows[0]))
    write_csv(OUT/"direction_effects_resnet.csv",direction_rows,list(direction_rows[0]))
    write_csv(OUT/"global_resnet.csv",global_rows,list(global_rows[0]))
    write_csv(OUT/"architecture_direction_comparison.csv",comparisons,list(comparisons[0]))
    write_csv(OUT/"architecture_global_comparison.csv",global_comp,list(global_comp[0]))
    lines = [
        "# ResNet-18 FixMatch − sham : évaluation inter-domaines",
        "",
        "Évaluation terminée : 80 checkpoints, 12 directions, 2 budgets, 5 seeds, 2 bras.",
        "Aucune donnée manquante. Scores et comparaisons appariés sur les mêmes splits cibles.",
        "",
        "## Protocole et limites",
        "",
        "Même prétraitement 224 px, TTA 11 vues, seuil F1max sur validation source, "
        "AUC/AP/F1 zero-shot/F1 recalibré sur validation cible que l'analyse ConvNeXt v1.0.0.",
        "IC95% t sur n=5 seeds (moyenne ± 2,776 s/√5). Famille Holm de cinq tests : "
        "AUC/AP à 1% et 10%, plus contraste AUC 1%-10%. F1 zero-shot à 1% est secondaire ; "
        "F1 recalibré et résultats par direction sont exploratoires.",
        "L'entraînement ResNet diffère aussi du ConvNeXt : bfloat16, 20 époques fixes "
        "et architecture différente. Une différence entre estimations n'isole pas l'effet de l'architecture.",
        "Les NPZ ne stockent pas les noms d'image ; les CSV figés, l'ordre du chargeur et "
        "les labels ordonnés vérifiés établissent l'appariement des jeux de test.",
        "",
        "## Global : ResNet contre ConvNeXt",
        "",
        "Δ = FixMatch − sham. Les colonnes donnent la moyenne [IC95%].",
        "",
        "| Budget | Mesure | ResNet-18 | p Holm ResNet | ConvNeXt-Tiny |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in global_comp:
        if row["kind"] != "global":
            continue
        rr = f"{row['resnet_delta']:+.4f} [{row['resnet_ci_low']:+.4f} ; {row['resnet_ci_high']:+.4f}]"
        cc = f"{row['convnext_delta']:+.4f} [{row['convnext_ci_low']:+.4f} ; {row['convnext_ci_high']:+.4f}]"
        ph = f"{row['resnet_p_holm']:.4f}" if isinstance(row['resnet_p_holm'],float) else "hors famille"
        lines.append(f"| {row['budget_pct']}% | {row['metric']} | {rr} | {ph} | {cc} |")
    lines += ["", "Le contraste AUC (effet 1% − effet 10%) figure dans `global_resnet.csv` "
              "et `architecture_global_comparison.csv`.", "",
              "## Par direction : moyennes des cinq seeds", "",
              "Chaque cellule est **ResNet / ConvNeXt**. Les IC95% par direction sont dans "
              "`architecture_direction_comparison.csv`.", "",
              "| Source → cible | Budget | Δ AUC | Δ AP | Δ F1 zero-shot | Δ F1 recalibré |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    comp_lookup = {(r['direction'],r['budget_pct'],r['metric']):r for r in comparisons}
    for budget in BUDGETS:
        for source,target in directions:
            direction=f"{source}→{target}"
            values=[]
            for metric in METRICS:
                r=comp_lookup[(f"{source}->{target}",budget,metric)]
                values.append(f"{r['resnet_delta']:+.4f} / {r['convnext_delta']:+.4f}")
            lines.append(f"| {direction} | {budget}% | " + " | ".join(values) + " |")
    lines += ["", "Aucun résultat par direction n'est corrigé pour multiplicité. "
              "Une absence de significativité ne prouve pas un effet nul.", ""]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    (OUT/"analysis_complete.json").write_text(json.dumps({"score_archives":len(expected),
        "directions":len(directions),"seeds":len(SEEDS),"budgets":len(BUDGETS),
        "paired_cells":len(expected)//2,"missing":0},indent=2))
    print("Verified 240/240 score archives; 120/120 paired direction×seed×budget cells; no missing data")
    for row in global_rows:
        print(f"{row['kind']} {row['budget_pct']} {row['metric']} Δ={row['mean']:+.6f} "
              f"IC95=[{row['ci_low']:+.6f},{row['ci_high']:+.6f}] p={row['p_raw']:.4g} "
              f"Holm={row['p_holm']}")


if __name__ == "__main__":
    main()
