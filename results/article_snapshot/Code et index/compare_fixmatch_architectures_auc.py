#!/usr/bin/env python3
"""Compare paired FixMatch–sham cross-domain AUC gains across architectures.

Read-only: this script neither trains nor performs model inference.

Example (replace placeholders with real files; do not use mean-only tables):
  python compare_fixmatch_architectures_auc.py \
    --resnet-results /path/to/resnet/paired_seed_metrics.csv \
    --convnext-results /path/to/convnext/paired_seed_metrics.csv \
    --resnet-metadata /path/to/resnet_direction_arm_metadata.csv \
    --convnext-metadata /path/to/convnext_direction_arm_metadata.csv \
    --release-dir /path/to/malaria_ssl_budget_matched_reproducibility-v1.0.0 \
    --protocol-file /path/to/PROTOCOL_2026-11-28.md

The real result-table schema is: seed, source, target, budget_pct, metric,
fixmatch, sham (one row per seed/direction/budget/metric). --result-columns
can map these logical names to other column names if necessary.

Metadata must contain ONE row per architecture/budget/seed/source/target/arm.
By default, its CSV columns have the following names. --metadata-columns
optionally maps these logical names to actual column names:
  budget, seed, source, target, arm, protocol_sha256, precision,
  phase1_epochs, phase2_epochs, phase1_adam_steps, phase2_adam_steps,
  source_split_sha256, target_split_sha256, target_test_ids_sha256,
  checkpoint_sha256, score_checkpoint_sha256, sampler, checkpoint_selection,
  status, architecture, results_sha256.
  architecture: resnet18 or convnext_tiny. results_sha256: SHA-256 of the
  exact results CSV from the audited metadata export. Use a consistent
  sampler name across architectures and use weighted for the NIH sampler.
These metadata are required evidence, not values inferred from the AUC table.
In particular, score_checkpoint_sha256 must identify the checkpoint used to
produce that direction/arm's AUC and must equal checkpoint_sha256. For NIH,
use metadata and scores from the corrected weighted-sampler checkpoints.
Missing or unverifiable metadata cause an error; no results are estimated.
Local evaluation caveat: the corrected ResNet NIH evaluator sets
cudnn.benchmark=True, whereas the ConvNeXt 1/10% evaluator sets it to False.
Record this difference when interpreting the comparison.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
from pathlib import Path

from scipy import stats


SEEDS = (42, 2024, 123, 314, 7)
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
BUDGETS = (1, 10)
ARMS = ("fixmatch", "sham")
DIRECTIONS = {(source, target) for source in DATASETS for target in DATASETS
              if source != target}
RESULT_FIELDS = ("budget", "seed", "source", "target", "metric", "fixmatch", "sham")
RESULT_DEFAULT = {"budget": "budget_pct", "seed": "seed", "source": "source",
                  "target": "target", "metric": "metric", "fixmatch": "fixmatch", "sham": "sham"}
META_FIELDS = ("budget", "seed", "source", "target", "arm", "protocol_sha256",
               "precision", "phase1_epochs", "phase2_epochs", "phase1_adam_steps",
               "phase2_adam_steps", "source_split_sha256", "target_split_sha256",
               "target_test_ids_sha256", "checkpoint_sha256", "score_checkpoint_sha256",
               "sampler", "checkpoint_selection", "status", "architecture", "results_sha256")
PRECISION = "cuda_bfloat16_no_grad_scaler"
SELECTION = "strict max source val ROC-AUC without TTA across 25 epochs"
PROTOCOL_SHA = "ff3d9b0c2c1d4ea2f735bea3252a0d2bb14dd289e08ff29675429457c2d73c34"
RELEASE_MANIFEST_SHA = "e4588ec35dd85310152376c28d71c4c2a6f0116a27d55120cc7046719a7c1dbc"


def fail(message: str) -> None:
    raise SystemExit(f"ERREUR : {message}")


def columns(path: Path | None, required: tuple[str, ...], default: dict | None = None) -> dict:
    mapping = json.loads(path.read_text(encoding="utf-8")) if path else default
    if not isinstance(mapping, dict) or set(mapping) != set(required):
        fail(f"Schéma de colonnes requis : {', '.join(required)}")
    if any(not isinstance(v, str) or not v for v in mapping.values()):
        fail("Noms de colonnes invalides")
    if len(set(mapping.values())) != len(mapping):
        fail("Plusieurs champs sont associés à la même colonne")
    return mapping


def rows(path: Path, mapping: dict) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            fail(f"{path} : en-tête CSV dupliqué")
        absent = set(mapping.values()) - set(reader.fieldnames or ())
        if absent:
            fail(f"{path} : colonnes absentes : {sorted(absent)}")
        result = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                fail(f"{path}:{reader.line_num} : ligne CSV mal formée")
            result.append({logical: row[actual].strip() for logical, actual in mapping.items()})
    if not result:
        fail(f"{path} : fichier vide")
    return result


def cell(row: dict) -> tuple[int, int, str, str]:
    try:
        budget, seed = int(row["budget"]), int(row["seed"])
    except ValueError:
        fail(f"Budget ou seed invalide : {row}")
    return budget, seed, row["source"], row["target"]


def required_cells() -> set[tuple[int, int, str, str]]:
    return {(budget, seed, source, target) for budget in BUDGETS
            for seed in SEEDS for source, target in DIRECTIONS}


def read_auc(path: Path, mapping: dict) -> dict:
    auc = {}
    for row in rows(path, mapping):
        if row["metric"].lower() not in ("auc", "roc_auc", "roc-auc"):
            continue
        key = cell(row)
        if key in auc:
            fail(f"{path} : AUC dupliquée pour {key}")
        try:
            pair = {arm: float(row[arm]) for arm in ARMS}
        except ValueError:
            fail(f"{path} : AUC non numérique pour {key}")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in pair.values()):
            fail(f"{path} : AUC hors de [0,1] pour {key}")
        auc[key] = pair
    expected = required_cells()
    if set(auc) != expected:
        fail(f"{path} : AUC manquantes={len(expected-set(auc))}, "
             f"clés inattendues={len(set(auc)-expected)} ; cinq seeds et 12 directions exigés par budget")
    return auc


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def frozen_splits(release: Path) -> dict:
    manifest = release / "MANIFEST_SHA256.txt"
    if sha256_file(manifest) != RELEASE_MANIFEST_SHA:
        fail(f"Manifeste v1.0.0 inattendu : {manifest}")
    entries = {}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split("\t", 2)
        if len(parts) == 3:
            entries[parts[2]] = parts[0]
    splits = {}
    for seed in SEEDS:
        for dataset in DATASETS:
            rel = f"data/splits/seed{seed}/{dataset}/annotations.csv.gz"
            compressed = (release / rel).read_bytes()
            if hashlib.sha256(compressed).hexdigest() != entries.get(rel):
                fail(f"Split source ou cible différent du manifeste : {rel}")
            raw = gzip.decompress(compressed)
            annotations = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            test = [r["filename"] for r in annotations
                    if r["split"] == "test" and r["label"] in ("0", "1")]
            tiers = [int(r["label_tier"]) for r in annotations
                     if r["split"] == "train" and r["label"] in ("0", "1")]
            steps = {}
            for budget in BUDGETS:
                labeled = sum(tier <= budget for tier in tiers)
                steps[budget] = (5 * math.ceil(labeled / 16),
                                 20 * math.ceil((len(tiers) - labeled) / 32))
            splits[seed, dataset] = (hashlib.sha256(raw).hexdigest(),
                                     hashlib.sha256("\n".join(test).encode()).hexdigest(), steps)
    return splits


def read_metadata(path: Path, mapping: dict, architecture: str, results_sha: str,
                  splits: dict) -> dict:
    metadata = {}
    expected = {key + (arm,) for key in required_cells() for arm in ARMS}
    for row in rows(path, mapping):
        key = cell(row) + (row["arm"],)
        if key not in expected:
            fail(f"{path} : clé de métadonnées inattendue : {key}")
        if key in metadata:
            fail(f"{path} : métadonnées dupliquées pour {key}")
        metadata[key] = row
        if row["architecture"] != architecture or row["results_sha256"] != results_sha:
            fail(f"{path} : architecture ou SHA-256 des résultats incompatible pour {key}")
        if row["protocol_sha256"] != PROTOCOL_SHA:
            fail(f"{path} : protocole non vérifié pour {key}")
        if row["precision"] != PRECISION:
            fail(f"{path} : précision différente de BF16 pour {key}")
        try:
            epoch_steps = tuple(int(row[name]) for name in
                                ("phase1_epochs", "phase2_epochs",
                                 "phase1_adam_steps", "phase2_adam_steps"))
        except ValueError:
            fail(f"{path} : époques/pas Adam non numériques pour {key}")
        budget, seed, source, target, _ = key
        source_hash, _, steps = splits[seed, source]
        target_hash, test_hash, _ = splits[seed, target]
        if epoch_steps != (5, 20, *steps[budget]):
            fail(f"{path} : calendrier ou pas Adam différents du protocole pour {key}")
        if (row["source_split_sha256"], row["target_split_sha256"],
                row["target_test_ids_sha256"]) != (source_hash, target_hash, test_hash):
            fail(f"{path} : split ou identifiants du test différents de v1.0.0 pour {key}")
        if row["status"].lower() not in ("complete", "pass"):
            fail(f"{path} : run incomplet pour {key}")
        if row["checkpoint_selection"] != SELECTION:
            fail(f"{path} : règle de checkpoint différente pour {key}")
        for name in ("source_split_sha256", "target_split_sha256",
                     "target_test_ids_sha256", "checkpoint_sha256",
                     "score_checkpoint_sha256"):
            value = row[name]
            if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                fail(f"{path} : empreinte SHA-256 absente/invalide pour {key}/{name}")
        if row["checkpoint_sha256"] != row["score_checkpoint_sha256"]:
            fail(f"{path} : le score ne provient pas du checkpoint déclaré pour {key}")
        if not row["sampler"]:
            fail(f"{path} : sampler non vérifié pour {key}")
        if source == "nih" and row["sampler"] != "weighted":
            fail(f"{path} : le checkpoint NIH doit provenir du sampler pondéré corrigé pour {key}")
    if set(metadata) != expected:
        fail(f"{path} : métadonnées manquantes={len(expected-set(metadata))}, "
             f"clés inattendues={len(set(metadata)-expected)}")
    return metadata


def check_pairing(resnet: dict, convnext: dict) -> None:
    for key in sorted(required_cells()):
        records = [metadata[key + (arm,)] for metadata in (resnet, convnext) for arm in ARMS]
        for field in ("source_split_sha256", "target_split_sha256",
                      "target_test_ids_sha256", "sampler",
                      "phase1_adam_steps", "phase2_adam_steps"):
            if len({row[field] for row in records}) != 1:
                fail(f"Comparaison non appariée : {key}/{field}")
    # Each source checkpoint is evaluated unchanged across its three targets.
    for metadata in (resnet, convnext):
        for budget in BUDGETS:
            for seed in SEEDS:
                for source in DATASETS:
                    for arm in ARMS:
                        hashes = {metadata[budget, seed, source, target, arm]["checkpoint_sha256"]
                                  for target in DATASETS if target != source}
                        if len(hashes) != 1:
                            fail(f"Checkpoint source variable : {(budget, seed, source, arm)}")


def t_test(values: list[float]) -> dict:
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    sem = sd / math.sqrt(n)
    critical = float(stats.t.ppf(0.975, df=n - 1))
    if sem == 0:
        return {"mean": mean, "df": n - 1, "p_raw": None}
    else:
        t_stat = mean / sem
        p_raw = float(2 * stats.t.sf(abs(t_stat), df=n - 1))
    return {"mean": mean, "ci_low": mean - critical * sem,
            "ci_high": mean + critical * sem, "t": t_stat,
            "df": n - 1, "p_raw": p_raw}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("resnet-results", "convnext-results", "resnet-metadata",
                 "convnext-metadata", "protocol-file"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--metadata-columns", type=Path)
    parser.add_argument("--result-columns", type=Path,
                        help="JSON mapping for result columns; defaults to the real paired_seed_metrics.csv schema")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path) and name != "release_dir" and not value.is_file():
            fail(f"Fichier introuvable : --{name.replace('_', '-')}={value}")
    result_cols = columns(args.result_columns, RESULT_FIELDS, RESULT_DEFAULT)
    meta_cols = columns(args.metadata_columns, META_FIELDS, {field: field for field in META_FIELDS})
    if sha256_file(args.protocol_file) != PROTOCOL_SHA:
        fail("Le fichier du protocole ne correspond pas à la version figée du 28 novembre")
    splits = frozen_splits(args.release_dir)
    resnet_auc = read_auc(args.resnet_results, result_cols)
    convnext_auc = read_auc(args.convnext_results, result_cols)
    resnet_meta = read_metadata(args.resnet_metadata, meta_cols, "resnet18",
                                sha256_file(args.resnet_results), splits)
    convnext_meta = read_metadata(args.convnext_metadata, meta_cols, "convnext_tiny",
                                  sha256_file(args.convnext_results), splits)
    check_pairing(resnet_meta, convnext_meta)

    results = {}
    print("Différence positive = gain FixMatch − sham plus grand sur ResNet-18.")
    print("Le contraste AUC est prévu dans la famille secondaire B du 28 novembre.")
    print("Holm sur les deux budgets AUC est une analyse exploratoire de cette sous-famille.")
    print("La famille B préspécifiée comprend quatre tests : AUC et AP aux deux budgets.")
    for budget in BUDGETS:
        differences = []
        print(f"\nBudget {budget} %")
        print("seed  effet_ResNet  effet_ConvNeXt  différence_ResNet_moins_ConvNeXt")
        for seed in SEEDS:
            effects = {}
            for architecture, auc in (("resnet", resnet_auc), ("convnext", convnext_auc)):
                gains = [auc[budget, seed, source, target]["fixmatch"]
                         - auc[budget, seed, source, target]["sham"]
                         for source, target in sorted(DIRECTIONS)]
                effects[architecture] = statistics.mean(gains)  # 12 directions, equal weight
            difference = effects["resnet"] - effects["convnext"]
            differences.append(difference)  # five seeds are the independent units
            print(f"{seed:4d}  {effects['resnet']:+.6f}      {effects['convnext']:+.6f}        {difference:+.6f}")
        results[budget] = t_test(differences)
    ordered = (sorted(BUDGETS, key=lambda budget: results[budget]["p_raw"])
               if all(results[b]["p_raw"] is not None for b in BUDGETS) else [])
    adjusted = 0.0
    for rank, budget in enumerate(ordered):
        adjusted = min(1.0, max(adjusted, (len(BUDGETS) - rank) * results[budget]["p_raw"]))
        results[budget]["p_holm"] = adjusted
    print("\nIC 95 % non ajustés ; test t bilatéral à un échantillon contre zéro ; Holm sur deux p.")
    for budget in BUDGETS:
        result = results[budget]
        if result["p_raw"] is None:
            print(f"{budget}% : moyenne={result['mean']:+.6f}, ddl={result['df']}. "
                  "Écart-type nul : IC de Student, t et p indéfinis.")
            continue
        holm = f"{result['p_holm']:.6g}" if "p_holm" in result else "indisponible"
        print(f"{budget}% : moyenne={result['mean']:+.6f}, IC95%=[{result['ci_low']:+.6f}, "
              f"{result['ci_high']:+.6f}], t={result['t']:+.6f}, ddl={result['df']}, "
              f"p_brute={result['p_raw']:.6g}, p_Holm={holm}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as error:
        fail(str(error))
