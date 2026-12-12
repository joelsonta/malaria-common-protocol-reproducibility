# Résultats de l’article sur le paludisme

Cette archive rassemble les exports existants du protocole commun et leur provenance. Les fichiers de la release ancienne sous FP16 avec arrêt anticipé ne fournissent aucune valeur aux nouvelles figures ou tableaux.

## Index des figures

| Figure | Fichiers | Données tracées |
|---|---|---|
| Protocole | Figures/figure_1_protocol.pdf, .svg | Figures/figure_1_protocol_values.csv et Protocole et vérifications/PROTOCOL_2026-11-28.md |
| Performances en domaine | Figures/figure_2_in_domain.pdf, .svg | Figures/figure_2_in_domain_values.csv, Scores détaillés/paper_inputs_legacy/*_in_domain.csv et Scores détaillés/100pct/*_in_domain_metrics.csv |
| Gain ROC-AUC en transfert | Figures/figure_3_transfer_auc.pdf, .svg | Figures/figure_3_transfer_auc_values.csv, Tableaux/table_3_transfer_auc.csv |
| Directions de transfert | Figures/figure_4_transfer_directions.pdf, .svg | Figures/figure_4_transfer_directions_values.csv, Tableaux/supplement_direction_effects.csv |
| F1 en transfert | Figures/figure_5_transfer_f1.pdf, .svg | Figures/figure_5_transfer_f1_values.csv, Tableaux/supplement_transfer_global.csv |

Les titres, axes et clés des figures forment leurs légendes. Aucune figure supplémentaire PDF/SVG du protocole commun n’était disponible au moment de l’assemblage. Les anciennes figures de la release sont exclues. Les résultats intermédiaires ConvNeXt sont fournis en supplément de données, sans figure dédiée dans cette version.

## Index des tableaux

| Tableau | Fichiers | Source |
|---|---|---|
| Données et splits | Tableaux/table_1_splits.csv, .tex | Protocole et vérifications/release_v1.0.0/splits/ et Tableaux/supplement_splits_by_seed.csv |
| Protocole d’entraînement | Tableaux/table_2_training.csv, .tex | Tableaux/supplement_adam_steps.csv et audits de paires |
| Résultats principaux | Tableaux/table_3_transfer_auc.csv, .tex | Scores détaillés/paper_inputs_legacy/*_transfer.csv et Analyses statistiques/contrast_auc_by_seed_and_tests.txt |
| Suppléments | Tableaux/supplement_*.csv, .tex | Scores agrégés vérifiés et splits figés |

## Scores et statistiques

Scores détaillés/paper_inputs_legacy/ contient les métriques de la comparaison principale à 1 % et 10 %. Les références supervisées figurent dans Scores détaillés/100pct/. Les scores ResNet de transfert à 3 %, 5 % et 7 % ont été remplacés par la réévaluation traçable : les métriques appariées sont dans resnet18_transfer_3_5_7.csv, les prédictions image par image dans raw_predictions/resnet18_3_5_7_false/, et l’analyse préenregistrée dans Analyses statistiques/crossdomain_results_3_5_7/. L’extension ConvNeXt aux mêmes budgets reste dans convnext_tiny_transfer_3_5_7.csv et Analyses statistiques/convnext_3_5_7/. Ces résultats intermédiaires ne sont pas inclus dans le contraste principal 1 %/10 %.

Analyses statistiques/contrast_auc_by_seed_and_tests.txt donne les cinq contrastes appariés par budget. Figures/figure_3_transfer_auc_values.csv donne aussi les effets moyens par seed et leurs intervalles. Tableaux/table_3_transfer_auc.csv contient les p brutes et les deux corrections Holm. Le plan daté prévoyait une famille secondaire de quatre tests sur ROC-AUC et AP. La correction limitée aux deux tests ROC-AUC est exploratoire.

## Vérifications et éléments incomplets

Les évaluations de transfert ResNet 1 %/10 % et 3 %/5 %/7 % publiées ici conservent les identifiants et labels des images, les probabilités et l’empreinte SHA-256 du checkpoint. La réévaluation 3/5/7 utilise les checkpoints NIH à sampler pondéré, BF16 à l’entraînement et cudnn.benchmark=False à l’inférence. Les 360 NPZ ont été revérifiés contre les splits figés, appariés par identifiant d’image et recalculés par scripts inclus. Le plan statistique daté définit Holm sur six tests (ROC-AUC et AP aux trois budgets) ; F1 et effets par direction sont exploratoires. Le fichier Tableaux/supplement_adam_steps.csv décrit les pas Adam prévus et observés. La note `resnet18_traceable_3_5_7_false_2026-12-11/PROTOCOL_ADDENDUM_2026-12-12.md` documente la correction NIH postérieure au plan figé, conservé sans modification.

Les scores de test en domaine à 100 % sont disponibles pour les deux architectures et figurent dans la figure 2. Les références supervisées à 100 % en domaine et en transfert sont dans Scores détaillés/100pct/. Aucune figure supplémentaire du protocole commun n’est disponible en PDF ou SVG. Aucun résultat manquant n’a été remplacé par une sortie de l’ancien protocole.

## Commandes employées

Depuis le dossier de travail original :

```bash
malaria-v1-training-py312/bin/python prepare_fixmatch_paper_inputs.py --allow-legacy-order --output paper_inputs_legacy
malaria-v1-training-py312/bin/python compare_fixmatch_architectures_auc.py --resnet-results paper_inputs_legacy/resnet18_transfer.csv --convnext-results paper_inputs_legacy/convnext_tiny_transfer.csv --resnet-metadata paper_inputs_legacy/resnet18_transfer_metadata.csv --convnext-metadata paper_inputs_legacy/convnext_tiny_transfer_metadata.csv --release-dir malaria_ssl_budget_matched_reproducibility-v1.0.0 --protocol-file convnext_resnet_matched_pilot_2026-11-28/PROTOCOL_2026-11-28.md
malaria-v1-training-py312/bin/python add_supervised_paper_references.py --config paper_inputs_legacy/inputs.json --output paper_inputs_final
malaria-v1-training-py312/bin/python add_indomain_paper_references.py --config paper_inputs_final/inputs.json --output paper_inputs_complete
malaria-v1-training-py312/bin/python build_fixmatch_paper.py --config paper_inputs_complete/inputs.json --output paper_assets_complete
```

Les commandes d’évaluation à 100 % sont décrites dans Protocole et vérifications/fullbudget_100pct_crossdomain_2026-12-10/README.md.

Le fichier SHA256SUMS.txt à la racine vérifie les fichiers inclus.
