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

Scores détaillés/paper_inputs_legacy/ contient les métriques par architecture, budget, seed, bras et dataset. Les fichiers *_in_domain.csv concernent le test source. Les fichiers *_transfer.csv concernent les directions source vers cible. Les bras FixMatch et sham sont des colonnes distinctes. Scores détaillés/100pct/ contient les références supervisées en transfert et en domaine, identifiées par architecture, seed, source et cible. Les budgets intermédiaires ResNet en domaine figurent dans resnet18_in_domain.csv. Leurs métriques détaillées de transfert figurent dans resnet18_transfer_3_5_7.csv. Les exports ConvNeXt aux mêmes budgets, produits sous l’extension du protocole datée du 2 décembre, figurent dans convnext_tiny_transfer_3_5_7.csv et Analyses statistiques/convnext_3_5_7/. Ils ne sont pas utilisés dans le contraste principal à 1 % et 10 %.

Analyses statistiques/contrast_auc_by_seed_and_tests.txt donne les cinq contrastes appariés par budget. Figures/figure_3_transfer_auc_values.csv donne aussi les effets moyens par seed et leurs intervalles. Tableaux/table_3_transfer_auc.csv contient les p brutes et les deux corrections Holm. Le plan daté prévoyait une famille secondaire de quatre tests sur ROC-AUC et AP. La correction limitée aux deux tests ROC-AUC est exploratoire.

## Vérifications et éléments incomplets

Protocole et vérifications/paper_inputs_consolidation_audit.json documente la consolidation stricte. Elle a vérifié image par image les scores NIH ResNet corrigés. Pour la comparaison principale à 1 % et 10 %, les 60 évaluations de transfert ResNet depuis NIH portent les identifiants d’image. Les 180 évaluations depuis IML, BBBC041 et PlasmoCount proviennent des anciens NPZ contrôlés par ordre et labels dans paper_inputs_legacy_consolidation_audit.json. Leur correspondance image par image reste incomplète. Le réglage cuDNN de l’évaluation NIH corrigée diffère de celui de ConvNeXt. Le contrôle des CSV confirme les calculs statistiques sans reproduire l’inférence image par image. Le fichier Tableaux/supplement_adam_steps.csv décrit les pas Adam prévus et observés. Les manifestes des checkpoints et des sorties à 100 % en domaine et en transfert sont inclus.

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
