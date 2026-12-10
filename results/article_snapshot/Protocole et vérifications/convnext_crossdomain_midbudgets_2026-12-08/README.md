# ConvNeXt-Tiny cross-domain 3/5/7 % — préparation du 8 décembre 2026

Adaptation du code d'évaluation ConvNeXt 1/10 % au dossier figé `convnext_common_midbudgets_2026-12-02`. Aucun entraînement. 60 paires, 120 checkpoints, 12 directions, 3 budgets, 5 seeds, 2 bras = 360 évaluations. Source/target split v1.0.0, filtre label 0/1, probabilité infected=1, 11 vues TTA et seuil F1 sur validation source. Chaque ligne des sorties CSV gzip porte l'identifiant d'image et SHA-256 du checkpoint. Les bras sont appariés par identifiant, indépendamment de l'ordre. Sorties séparées dans `results/` ; refus d'écraser un score invalide ou ancien.

Analyse : moyennes par seed des 12 directions, IC t à 95 %, six tests globaux AUC/AP aux budgets 3/5/7 % avec Holm ; F1 et directions exploratoires. Le protocole figé du 2 décembre 2026 et ses SHA-256 sont vérifiés.

Prévol effectué : **PASS 60 paires, 120 checkpoints, splits et seuils source**. Aucune évaluation lancée.

Audit du 8 décembre : une première copie du script 1/10 % avait gardé `cudnn.benchmark=False`, alors que l'évaluateur ResNet 3/5/7 % utilise `True`. Cette différence a été corrigée **avant tout score** ; le chargeur cible utilise aussi `num_workers=0` comme ResNet. Les anciens scores ConvNeXt 1/10 % ont été produits avec `False` et restent une différence d'exécution à déclarer lors de l'analyse inter-budgets. Aucun ancien résultat n'a été modifié.

Commande future, dans une fenêtre de terminal externe depuis ce dossier :

```bash
bash run_external.sh > run.log 2>&1; echo $? > run.exit
```

Le script reprend les scores déjà vérifiés, s'arrête sur toute divergence et lance l'analyse seulement après les 360 évaluations.
