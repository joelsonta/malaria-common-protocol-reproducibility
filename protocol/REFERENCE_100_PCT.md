# Préparation du budget 100 % — 2026-12-03

Contrôle en lecture seule des CSV figés v1.0.0, avec `label ∈ {0,1}` et les cinq seeds. Les effectifs et empreintes des splits sont dans `split_100pct_preflight.csv`.

À 100 %, `label_tier ≤ 100` absorbe tout le train binaire : `n_unlabeled = 0` dans les 20 cellules. Le protocole commun FixMatch–sham définit sa phase 2 par `20 × ceil(n_unlabeled / 32)` pas. Il donne donc zéro pas en phase 2, alors que le code exige un pool non labellisé et 5 + 20 époques. Une paire FixMatch–sham 100 % selon ce protocole est indéfinie.

Deux designs possibles, à figer avant les runs :

1. **Référence entièrement supervisée 100 %** : un modèle ConvNeXt-Tiny et un ResNet-18 par seed/dataset, 5 époques tête seule puis 20 époques réseau dégelé, batch 16, sampler pondéré sur les quatre datasets, BF16, Adam et cosine comme le protocole commun, sélection par AUC de validation source. Pas de branche FixMatch, pas de test FixMatch−sham à 100 %. Cela donne 40 runs, 20 par architecture. Les pas théoriques par cellule sont dans le CSV ; l'égalité d'optimiseur/augmentation/évaluation doit être contrôlée dans le code avant lancement.
2. **Effet FixMatch à 100 %** : nécessite une source additionnelle de données non labellisées ou une redéfinition des labels disponibles. C'est un nouveau protocole et ne serait plus directement comparable aux budgets 1–10 % actuels.

Le choix 1 est maintenant préparé dans `run_supervised_100.py`, sans exécution. Règle de mises à jour par cellule : phase 1 = `5 × ceil(N_train_binaire/16)` ; phase 2 = `20 × ceil(N_train_binaire/16)`. Les nombres précis par seed et dataset figurent dans le CSV. Cette règle garde 5 + 20 époques et batch 16, mais **ne donne pas le même budget de pas** que les runs 1–10 % : leur phase 2 est `20 × ceil(N_non_annoté/32)`. Les runs 100 % servent de référence supervisée et pas de test FixMatch−sham.

Contrôle d'existence : aucun `best_model.pt`/`run_summary.json` à 100 % sous protocole commun trouvé dans les dossiers des campagnes ConvNeXt et ResNet. Les résultats 100 % de la release indiquent un arrêt anticipé (`early_stop_patience=7`) et ne sont pas retenus. **Manquants : 20 ConvNeXt + 20 ResNet ; existants compatibles : 0.**

Après validation explicite, commandes locales depuis le dossier `experiences` :

```bash
malaria-v1-training-py312/bin/python fullbudget_100pct_preparation_2026-12-03/run_supervised_100.py --arch convnext --all
malaria-v1-training-py312/bin/python fullbudget_100pct_preparation_2026-12-03/run_supervised_100.py --arch resnet --all
```

Ces commandes sont des prévols sans entraînement. Pour lancer après validation, ajouter `--execute` à chacune, dans un terminal externe. Le script refuse de remplacer un dossier de run existant. Les images sont lues des workspaces ResNet déjà restaurés ; les splits viennent des CSV gzip figés v1.0.0. Le script utilise le sampler pondéré commun aux quatre datasets. Les runs ResNet NIH à 1–10 % utilisaient encore le sampler mélangé : cette divergence historique demeure pour une comparaison directe.
