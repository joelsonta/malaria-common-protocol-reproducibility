# ResNet NIH, sampler pondéré commun — préparation du 4 décembre 2026

25 paires prévues : cinq seeds × budgets 1, 3, 5, 7, 10 %. Dossier distinct ; les anciens checkpoints et résultats ne sont pas modifiés. Le script recopie les quatre scripts d'entraînement ResNet déjà figés sur la deuxième machine et n'ajoute `nih` qu'à `WEIGHTED_SAMPLER_DATASETS` dans la copie de `train_baseline.py`. Les deux bras héritent de ce même sampler. Les CSV restent identiques aux splits restaurés, et les images sont reliées par junction. BF16, batchs, augmentations, 5+20 époques, Adam, scheduler et checkpoint suivent les scripts existants.

À exécuter plus tard, **après la fin du cross-domain en cours** :

```powershell
Expand-Archive -LiteralPath 'resnet18_nih_weighted_rerun_2026-12-04.zip' -DestinationPath .
& '.\resnet18_nih_weighted_rerun_2026-12-04\prepare_and_run.ps1'
```

Cette commande prépare et affiche les 50 bras sans entraînement. Après validation, lancer la seconde commande avec `-Execute` dans une fenêtre PowerShell externe. Un dossier de run partiel arrête le script ; il n'est pas écrasé. Les sorties seront sous `resnet18_nih_weighted_rerun_2026-12-04\workspaces`.
