# Réévaluation ResNet-18 traçable, budgets 1 % et 10 %

Ce dossier prépare 240 évaluations inter-domaines. Il emploie les 80 checkpoints conservés, dont les 20 checkpoints NIH réentraînés avec le sampler pondéré. Les autres checkpoints proviennent de la campagne ResNet initiale sous protocole commun. Aucun entraînement n'est exécuté par les scripts de ce dossier.

Le script `crossdomain.py` reprend le modèle, le prétraitement, les 11 vues TTA et les splits de l'évaluateur ResNet déjà utilisé. Il impose `cudnn.benchmark=False`, comme l'évaluation ConvNeXt à 1 % et 10 %. Chaque nouveau NPZ contient les identifiants ordonnés, labels et probabilités de validation et de test, le seuil de validation source, le SHA-256 du checkpoint et du code, et la configuration du prétraitement. Les nouveaux scores sont sous `results/`. Un score existant n'est jamais écrasé. Les fichiers anciens restent dans leurs dossiers.

`compare.py` est conservé comme diagnostic historique. Il ne fait pas partie du pipeline de reproduction ni du lancement actuel. Les métriques publiées utilisent seulement les nouvelles prédictions identifiées par image.

Le prévol vérifie les 80 poids et leurs empreintes. Il n'exécute aucune inférence.

```bash
cd "/run/media/joel/New Volume/experiences/resnet18_traceable_1_10_2026-12-10"
../malaria-v1-training-py312/bin/python crossdomain.py --check
```

Lancement ultérieur en tâche détachée depuis `experiences` :

```bash
systemd-run --user --unit=resnet-traceable-1-10 --working-directory="$PWD/resnet18_traceable_1_10_2026-12-10" /bin/bash -c 'bash run_external.sh >> run.log 2>&1; s=$?; echo "$s" > run.exit; exit "$s"'
```

Après les 240 évaluations, `run_external.sh` crée automatiquement `ResNet-18 reevaluation traceable 1-10.zip`, vérifie son intégrité et y inclut les sorties et rapports avec un manifeste SHA-256. Le ZIP est également créé si la comparaison trouve des écarts supérieurs à `1e-5` ; le code de sortie du lanceur reste alors non nul. La mise à jour des analyses statistiques et du ZIP de l'article attend la lecture du rapport. Ce paquet ne remplace aucun résultat existant.
