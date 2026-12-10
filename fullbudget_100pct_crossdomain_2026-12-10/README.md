# Évaluations inter-domaines des références supervisées à 100 % — 10 décembre 2026

Préparées, non lancées. Les 20 checkpoints ConvNeXt et les 20 checkpoints ResNet
existent. Le prévol a vérifié leurs SHA-256, leurs résumés, les pas Adam, les
splits figés et les images des validations/tests des quatre datasets.

Chaque modèle est chargé strictement, puis évalué avec le prétraitement de sa
campagne à 100 %, les 11 vues TTA et la probabilité de `infected` (classe 1).
Le seuil F1 zero-shot est calculé **uniquement sur la validation source** de ce
checkpoint. Les trois cibles ont chacune une validation et un test figés.
Chaque sortie conserve les IDs, labels, probabilités, empreintes du checkpoint,
du code et des splits, le seuil, l'identifiant et l'empreinte de la validation
source, ainsi que la configuration de prétraitement/TTA. Les sorties existantes
sont vérifiées puis sautées ; une divergence arrête le programme sans les écraser.

Par architecture : 20 validations source + 60 directions source → cible. Les
résultats à 100 % sont des références **supervisées seules** : il n'existe pas
de bras FixMatch–sham ni de famille Holm à ce budget. `--verify` calcule AUC,
AP et F1 zero-shot par direction, vérifie les 80 fichiers et produit le
manifeste `SHA256SUMS`.

Prévol seul, depuis `experiences` :

```bash
malaria-v1-training-py312/bin/python fullbudget_100pct_crossdomain_2026-12-10/evaluate_100.py --arch convnext --check
malaria-v1-training-py312/bin/python fullbudget_100pct_crossdomain_2026-12-10/evaluate_100.py --arch resnet --check
```

Lancement ultérieur, une architecture à la fois, en service détaché (depuis
`experiences`) :

```bash
systemd-run --user --unit=convnext-100-crossdomain --working-directory="$(pwd)/fullbudget_100pct_crossdomain_2026-12-10" /bin/bash -lc 'bash run_arch.sh convnext >> convnext.log 2>&1; s=$?; echo "$s" > convnext.exit; exit "$s"'
systemd-run --user --unit=resnet-100-crossdomain --working-directory="$(pwd)/fullbudget_100pct_crossdomain_2026-12-10" /bin/bash -lc 'bash run_arch.sh resnet >> resnet.log 2>&1; s=$?; echo "$s" > resnet.exit; exit "$s"'
```

Les dossiers `convnext/` et `resnet/` contiendront les sorties séparées. Les
checkpoints et la release v1.0.0 ne sont jamais modifiés.
