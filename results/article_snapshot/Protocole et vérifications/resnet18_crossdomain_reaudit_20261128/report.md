# Réévaluation inter-domaines ResNet-18 — arrêt sur divergence

**Statut : arrêtée avant les 240 évaluations. Aucun entraînement lancé.** La release v1.0.0, les anciens NPZ et les checkpoints n'ont pas été modifiés.

## Contrôle pilote

- Checkpoint : seed 42, source IML, budget 1 %, FixMatch. Son SHA-256 a été vérifié contre le manifeste avant chargement.
- Première réévaluation cible IML→NIH : 10 865 lignes validation/test avec identifiant et chemin d'image ; écart maximal avec l'ancien NPZ : **0**. Ce pilote est préservé dans `pilot_first_pilot/`.
- Contrôle renforcé de la **validation source IML** avec le même checkpoint : 7 997 images. **12 probabilités** dépassent la tolérance absolue fixée à `1e-5` ; écart maximal `1.728534698486328e-5`.
- Seuil F1 source recalculé : `0.9990136623382568` ; seuil archivé : `0.9990137815475464` ; différence `−1.1920928955078125e-7`.

Le traitement s'est arrêté avant d'enregistrer une sortie de production. Le diagnostic brut est dans `failure.json`. Il n'existe donc ni nouveau tableau Holm ni vérification finale des 240 directions : les produire maintenant contredirait la règle d'arrêt demandée.

## Interprétation technique limitée

Les probabilités sont en `float32`. La tolérance `1e-5` était fixée avant le pilote pour couvrir les petites variations d'inférence CUDA ; elle n'a pas été élargie après le constat. Le script d'entraînement qui a généré `raw_scores_tta.npz` active `torch.backends.cudnn.benchmark = True`, tandis que l'ancien évaluateur inter-domaines et ce nouvel audit ne l'activent pas. Cela **pourrait** expliquer les faibles écarts numériques de la validation source ; ce n'est pas confirmé sans un essai contrôlé supplémentaire. Le modèle a été sauvegardé avant l'évaluation de validation source dans le code d'entraînement.

## Fichiers et limites de preuve

`audit.py` contient l'évaluation image par image et le vérificateur complet (identifiants uniques, chemins et labels figés, appariement FixMatch–sham par identifiant, comparaison aux anciens NPZ, métriques, IC et Holm). `run_external.sh` lance les cinq seeds dans une fenêtre externe. Le manifeste `SHA256SUMS` couvre les fichiers de ce dossier au moment de l'arrêt.

Les anciens NPZ ne portent pas d'identifiant d'image ; leur association à une image repose sur l'ordre documenté du chargeur et le CSV figé. Aucune sortie de production ni aucun résultat ancien n'a été remplacé.
