# Extension figée du protocole commun — 2026-12-02

Cette extension, définie avant tout nouveau résultat ConvNeXt, applique sans
changement les règles d'entraînement et d'évaluation du protocole commun
`convnext_resnet_matched_pilot_2026-11-28/PROTOCOL_2026-11-28.md`
(SHA-256 `ff3d9b0c2c1d4ea2f735bea3252a0d2bb14dd289e08ff29675429457c2d73c34`).
Seuls les budgets autorisés deviennent 3 %, 5 % et 7 %. Le code d'entraînement
est une copie de `convnext_resnet_matched_campaign_2026-11-28/campaign_worker.py`;
sa seule adaptation fonctionnelle est l'ensemble des budgets et le calcul des
effectifs attendus directement depuis les CSV figés v1.0.0, les résumés ResNet
de ces budgets étant encore sur l'autre PC. Aucun hyperparamètre, image,
split, augmentation, règle de checkpoint ou métrique n'est modifié.

Population : IML, NIH, BBBC041, PlasmoCount ; seeds 42, 2024, 123, 314, 7 ;
`label ∈ {0,1}`, `label_tier ≤ budget` pour L, le reste de train binaire pour U.
Chaque cellule contient FixMatch et sham, même initialisation, 5 + 20 époques
fixes, BF16 sans GradScaler, mêmes pas Adam effectivement vérifiés, sélection
sur la meilleure ROC-AUC de validation source sans TTA. Les identifiants,
labels et empreintes des prédictions val/test sont vérifiés après chaque paire.

Avant toute analyse des nouveaux résultats : unité = seed (n=5), moyenne
égale des 12 directions par seed, IC95 % t = moyenne ± 2,776 s/√5. Famille
primaire séparée : six tests bilatéraux FixMatch−sham (ROC-AUC et AP à chacun
des budgets 3/5/7 %), correction de Holm à 0,05. Famille secondaire séparée :
six interactions d'architecture `(ConvNeXt FixMatch−sham) − (ResNet FixMatch−sham)`
sur ROC-AUC et AP aux mêmes budgets, Holm à 0,05. F1 et directions individuelles
sont exploratoires ; absence de significativité n'est pas preuve d'effet nul.
