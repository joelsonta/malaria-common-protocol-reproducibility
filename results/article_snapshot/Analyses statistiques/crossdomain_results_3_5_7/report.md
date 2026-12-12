# ResNet-18 FixMatch − sham: transfert inter-domaines 3/5/7 %

Calculé exclusivement depuis les 360 NPZ de cette réévaluation (aucune prédiction antérieure).
Unité statistique: cinq seeds; par seed, poids égal pour les 12 directions.
IC 95 % non ajustés: Student t, df=4. Famille confirmatoire Holm: six tests bilatéraux, AUC et AP × trois budgets.
F1 zero-shot et F1 recalibré sont exploratoires; recalibrage cible déterminé uniquement sur la validation cible.
Les sorties et checkpoints sont identifiés par SHA-256; FixMatch/sham appariés par ID d’image.
Les sources NIH utilisent les 30 checkpoints corrigés avec sampler pondéré; cudnn.benchmark=False pour les 360 évaluations.

| Budget | Mesure | Effet moyen [IC 95 %] | p brute | p Holm |
|---:|---|---:|---:|---:|
| 3 % | auc | +0.0244 [+0.0021; +0.0468] | 0.038632 | 0.15453 |
| 3 % | ap | +0.0431 [-0.0140; +0.1003] | 0.10435 | 0.31305 |
| 3 % | f1_zeroshot | -0.0093 [-0.0899; +0.0713] | 0.76519 | hors famille |
| 3 % | f1_recal | +0.0314 [-0.0104; +0.0732] | 0.10521 | hors famille |
| 5 % | auc | +0.0347 [+0.0166; +0.0527] | 0.0059355 | 0.029678 |
| 5 % | ap | +0.0155 [-0.0274; +0.0585] | 0.37212 | 0.37212 |
| 5 % | f1_zeroshot | +0.0308 [-0.0355; +0.0971] | 0.26662 | hors famille |
| 5 % | f1_recal | +0.0211 [-0.0169; +0.0592] | 0.19807 | hors famille |
| 7 % | auc | +0.0381 [+0.0246; +0.0516] | 0.0014381 | 0.0086288 |
| 7 % | ap | +0.0249 [-0.0110; +0.0609] | 0.12655 | 0.31305 |
| 7 % | f1_zeroshot | +0.0233 [-0.0420; +0.0885] | 0.37811 | hors famille |
| 7 % | f1_recal | +0.0330 [-0.0087; +0.0747] | 0.093086 | hors famille |
