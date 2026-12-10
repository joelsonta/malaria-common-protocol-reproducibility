# ConvNeXt-Tiny FixMatch − sham : protocole commun ResNet

40 paires vérifiées ; 240 évaluations inter-domaines, 12 directions, 2 budgets, 5 seeds, 2 bras.
Splits, identifiants cibles, seuils source et SHA-256 des checkpoints revérifiés.
Les cinq tests Holm et les IC suivent le protocole daté du 28 novembre 2026.

| Budget | Mesure | Effet moyen [IC 95 %] | p Holm |
| --- | --- | ---: | ---: |
| 1 | auc | -0.002920 [-0.017573 ; +0.011733] | 1 |
| 1 | ap | +0.003958 [-0.037404 ; +0.045321] | 1 |
| 1 | f1_zeroshot | -0.025024 [-0.050517 ; +0.000468] | hors famille |
| 1 | f1_recal | -0.004168 [-0.034488 ; +0.026152] | hors famille |
| 10 | auc | +0.005021 [-0.005713 ; +0.015755] | 1 |
| 10 | ap | +0.013490 [-0.024067 ; +0.051047] | 1 |
| 10 | f1_zeroshot | -0.009263 [-0.078843 ; +0.060317] | hors famille |
| 10 | f1_recal | +0.012179 [-0.021817 ; +0.046175] | hors famille |
| 1-minus-10 | auc | -0.007941 [-0.028209 ; +0.012328] | 1 |

Résultats par direction : `direction_effects.csv`. Une absence de significativité ne démontre pas un effet nul.
