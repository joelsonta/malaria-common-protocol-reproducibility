# ConvNeXt-Tiny FixMatch − sham : protocole commun ResNet

60 paires vérifiées ; 360 évaluations inter-domaines, 12 directions, 3 budgets, 5 seeds, 2 bras.
Splits, identifiants cibles, seuils source et SHA-256 des checkpoints revérifiés.
Les six tests Holm et les IC suivent l’extension figée du 2 décembre 2026.

| Budget | Mesure | Effet moyen [IC 95 %] | p Holm |
| --- | --- | ---: | ---: |
| 3 | auc | -0.007466 [-0.021842 ; +0.006911] | 1 |
| 3 | ap | -0.037329 [-0.085346 ; +0.010689] | 0.582596 |
| 3 | f1_zeroshot | -0.061946 [-0.091143 ; -0.032750] | hors famille |
| 3 | f1_recal | -0.029161 [-0.075983 ; +0.017661] | hors famille |
| 5 | auc | -0.000671 [-0.013575 ; +0.012234] | 1 |
| 5 | ap | -0.008944 [-0.044239 ; +0.026351] | 1 |
| 5 | f1_zeroshot | -0.052238 [-0.092469 ; -0.012007] | hors famille |
| 5 | f1_recal | -0.009418 [-0.043064 ; +0.024227] | hors famille |
| 7 | auc | +0.002166 [-0.005904 ; +0.010237] | 1 |
| 7 | ap | -0.012938 [-0.046647 ; +0.020771] | 1 |
| 7 | f1_zeroshot | -0.029391 [-0.086796 ; +0.028014] | hors famille |
| 7 | f1_recal | -0.008541 [-0.023104 ; +0.006022] | hors famille |

Résultats par direction : `direction_effects.csv`. Une absence de significativité ne démontre pas un effet nul.
