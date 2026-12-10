# ResNet-18 FixMatch − sham : transfert inter-domaines 3/5/7 %

360/360 évaluations, 180 cellules appariées, cinq seeds, 12 directions, aucune donnée manquante.
Seuil zero-shot défini sur la validation source ; TTA 11 vues ; positif = infected (1).

| Budget | Mesure | Différence [IC95 %] | p Holm |
| --- | --- | ---: | ---: |
| 3 % | auc | +0.0240 [+0.0092 ; +0.0387] | 0.04305 |
| 3 % | ap | +0.0324 [-0.0271 ; +0.0919] | 0.4108 |
| 3 % | f1_zeroshot | -0.0144 [-0.1065 ; +0.0778] | hors famille |
| 3 % | f1_recal | +0.0259 [-0.0022 ; +0.0540] | hors famille |
| 5 % | auc | +0.0433 [+0.0212 ; +0.0653] | 0.02772 |
| 5 % | ap | +0.0500 [-0.0138 ; +0.1137] | 0.286 |
| 5 % | f1_zeroshot | +0.0448 [-0.0135 ; +0.1032] | hors famille |
| 5 % | f1_recal | +0.0445 [-0.0113 ; +0.1003] | hors famille |
| 7 % | auc | +0.0383 [+0.0266 ; +0.0501] | 0.004881 |
| 7 % | ap | +0.0150 [-0.0202 ; +0.0502] | 0.4108 |
| 7 % | f1_zeroshot | +0.0148 [-0.0388 ; +0.0683] | hors famille |
| 7 % | f1_recal | +0.0207 [-0.0088 ; +0.0503] | hors famille |

Les effets par direction sont exploratoires. Les runs ResNet NIH utilisent encore un sampler différent de ConvNeXt ; comparaison d'architecture NIH suspendue.
