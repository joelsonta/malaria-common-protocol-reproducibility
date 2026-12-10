# ResNet-18 FixMatch − sham : évaluation inter-domaines

Évaluation terminée : 80 checkpoints, 12 directions, 2 budgets, 5 seeds, 2 bras.
Aucune donnée manquante. Scores et comparaisons appariés sur les mêmes splits cibles.

## Protocole et limites

Même prétraitement 224 px, TTA 11 vues, seuil F1max sur validation source, AUC/AP/F1 zero-shot/F1 recalibré sur validation cible que l'analyse ConvNeXt v1.0.0.
IC95% t sur n=5 seeds (moyenne ± 2,776 s/√5). Famille Holm de cinq tests : AUC/AP à 1% et 10%, plus contraste AUC 1%-10%. F1 zero-shot à 1% est secondaire ; F1 recalibré et résultats par direction sont exploratoires.
L'entraînement ResNet diffère aussi du ConvNeXt : bfloat16, 20 époques fixes et architecture différente. Une différence entre estimations n'isole pas l'effet de l'architecture.
Les NPZ ne stockent pas les noms d'image ; les CSV figés, l'ordre du chargeur et les labels ordonnés vérifiés établissent l'appariement des jeux de test.

## Global : ResNet contre ConvNeXt

Δ = FixMatch − sham. Les colonnes donnent la moyenne [IC95%].

| Budget | Mesure | ResNet-18 | p Holm ResNet | ConvNeXt-Tiny |
| --- | --- | ---: | ---: | ---: |
| 1% | auc | +0.0532 [+0.0419 ; +0.0645] | 0.0010 | -0.0070 [-0.0171 ; +0.0032] |
| 1% | ap | +0.0872 [+0.0419 ; +0.1326] | 0.0178 | -0.0172 [-0.0495 ; +0.0152] |
| 1% | f1_zeroshot | +0.0184 [+0.0053 ; +0.0315] | hors famille | -0.0645 [-0.0775 ; -0.0516] |
| 1% | f1_recal | +0.0680 [+0.0364 ; +0.0996] | hors famille | -0.0042 [-0.0267 ; +0.0183] |
| 10% | auc | +0.0424 [+0.0318 ; +0.0531] | 0.0015 | +0.0048 [-0.0043 ; +0.0140] |
| 10% | ap | +0.0469 [-0.0047 ; +0.0986] | 0.0652 | +0.0138 [-0.0074 ; +0.0349] |
| 10% | f1_zeroshot | +0.0749 [+0.0168 ; +0.1331] | hors famille | -0.0193 [-0.0684 ; +0.0298] |
| 10% | f1_recal | +0.0453 [+0.0083 ; +0.0823] | hors famille | +0.0017 [-0.0173 ; +0.0207] |

Le contraste AUC (effet 1% − effet 10%) figure dans `global_resnet.csv` et `architecture_global_comparison.csv`.

## Par direction : moyennes des cinq seeds

Chaque cellule est **ResNet / ConvNeXt**. Les IC95% par direction sont dans `architecture_direction_comparison.csv`.

| Source → cible | Budget | Δ AUC | Δ AP | Δ F1 zero-shot | Δ F1 recalibré |
| --- | ---: | ---: | ---: | ---: | ---: |
| iml→nih | 1% | +0.0795 / +0.0183 | +0.0803 / +0.0101 | -0.0748 / -0.2137 | +0.0721 / +0.0246 |
| iml→bbbc041 | 1% | +0.1787 / -0.0146 | +0.3706 / -0.0271 | +0.3110 / -0.0955 | +0.3259 / -0.0265 |
| iml→plasmocount | 1% | +0.0695 / +0.0256 | +0.2280 / +0.0499 | -0.0605 / +0.0081 | +0.1950 / +0.0608 |
| nih→iml | 1% | -0.0355 / -0.0437 | -0.0654 / -0.0660 | +0.0065 / -0.0061 | -0.0669 / -0.0459 |
| nih→bbbc041 | 1% | +0.0358 / -0.0704 | -0.0343 / -0.1036 | +0.1675 / -0.1039 | -0.0017 / -0.0980 |
| nih→plasmocount | 1% | -0.0072 / -0.0094 | -0.1071 / -0.0386 | -0.0326 / -0.0621 | -0.0862 / -0.0322 |
| bbbc041→iml | 1% | +0.0012 / +0.0073 | +0.1841 / +0.0803 | +0.0665 / +0.1034 | +0.0561 / +0.1011 |
| bbbc041→nih | 1% | +0.0870 / +0.0036 | +0.1029 / +0.0015 | -0.3439 / -0.2221 | +0.0932 / -0.0009 |
| bbbc041→plasmocount | 1% | +0.0194 / +0.0042 | +0.0300 / +0.0143 | +0.0100 / +0.0411 | -0.0218 / +0.0355 |
| plasmocount→iml | 1% | +0.0837 / -0.0105 | +0.2528 / -0.1848 | +0.2224 / -0.2404 | +0.2131 / -0.1407 |
| plasmocount→nih | 1% | +0.1161 / -0.0030 | +0.0993 / -0.0025 | +0.0064 / -0.0422 | +0.1399 / -0.0053 |
| plasmocount→bbbc041 | 1% | +0.0105 / +0.0092 | -0.0945 / +0.0605 | -0.0575 / +0.0587 | -0.1028 / +0.0772 |
| iml→nih | 10% | +0.0819 / +0.0130 | +0.0833 / +0.0119 | +0.0620 / -0.0440 | +0.0776 / +0.0133 |
| iml→bbbc041 | 10% | +0.1307 / +0.0078 | +0.2778 / -0.0138 | +0.2146 / +0.0158 | +0.2079 / -0.0277 |
| iml→plasmocount | 10% | +0.0229 / +0.0076 | +0.0687 / +0.0424 | +0.1425 / +0.0512 | +0.0420 / +0.0455 |
| nih→iml | 10% | +0.0354 / +0.0357 | +0.0331 / +0.1080 | +0.0545 / +0.0502 | +0.0423 / +0.0628 |
| nih→bbbc041 | 10% | +0.0411 / -0.0077 | +0.1357 / +0.0368 | +0.0109 / -0.0014 | +0.1270 / +0.0183 |
| nih→plasmocount | 10% | -0.0066 / +0.0012 | -0.0604 / +0.0399 | -0.0769 / -0.0397 | -0.0277 / +0.0143 |
| bbbc041→iml | 10% | +0.0003 / +0.0065 | -0.0477 / +0.0288 | +0.0928 / +0.0681 | -0.0514 / +0.0097 |
| bbbc041→nih | 10% | +0.1012 / +0.0077 | +0.0862 / +0.0066 | +0.0529 / -0.1715 | +0.1305 / +0.0143 |
| bbbc041→plasmocount | 10% | -0.0050 / -0.0054 | -0.0508 / -0.0304 | -0.0798 / -0.0096 | -0.0945 / -0.0436 |
| plasmocount→iml | 10% | +0.0077 / -0.0020 | -0.0578 / -0.0365 | +0.0173 / -0.1001 | -0.0272 / -0.0545 |
| plasmocount→nih | 10% | +0.0985 / -0.0045 | +0.0826 / -0.0035 | +0.2043 / -0.0266 | +0.1107 / -0.0110 |
| plasmocount→bbbc041 | 10% | +0.0008 / -0.0018 | +0.0126 / -0.0250 | +0.2041 / -0.0236 | +0.0060 / -0.0209 |

Aucun résultat par direction n'est corrigé pour multiplicité. Une absence de significativité ne prouve pas un effet nul.
