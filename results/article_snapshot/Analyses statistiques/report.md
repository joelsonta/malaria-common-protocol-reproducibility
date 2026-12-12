# Rapport statistique consolidé — v1.2.0

Toutes les métriques sont recalculées depuis les archives d'images autorisées. Chaque seed contribue une moyenne à poids égal sur les 12 directions; `n=5`, test t bilatéral, IC 95 % de Student non ajusté. Holm est appliqué séparément selon les familles datées.

- Analyse principale par architecture : Holm m=5 (AUC 1 %, AP 1 %, AUC 10 %, AP 10 %, contraste AUC 1 % − 10 %).
- Comparaison principale : Holm m=4 (contrastes ConvNeXt − ResNet en AUC/AP à 1 % et 10 %).
- Extension par architecture : Holm m=6 (AUC/AP à 3 %, 5 %, 7 %).
- Comparaison interarchitectures complémentaire : Holm m=6 (contrastes ConvNeXt − ResNet en AUC/AP à 3 %, 5 %, 7 %).

F1 zero-shot à 1 % est secondaire préspécifié et donné sans correction de multiplicité; le F1 zero-shot aux autres budgets et le F1 recalibré sont descriptifs/exploratoires. Leurs effets, IC et p brutes sont dans `supplement_f1_effects.csv`, hors des familles Holm. Les valeurs et p ajustées des familles figées sont dans `supplement_statistical_tests.csv`; les cinq valeurs par seed figurent dans `supplement_seed_effects.csv` et `architecture_contrast_seed_effects.csv`. Les directions ne sont pas traitées comme répétitions indépendantes.

## Écart d'évaluation à signaler

Les nouvelles sorties ConvNeXt 3/5/7 ont `cudnn.benchmark=True`; les sorties ResNet 3/5/7 ont `False`. Les sorties des deux architectures à 1/10 ont `False`. Les prédictions, IDs, labels, splits et SHA des checkpoints concordent, mais l'option cuDNN intermédiaire n'est pas identique. Les six tests interarchitectures intermédiaires sont calculés selon le plan fixé et doivent être lus avec cette différence de protocole. Aucun résultat ancien n'a été utilisé pour la remplacer.

Les poids des checkpoints ne sont pas distribués. Les 400 poids locaux des runs SSL ont été comparés aux SHA-256 enregistrés; les archives supervisées à 100 % se recoupent par SHA de checkpoint entre validation source et évaluations, mais leurs fichiers de poids n'étaient pas disponibles pour une vérification locale indépendante. Les seuils source des archives SSL sont consignés avec leurs identifiants/hachages; les prédictions source-validation sous-jacentes ne font pas partie des 1 400 fichiers publiés, donc le seuil ne peut pas être recalculé depuis ce bundle seul.

Les sorties de transfert en domaine FixMatch/sham historiques ont été exclues : leurs fichiers bruts ne figurent pas dans les sources autorisées. La figure en domaine contient uniquement les références supervisées 100 % vérifiées.


| Famille | Contraste | Budget | Métrique | Effet moyen [IC 95 %] | p brute | p Holm |
|---|---|---:|---|---:|---:|---:|
| resnet18_primary_m5 | resnet18 | 1 | auc | +0.045110 [+0.030751, +0.059469] | 0.000951647 | 0.00475824 |
| resnet18_primary_m5 | resnet18 | 1 | ap | +0.080854 [+0.044474, +0.117235] | 0.00350256 | 0.0140102 |
| resnet18_primary_m5 | resnet18 | 10 | auc | +0.039804 [+0.015072, +0.064535] | 0.0110876 | 0.0332628 |
| resnet18_primary_m5 | resnet18 | 10 | ap | +0.037748 [-0.024582, +0.100079] | 0.167968 | 0.335935 |
| resnet18_primary_m5 | resnet18 | 1_minus_10 | auc | +0.005306 [-0.024075, +0.034688] | 0.64241 | 0.64241 |
| resnet18_midbudget_m6 | resnet18 | 3 | auc | +0.024433 [+0.002073, +0.046792] | 0.0386321 | 0.154528 |
| resnet18_midbudget_m6 | resnet18 | 3 | ap | +0.043122 [-0.014052, +0.100295] | 0.104351 | 0.313054 |
| resnet18_midbudget_m6 | resnet18 | 5 | auc | +0.034691 [+0.016645, +0.052737] | 0.00593552 | 0.0296776 |
| resnet18_midbudget_m6 | resnet18 | 5 | ap | +0.015547 [-0.027440, +0.058534] | 0.37212 | 0.37212 |
| resnet18_midbudget_m6 | resnet18 | 7 | auc | +0.038109 [+0.024592, +0.051626] | 0.00143813 | 0.00862876 |
| resnet18_midbudget_m6 | resnet18 | 7 | ap | +0.024934 [-0.011029, +0.060897] | 0.126549 | 0.313054 |
| convnext_tiny_primary_m5 | convnext_tiny | 1 | auc | -0.002920 [-0.017575, +0.011735] | 0.609619 | 1 |
| convnext_tiny_primary_m5 | convnext_tiny | 1 | ap | +0.003958 [-0.037411, +0.045328] | 0.803629 | 1 |
| convnext_tiny_primary_m5 | convnext_tiny | 10 | auc | +0.005021 [-0.005715, +0.015757] | 0.263924 | 1 |
| convnext_tiny_primary_m5 | convnext_tiny | 10 | ap | +0.013490 [-0.024073, +0.051053] | 0.375147 | 1 |
| convnext_tiny_primary_m5 | convnext_tiny | 1_minus_10 | auc | -0.007941 [-0.028213, +0.012331] | 0.337941 | 1 |
| convnext_tiny_midbudget_m6 | convnext_tiny | 3 | auc | -0.007466 [-0.021844, +0.006913] | 0.222865 | 1 |
| convnext_tiny_midbudget_m6 | convnext_tiny | 3 | ap | -0.037329 [-0.085354, +0.010696] | 0.0970994 | 0.582596 |
| convnext_tiny_midbudget_m6 | convnext_tiny | 5 | auc | -0.000671 [-0.013577, +0.012236] | 0.892277 | 1 |
| convnext_tiny_midbudget_m6 | convnext_tiny | 5 | ap | -0.008944 [-0.044244, +0.026357] | 0.520562 | 1 |
| convnext_tiny_midbudget_m6 | convnext_tiny | 7 | auc | +0.002166 [-0.005905, +0.010238] | 0.497576 | 1 |
| convnext_tiny_midbudget_m6 | convnext_tiny | 7 | ap | -0.012938 [-0.046653, +0.020777] | 0.346705 | 1 |
| architecture_primary_m4 | convnext_tiny_minus_resnet18 | 1 | auc | -0.048030 [-0.066786, -0.029274] | 0.00206776 | 0.00827106 |
| architecture_primary_m4 | convnext_tiny_minus_resnet18 | 1 | ap | -0.076896 [-0.145286, -0.008506] | 0.0354662 | 0.103123 |
| architecture_primary_m4 | convnext_tiny_minus_resnet18 | 10 | auc | -0.034783 [-0.065400, -0.004166] | 0.0343744 | 0.103123 |
| architecture_primary_m4 | convnext_tiny_minus_resnet18 | 10 | ap | -0.024259 [-0.111589, +0.063071] | 0.483594 | 0.483594 |
| architecture_midbudget_m6 | convnext_tiny_minus_resnet18 | 3 | auc | -0.031898 [-0.054940, -0.008856] | 0.0184036 | 0.06718 |
| architecture_midbudget_m6 | convnext_tiny_minus_resnet18 | 3 | ap | -0.080450 [-0.121654, -0.039247] | 0.00561303 | 0.0280652 |
| architecture_midbudget_m6 | convnext_tiny_minus_resnet18 | 5 | auc | -0.035362 [-0.060207, -0.010516] | 0.016795 | 0.06718 |
| architecture_midbudget_m6 | convnext_tiny_minus_resnet18 | 5 | ap | -0.024491 [-0.068442, +0.019460] | 0.196743 | 0.247008 |
| architecture_midbudget_m6 | convnext_tiny_minus_resnet18 | 7 | auc | -0.035942 [-0.048979, -0.022906] | 0.00156517 | 0.00939101 |
| architecture_midbudget_m6 | convnext_tiny_minus_resnet18 | 7 | ap | -0.037872 [-0.091901, +0.016158] | 0.123504 | 0.247008 |
