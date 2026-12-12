# Légendes des figures

1. Chaîne du protocole commun ; dessin en noir et blanc, sans résultat expérimental.
2. ROC-AUC en domaine pour les références supervisées à 100 %, recalculée depuis les 40 prédictions autorisées. Les anciennes sorties SSL en domaine sont exclues faute de fichier brut vérifiable.
3. Différences FixMatch − sham en ROC-AUC, moyennes égales sur les 12 directions par seed ; IC t à 95 % sur cinq seeds. Budgets intermédiaires selon leur famille Holm à six tests.
4. Différences ROC-AUC FixMatch − sham par direction, moyennées descriptivement sur les cinq seeds. La diagonale est vide.
5. Différences de F1 zero-shot et recalibré sur validation cible ; descriptif, hors familles confirmatoires.

Les panneaux ConvNeXt 3/5/7 proviennent de sorties dont `cudnn.benchmark=True`; toutes les sorties ResNet 3/5/7 et les sorties 1/10 utilisent `False`. Ce décalage est conservé et signalé, pas corrigé par une inférence nouvelle.
