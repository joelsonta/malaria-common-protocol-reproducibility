# Analyse inter-domaines ResNet-18 3/5/7 %, figée avant évaluation

Même population, splits, prétraitement, TTA 11 vues et seuil zero-shot issu
uniquement de la validation source que l'évaluation ResNet 1/10 %. Les 120
checkpoints déjà entraînés sont utilisés sans nouvel entraînement. Chaque
sortie conserve les identifiants d'image et le SHA-256 du checkpoint.

Unité statistique : seed (cinq seeds). Par seed et budget, chaque direction
source→cible reçoit le même poids parmi les 12 directions. IC 95 % : moyenne
± 2,776 × écart-type des cinq seeds / √5. Famille confirmatoire séparée :
six tests t bilatéraux FixMatch−sham (ROC-AUC et AP à 3, 5 et 7 %), correction
de Holm à 0,05. F1 zero-shot, F1 recalibré et directions individuelles sont
exploratoires. L'absence de significativité n'établit pas l'absence d'effet.

Les runs ResNet dont NIH est la source utilisent encore un sampler différent
de ConvNeXt. L'analyse interne ResNet FixMatch−sham reste possible ; les
comparaisons entre architectures impliquant NIH sont suspendues jusqu'au
réentraînement convenu de ces runs ResNet.
