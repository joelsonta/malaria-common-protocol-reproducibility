# ResNet-18 FixMatch versus sham — étude dérivée de la release v1.0.0

**Statut : pilote bfloat16 et campagne planifiés. Les anciens essais float16
avec pas manquants sont conservés sous des noms `*_amp` et exclus.** Ce dossier
est indépendant du dépôt figé `malaria_ssl_budget_matched_reproducibility-v1.0.0`
(commit `0e3a83d0fa5db71fec55933c7032604a57b26812`). Les cinq workspaces
contiennent des copies du code de chaque seed, les CSV exacts décompressés de
la release et des liens vers les patches restaurés. `run.py` recalcule le
SHA-256 de chaque CSV de split avant tout run.

## Protocole

- 4 datasets × 5 seeds (`7, 42, 123, 314, 2024`) × 2 budgets (`1, 10` %) ×
  2 bras = **80 runs**, organisés en 40 paires.
- Lignes admissibles : `label` 0 ou 1 uniquement. Train labellisé :
  `split=train` et `label_tier <= budget` ; train non labellisé :
  `split=train` et `label_tier > budget` ; validation et test entiers.
- Protocole copié de `train_v2b_fixmatch.py` et `train_v2b_sham.py` : Focal
  γ=2, batch labellisé 16, batch non labellisé 32, seuil pseudo-label 0,95,
  RandAugment(2, 9), rampe λ sur 10 époques, Adam, 5 époques de tête seule
  à 1e-3 puis 20 époques à 1e-4 avec scheduler cosinus. Le bras sham a λ=0
  et ne calcule aucun terme non supervisé ; il effectue le même nombre de pas
  d'optimiseur. Le meilleur état est choisi sur l'AUC de validation comme
  dans le code figé ; seuil F1max calibré sur la validation, puis test TTA.
- **Adaptations nécessaires** : ImageNet `ResNet18_Weights.IMAGENET1K_V1`
  remplace les poids ConvNeXt-Tiny ; `fc` devient une tête 512→512→2 avec
  GELU et dropout 0,3 ; phase 1 gèle le backbone ; phase 2 libère `layer3`,
  `layer4` et `fc`, correspondant aux derniers blocs du ConvNeXt ; Grad-CAM
  vise `layer4[-1]`. L'arrêt anticipé est désactivé dans les deux bras pour
  imposer 20 époques complètes. Les deux bras utilisent CUDA bfloat16 sans
  `GradScaler` : le float16 de la release a sauté plusieurs pas Adam lors du
  pilote, ce qui rompait l'égalité. Les copies enregistrent les vrais pas Adam
  et `run.py` vérifie leur égalité avec le budget prévu. Il s'agit d'une
  **nouvelle expérience de sensibilité à l'architecture**, pas d'une
  reproduction numérique des scores ConvNeXt publiés.

Le fichier ImageNet officiel `resnet18-f37072fd.pth` est conservé sous
`cache/hub/checkpoints/` (SHA-256
`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`).
Il est vérifié avant `--execute`. L'environnement existant utilise
PyTorch `2.5.1+cu121` et torchvision `0.20.1+cu121` ; le GPU détecté est
une RTX 4060 Laptop 8 Go.

## Commandes prévues

Depuis `experiences` :

```bash
cd resnet18_fixmatch_sham_v1.0.0
PY="../malaria-v1-training-py312/bin/python"

# Prévol sans entraînement : CSV, labels, fichiers image et pas prévus
"$PY" run.py --seed 42 --dataset iml --budget 1

# Premier couple : lance FixMatch puis sham, et vérifie les pas réalisés
"$PY" run.py --seed 42 --dataset iml --budget 1 --execute

# Seulement après validation du premier couple : 40 paires, soit 80 runs
"$PY" run.py --all --execute
```

`prepare.py` permet de recréer des workspaces manquants. Ne pas relancer les
scripts figés directement : `run.py` impose le prévol, l'exécution séquentielle
des deux bras et la vérification de leurs pas. Les sorties sont écrites sous
`workspaces/seed*/training/runs_v2b_fixmatch/` et
`workspaces/seed*/training/runs_sham_fixmatch/` ; elles ne
remplacent aucun résultat de la release.

### Contrôles du premier couple IML/seed 42/1 %

Le prévol doit indiquer 229 patches labellisés, 22 673 non labellisés,
7 995 de validation, 7 531 de test et 21 exclus. Le budget par bras est de
75 pas en phase 1 (`5 × ceil(229/16)`) et 14 180 en phase 2
(`20 × ceil(22 673/32)`), soit 14 255 pas. Vérifier pendant l'essai la
mémoire GPU (<8 Go), l'absence d'images manquantes, les pertes finies et le
taux de pseudo-labels retenus. Après l'essai, vérifier les deux résumés,
25 lignes d'historique par bras, 75+14 180 pas Adam réels par bras, les
effectifs des scores val/test et la durée mesurée avant de lancer `--all`.

## Ressources estimées

La release rapporte 36,0 heures pour 40 runs FixMatch ConvNeXt et 17,2 heures
pour 40 sham sur son matériel, avec arrêt anticipé possible. Sur la RTX 4060
Laptop, le premier couple ResNet-18 en float16 a pris 13,6 + 7,1 minutes,
mais a été écarté car des pas Adam ont été sautés. En extrapolant les effectifs
des quatre datasets, **prévoir provisoirement 20–40 heures GPU pour les 80
runs** ; affiner avec la durée du pilote corrigé en bfloat16. Un seul
checkpoint ResNet-18 vaut environ 46 Mo ; 80 checkpoints demanderaient
environ 3,7 Go. Prévoir **5–7 Go supplémentaires**, ou **10 Go libres de
marge**, pour les scores, courbes, Grad-CAM, journaux et le cache. Les images
existantes occupent environ 1,4 Go et sont liées, sans copie. L'espace libre
actuel du volume est d'environ 150 Go.
