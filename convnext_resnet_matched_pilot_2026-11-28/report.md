# Pilote ConvNeXt-Tiny sous protocole ResNet

Statut : **PASS**. Protocole figé SHA-256 `ff3d9b0c2c1d4ea2f735bea3252a0d2bb14dd289e08ff29675429457c2d73c34`. Deux runs uniquement.

| Bras | Pas Adam phase 1 | Pas Adam phase 2 | Meilleure époque | AUC test | AP test | F1 zero-shot test | Temps GPU CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixmatch | 75 | 14180 | 11 | 0.997672 | 0.851930 | 0.842593 | 0.78 h |
| sham | 75 | 14180 | 11 | 0.991389 | 0.805486 | 0.787611 | 0.37 h |

Différences FixMatch − sham : AUC +0.006283, AP +0.046444, F1 zero-shot +0.054982.
Temps GPU total (événements CUDA) : 1.15 h ; temps mural des deux runs : 1.15 h.
Toutes les pertes sont finies. Les pas Adam effectifs sont égaux dans les deux bras. Les identifiants et labels des 7 995 images de validation et 7 531 de test sont appariés.
Ce pilote n'est qu'une seed : aucun test Holm n'est calculable ici.
