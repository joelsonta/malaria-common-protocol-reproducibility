# ResNet-18 100 % supervisé — préparation du 4 décembre 2026

20 runs : quatre datasets × cinq seeds, un modèle supervisé par cellule. Aucun FixMatch ni sham. Aucun run compatible 100 % n'a été trouvé dans les campagnes sous protocole commun. Le script reprend les splits v1.0.0 et les images déjà présentes dans `resnet18_common_midbudgets_2026-11-29` sur la deuxième machine ; il n'inclut ni images ni poids.

Règle : train binaire complet, `label_tier ≤ 100`, sampler pondéré avec remise, batch 16 ; tête seule 5 époques puis dégel `[5,6,7]` 20 époques. BF16 sans scaler, focal loss, Adam 1e-3 puis 1e-4, WD 1e-4, cosine sur la phase 2. Sélection sur AUC de validation source sans TTA. Pas prévus : 5 × ceil(N/16), puis 20 × ceil(N/16), détaillés par seed dans le CSV. Ces pas diffèrent du budget 1–10 % fondé sur la taille du pool non annoté. Le sampler NIH diffère aussi des anciens runs ResNet NIH 1–10 %, à refaire pour une comparaison stricte.

Depuis `C:\Users\elvis\Desktop\joel sonta`, une fois le ZIP copié sur la deuxième machine :

```powershell
Expand-Archive -LiteralPath 'resnet18_100pct_supervised_2026-12-04.zip' -DestinationPath .
& '.\resnet18_100pct_supervised_2026-12-04\run_windows.ps1'
```

Ces commandes ne font que le prévol. **Après validation et après la fin du cross-domain en cours**, ajouter `-Execute` à la seconde commande, dans une fenêtre PowerShell externe. Aucun run n'est lancé par la copie ni le prévol. Le script refuse tout dossier de résultat existant.
