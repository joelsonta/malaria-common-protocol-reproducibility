# Article snapshot index — current main

Every active score, figure, table and statistical file in this snapshot was rebuilt from the five authorized `raw_predictions/` directories. ConvNeXt 3%/5%/7% predictions were re-evaluated on 2026-12-15 with `cudnn.benchmark=False`, using retained checkpoints and no training. The old `paper_inputs_legacy` scores and prior analysis folders have been removed from the active tree. The Git history and dated statistical plans are retained unchanged.

## Figures

| Figure | Output files | Values/source |
|---|---|---|
| 1. Protocol | `Figures/figure_1_protocol.pdf`, `.svg` | `Figures/figure_1_protocol_values.csv`; diagram only, black and white |
| 2. In-domain | `Figures/figure_2_in_domain.pdf`, `.svg` | `Figures/figure_2_in_domain_values.csv`; supervised 100% scores from `raw_predictions/supervised_100/` |
| 3. Transfer ROC-AUC | `Figures/figure_3_transfer_auc.pdf`, `.svg` | `Figures/figure_3_transfer_auc_values.csv`; all five budgets from the new seed-level analysis |
| 4. Transfer directions | `Figures/figure_4_transfer_directions.pdf`, `.svg` | `Figures/figure_4_transfer_directions_values.csv`; descriptive direction effects from new predictions |
| 5. Transfer F1 | `Figures/figure_5_transfer_f1.pdf`, `.svg` | `Figures/figure_5_transfer_f1_values.csv`; zero-shot and target-validation-recalibrated measures, descriptive |

The figure legends and cuDNN evaluation note are in `Figures/legendes.md`.

## Tables and detailed scores

- `Tableaux/table_1_splits.csv/.tex`: exact counts from the pinned v1.0.0 split files; per-seed detail in `supplement_splits_by_seed.csv/.tex`.
- `Tableaux/table_2_training.csv/.tex` and `supplement_adam_steps.csv/.tex`: dated training settings and 440 audited run-arm records. The table includes the 120 ConvNeXt 3/5/7 arms, rebuilt from the 60 pair-audit JSONs and checkpoint hashes cross-checked across the three target-direction metadata sidecars. Rebuild those added rows with `scripts/complete_adam_step_table.py`.
- `Tableaux/table_3_transfer_auc.csv/.tex`: primary 1%/10% transfer estimates; five-budget estimates are in the statistical supplements.
- `Tableaux/supplement_absolute_scores.csv/.tex`: all new per-direction metrics, including supervised 100% references.
- `Tableaux/supplement_transfer_global.csv/.tex`: all 32 preplanned tests, raw p-values, confidence intervals and Holm-adjusted values.
- `Tableaux/supplement_f1_effects.csv/.tex`: five-seed F1 effects and unadjusted intervals; zero-shot F1 at 1% is secondary/pre-specified, all other F1 summaries are descriptive or exploratory.
- `Tableaux/supplement_direction_effects.csv/.tex`: per-seed FixMatch−sham effects by direction.
- `Scores détaillés/transfer_scores_all_budgets.csv`: 1,200 new FixMatch/sham transfer cells with split and checkpoint metadata.
- `Scores détaillés/supervised_100_scores.csv`: 160 scored transfer and in-domain cells from 200 supervised archives; the other 40 are source-validation archives.

## Analysis and audit files

`Analyses statistiques/` contains `statistical_tests.csv`, all five-seed effects, direction-level effects, cross-architecture per-seed contrasts, the full `report.md`, the prediction/split validation record and the local checkpoint-hash audit. The executable rebuild scripts are in `scripts/`.

The dated protocols and split files under `Protocole et vérifications/` remain unmodified. Superseded dated cross-domain summaries have been removed; training audits remain. All current transfer evaluations use `cudnn.benchmark=False`. The exact ConvNeXt evaluator and its run summary are in `../../convnext_crossdomain_false_2026-12-12/`.

No historical FixMatch/sham in-domain score is included: its underlying image-level predictions are not in the authorized source set. The in-domain figure therefore shows the verified supervised 100% references only. The article snapshot's `SHA256SUMS.txt` covers every file in this folder.
