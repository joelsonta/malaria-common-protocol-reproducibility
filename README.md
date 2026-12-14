# Malaria cell classification: common-protocol reproducibility

This repository contains the image-level predictions and reproducible analyses for ResNet-18 and ConvNeXt-Tiny. The original v1.0.0 study release is pinned as a Git submodule for split and protocol provenance; its FP16/early-stopping results are excluded from all current analyses.

**Current branch:** `main`, with a post-v1.2.0 ConvNeXt re-evaluation update. The `v1.2.0` tag remains the immutable release snapshot; the current branch replaces the retained ConvNeXt 3%/5%/7% predictions with a validated `cudnn.benchmark=False` evaluation. Consolidated transfer results cover 1%, 3%, 5%, 7% and 10%. No training or model inference is needed to rebuild the statistics and article assets from the published predictions.

## Study design

- Datasets: IML, NIH, BBBC041 and PlasmoCount; seeds 42, 2024, 123, 314 and 7.
- Labels are filtered to `{0,1}`; infected is the positive class. Evaluation uses the frozen release splits and 12 directed source-to-target transfers.
- Each semi-supervised cell has FixMatch and sham arms. The statistical unit is seed; the 12 directions have equal weight within each seed.
- The dated plans define separate Holm families for the 1%/10% primary comparisons and for the 3%/5%/7% extension. See `protocol/` and `results/consolidated_v1_2/statistical_report.md`.
- Zero-shot F1 at 1% is secondary and pre-specified, without multiplicity adjustment; other F1 summaries are descriptive/exploratory and are kept outside the frozen Holm families.

## Authorized prediction sources

| Directory | Predictions | Format |
|---|---:|---|
| `raw_predictions/resnet18_1_10_false/` | 240 | NPZ |
| `raw_predictions/resnet18_3_5_7_false/` | 360 | NPZ |
| `raw_predictions/convnext_1_10/` | 240 | compressed CSV plus JSON sidecars |
| `raw_predictions/convnext_3_5_7/` | 360 | compressed CSV plus JSON sidecars |
| `raw_predictions/supervised_100/` | 200 | NPZ |
| **Total** | **1,400** | |

Internal SHA-256 manifests cover every file in each source directory. The root `SHA256SUMS.txt` covers all tracked files. The supervised source-validation archives are needed to validate the 100% thresholds; the remaining 160 supervised archives provide transfer and in-domain test scores.

## Evaluation configuration

All four retained SSL transfer groups (two architectures × primary/intermediate budget groups) use `cudnn.benchmark=False`. The supervised 100% references retain their recorded evaluation setting. The 360 ConvNeXt 3%/5%/7% predictions were re-evaluated on 2026-12-15 from the retained checkpoints; no training was run. The re-evaluation retained the 11-view TTA, source-validation thresholds, frozen target IDs and labels, and the dated statistical plan. Its run code and summary are archived in `convnext_crossdomain_false_2026-12-12/`; the 360 authoritative predictions remain in `raw_predictions/convnext_3_5_7/`.

The image-level validation probabilities used to select each SSL source threshold are not part of the 1,400 published prediction files. Their validation identifiers and hashes are retained in metadata, and thresholds are consistent across the three target directions for a checkpoint; the underlying source-validation threshold calculation cannot be independently reconstructed from this bundle alone. Checkpoint weights are not distributed. The 400 local SSL checkpoints were matched to their recorded SHA-256 hashes; supervised 100% archive checkpoint IDs match their source-validation archives, while those weight files were unavailable for a separate local file-hash check.

Historical FixMatch/sham in-domain CSVs are excluded because their raw prediction files are not among the authorized sources. Figure 2 therefore shows only verified supervised 100% in-domain references.

## Rebuild

From the repository root, install the pinned analysis dependencies and run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r environment/requirements-analysis.txt
.venv/bin/python scripts/verify_bundle.py
.venv/bin/python scripts/consolidate_authorized_outputs.py --verify-only
.venv/bin/python scripts/consolidate_authorized_outputs.py --output results/consolidated_v1_2
.venv/bin/python scripts/export_consolidated_inputs.py
.venv/bin/python scripts/build_consolidated_paper.py --config inputs/inputs.json --output results/consolidated_v1_2/paper_assets
```

The first command verifies files, metadata, image IDs, labels, split hashes, paired arms, architecture keys and statistical-family sizes. The final command writes figures as PDF/SVG and tables as CSV/LaTeX. The CI workflow rebuilds and compares the consolidated CSV values.

## Repository map

| Path | Contents |
|---|---|
| `protocol/` | Dated protocols and statistical analysis plans; retained unchanged |
| `raw_predictions/` | The 1,400 authorized prediction archives and their manifests |
| `inputs/` | Five-budget paired scores and per-run provenance metadata generated from those archives |
| `results/consolidated_v1_2/` | Recomputed score tables, per-seed effects, Holm tests, validation report and generated figure/table assets for current `main` |
| `results/article_snapshot/` | Article-facing figures, tables, detailed scores and training audits |
| `scripts/` | Validation, consolidation, input export, figure/table generation and bundle verification |
| `scripts/historical/` | Superseded one-budget ResNet export helpers, retained for provenance and excluded from CI |
| `malaria_ssl_budget_matched_reproducibility-v1.0.0/` | Historical release submodule; not an analysis input |

Training scripts, dated plans, frozen splits and valid training audits remain available. Trained weights and dataset images are excluded; obtain images under the terms in the original release.

## License

Code: MIT. Author-generated documentation and numerical outputs: CC BY 4.0. Source dataset images retain their providers' terms.
