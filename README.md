# Malaria cell classification: common protocol reproducibility

This repository records the new ResNet-18 and ConvNeXt-Tiny experiments under
the frozen BF16 common protocol. It is separate from the original ConvNeXt
v1.0.0 publication release, which is pinned as a Git submodule.

**Status:** v1.1.3 contains consolidated common-protocol results. The original FP16/early-stopping results in the submodule are
historical and excluded from these estimates. See
[`REPRODUCIBILITY_STATUS.md`](REPRODUCIBILITY_STATUS.md).

The current ResNet transfer outputs and recomputed statistics use the new
predictions evaluated with `cudnn.benchmark=False`, matching ConvNeXt. Previous
ResNet statistical exports are excluded. The planned architecture comparison
uses Holm across four AUC/AP tests; an AUC-only two-test correction is
exploratory.

## Study contract

- Four datasets: IML, NIH, BBBC041 and PlasmoCount; five seeds: 7, 42, 123,
  314 and 2024.
- Binary labels 0/1 and the exact v1.0.0 split assignments.
- FixMatch and sham at 1%, 3%, 5%, 7% and 10% labels, with matched Adam update
  counts per pair. The 100% runs are supervised references, not FixMatch pairs.
- BF16 without GradScaler, five head-only epochs plus 20 fixed phase-two
  epochs, source-validation checkpoint selection. See the dated protocols for
  the remaining settings and documented architecture-specific adaptations.
- The original ConvNeXt FP16/early-stopping outputs are kept in the pinned
  submodule for provenance; they do not count as common-protocol results.

## Contents

| Path | Purpose |
| --- | --- |
| `malaria_ssl_budget_matched_reproducibility-v1.0.0/` | Original release, pinned by Git submodule |
| `protocol/` | Dated common protocol and test families |
| `resnet18_fixmatch_sham_v1.0.0/` | ResNet 1/10% training and frozen seed code |
| `convnext_resnet_matched_pilot_2026-11-28/` | Dated ConvNeXt pilot and protocol source |
| `convnext_resnet_matched_campaign_2026-11-28/` | ConvNeXt 1/10% training and evaluation code |
| `resnet18_common_midbudgets_2026-11-29/`, `convnext_common_midbudgets_2026-12-02/` | 3/5/7% code |
| `fullbudget_100pct_preparation_2026-12-03/`, `fullbudget_100pct_crossdomain_2026-12-10/` | 100% supervised reference and evaluation code |
| `resnet18_traceable_1_10_2026-12-10/` | ResNet 1/10% per-image transfer reevaluation and audit code |
| `resnet18_traceable_3_5_7_false_2026-12-11/` | ResNet 3/5/7% corrected-checkpoint evaluation and analysis code |
| `results/article_snapshot/` | Existing lightweight figures, tables, detailed scores and audits |
| `raw_predictions/` | Per-image ConvNeXt, new ResNet and supervised 100% predictions |
| `results/consolidated_false_only/` | Regenerated figures, tables and plotted values |
| `inputs/` | Portable input CSVs and configuration for regenerating the figures and tables |
| `environment/` | Original requirements and observed Python package versions |

The source scripts retain their original directory names and relative path
contracts. Run them from a complete study workspace containing the image
patches and the checkpoints; this repository alone does not include either.
The `results/article_snapshot/` directory contains current consolidated figures and tables.

`raw_predictions/convnext_1_10/` contains 240 original `.csv.gz` prediction
files with sidecar metadata; `raw_predictions/convnext_3_5_7/` contains 360.
ConvNeXt used compressed CSV rather than NPZ for these transfers, so the
native files are preserved. `raw_predictions/supervised_100/` contains the
existing ConvNeXt and ResNet 100% NPZ files. The 240 ResNet 1/10% NPZ files and checkpoint metadata are in
`raw_predictions/resnet18_1_10_false/`. The 360 corrected ResNet 3/5/7% NPZ
files are in `raw_predictions/resnet18_3_5_7_false/`; all 12 directions and
all five seeds are traceable by image ID, with checkpoint hashes. NIH-source
models use the corrected weighted-sampler checkpoints. The six-test Holm
analysis is in `results/article_snapshot/Analyses statistiques/crossdomain_results_3_5_7/`.

## Verify the code and data splits

```bash
git clone --recurse-submodules https://github.com/joelsonta/malaria-common-protocol-reproducibility.git
cd malaria-common-protocol-reproducibility
python3 scripts/verify_bundle.py
```

To rebuild the ResNet transfer CSV inputs from the archived 240 NPZ files:

```bash
python3 scripts/build_resnet_transfer_inputs.py
```

To rebuild the current figures and tables from the bundled detailed CSVs:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r environment/requirements-analysis.txt
.venv/bin/python build_fixmatch_paper.py --config inputs/inputs.json --output reproduced_article
```

The bundle verifier also validates the original release. For model inference, obtain
the source images under the provider terms documented in the original
release's `data/README.md`, then place the patches at paths expected by the
frozen splits. Saved checkpoints are intentionally excluded because of their
size; checkpoint hashes in the audits identify the exact models.

## Licenses

Code: MIT. Author-generated documentation and numerical artifacts: CC BY 4.0.
Source dataset images keep their providers' terms and are not distributed here.
See `LICENSES/README.md`.
