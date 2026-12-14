# Changelog

## Unreleased — current main update

- Replaced the ConvNeXt 3%/5%/7% transfer predictions with 360 validated re-evaluations using `cudnn.benchmark=False`; no model training was performed.
- Regenerated the five-budget consolidated transfer scores, seed/direction effects, Holm tests, article inputs, figures and tables from the authorized predictions.
- Updated the active validation rules and documentation to record the aligned SSL transfer evaluation setting. The dated statistical plans and v1.2.0 release tag remain unchanged.

## v1.2.0 — 2026-12-12

- Consolidated five-budget transfer predictions exclusively from the five authorized prediction directories; verified 1,400 files, split IDs/labels, paired arms and checkpoint metadata.
- Recomputed all per-seed/per-direction effects, confidence intervals and the six frozen Holm families.
- Preserved the pre-specified 1% zero-shot F1 analysis outside Holm correction; other F1 estimates are labeled descriptive/exploratory.
- Regenerated article figures and tables for 1%, 3%, 5%, 7% and 10%; removed superseded active statistical exports and legacy score CSVs.
- Removed the superseded `reanalysis_false_only` exports, dated cross-domain summaries and legacy paper-input audits; retained their dated protocols and training audits.
- Archived prior paper-input/build utilities as historical and made the v1.2.0 raw-prediction rebuild the only active generation path.
- Refreshed input CSVs, metadata, internal and root SHA-256 manifests, verification script, CI, indexes and status documentation.
- Recorded the ConvNeXt versus ResNet `cudnn.benchmark` difference for 3%/5%/7%; no training or GPU inference was run.

## v1.1.3 — 2026-12-11

- Prior ResNet traceable-results maintenance release. Its active outputs are superseded by the five-budget v1.2.0 consolidation.

## v1.1.0 — 2026-12-11

- Added image-identified ResNet transfer results at 1% and 10% with `cudnn.benchmark=False`.

## v1.0.0 — 2026-12-10

- Added the frozen common-protocol training, evaluation and analysis code and pinned the original study release as a submodule.
