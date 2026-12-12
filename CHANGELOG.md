# Changelog

## Unreleased

- Replaced historical ResNet-18 3/5/7% transfer summaries with the 360 traceable evaluations using corrected NIH weighted-sampler checkpoints and `cudnn.benchmark=False`.
- Added per-image prediction NPZs, checkpoint and SHA-256 provenance, a standalone NPZ-to-statistics verifier, and the six-test Holm analysis.

## v1.1.3 — 2026-12-11

- Complete ResNet metric exports with frozen split and test-ID hashes.
- Copy metric exports and internal score manifest in the publication helper.
- Verify full Git-tracked file coverage in the root SHA-256 manifest.

- Removed legacy-score comparison from the evaluation/archive pipeline.
- Added internal ResNet manifest validation and CI checks for CSV regeneration.

## v1.1.0 — 2026-12-11

- Replaced ResNet 1%/10% transfer inputs with image-identified predictions
  evaluated using `cudnn.benchmark=False`.
- Recomputed target-validation F1, per-direction effects, seed-level effects,
  confidence intervals, and planned Holm tests.
- Regenerated the affected article figures and tables; retained raw NPZ scores
  and per-run metadata with SHA-256 hashes.
- Removed the superseded architecture comparison export.

## v1.0.0 — 2026-12-10

- Added the frozen common-protocol training, evaluation, and analysis code.
- Pinned the original study release as a Git submodule.
- Included existing lightweight results, portable figure/table inputs, and
  SHA-256 verification.
- Excluded model weights and source images.
