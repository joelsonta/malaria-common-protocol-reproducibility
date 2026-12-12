# Reproducibility status — 2026-12-12

The repository contains the pinned v1.0.0 release, dated common-protocol code, per-image predictions, split provenance, statistical outputs, article figures/tables and SHA-256 manifests. Historical ResNet 3/5/7 cross-domain summaries have been replaced by the corrected traceable reevaluation.

## ResNet 3/5/7% transfer reevaluation

- 360 new NPZ files: 4 source datasets × 3 target directions × 3 budgets × 5 seeds × 2 arms.
- 120 checkpoints: 90 common-protocol checkpoints plus 30 NIH weighted-sampler checkpoints (five seeds, three budgets, two arms).
- BF16 without GradScaler was used for training; inference used the frozen evaluation transform, 11-view TTA and `cudnn.benchmark=False`.
- Each NPZ stores target image IDs, labels and probabilities, source-validation zero-shot threshold and validation identifier, checkpoint SHA-256, evaluator SHA-256 and preprocessing metadata.
- Statistical unit: seed, with equal weight for the 12 directions. The frozen Holm family is six two-sided tests: ROC-AUC and AP at 3%, 5% and 7%. F1 measures and direction-specific effects are exploratory.
- `scripts/recompute_resnet_3_5_7.py --verify-published` checks all outputs against the frozen split files and verifies the published statistics from the NPZs alone.

Checkpoint weights and dataset images are intentionally not included. The 120 checkpoint hashes and their corrected NIH sampler provenance are published.

The main architecture comparison remains the planned four-test Holm family at 1% and 10%; the separate two-AUC-test correction is exploratory. The pinned original ConvNeXt FP16/early-stopping release remains historical and is not used in common-protocol estimates.
