# ConvNeXt-Tiny cross-domain re-evaluation, cudnn.benchmark=False

This separate campaign re-evaluates the 120 already-trained 3%, 5%, and 7% FixMatch/sham checkpoints. It performs evaluation only: no training, checkpoint writes, or changes to the original `convnext_crossdomain_midbudgets_2026-12-08/results/` or v1.2.0 release data.

- 5 seeds × 4 source datasets × 3 budgets × 2 arms × 3 targets = 360 evaluation files.
- Uses the frozen v1.0.0 splits and original, verified source-validation predictions to obtain zero-shot thresholds.
- Keeps 11-view TTA and all image IDs, labels, source thresholds, checkpoint hashes, and protocol/code hashes.
- The only evaluation-setting change from the existing 3/5/7 outputs is `torch.backends.cudnn.benchmark=False`.
- Weights remain in `../convnext_common_midbudgets_2026-12-02/pairs/`; data remains in `../resnet18_fixmatch_sham_v1.0.0/workspaces/`.
- New outputs go under this folder's `results/`, and the final command generates `SHA256SUMS`.

Launch from this directory with `bash run_external.sh`. Progress is printed in the external terminal. Each completed prediction file and sidecar is written atomically under `results/`; verified files are skipped on a safe restart, while invalid or partial files are not overwritten.
