# Published ConvNeXt 3%/5%/7% re-evaluation

The 360 authoritative per-image prediction files from this completed evaluation are stored once, under `raw_predictions/convnext_3_5_7/`. This folder holds the exact evaluator, its frozen run manifest, and the run-level summaries; it intentionally does not duplicate the prediction archives.

- Scope: 4 source datasets × 5 seeds × 3 budgets × 2 arms × 3 cross-domain targets = 360 prediction files.
- Checkpoints were reused; no training was run. Evaluation used `cudnn.benchmark=False`, 11-view TTA, fixed source-validation thresholds, and the frozen target splits.
- The 60 source FixMatch–sham pairs, checkpoint hashes, target image IDs/labels, thresholds, and split hashes passed validation. The analysis report confirms 360 files and 180 paired cells with no missing outputs.
- The statistical plan dated 2026-12-02 is unchanged. The new report is `results/report.md`; the repository-wide five-budget analysis is regenerated under `../results/consolidated_v1_2/`.
- `crossdomain_false.py` is byte-identical to the evaluator identified in prediction sidecars (`code_sha256=f37e64fdc3b9d8558c85b5cbc28d54b4cdf2c68dd2564d29c046dc36b7e577ae`). `FROZEN_SHA256.txt` checks that evaluator, the launcher and its original run README.

To reproduce inference, the checkpoint and image workspaces described in `README.md` must be available locally. They are not included in this repository. To rebuild the published statistics and article assets from the archived predictions, use the commands in the repository root README; no GPU run is needed for that rebuild.
