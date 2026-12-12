# ResNet-18 3/5/7% cross-domain re-evaluation (corrected checkpoints, cuDNN benchmark=False)

Uses the 90 complete common-protocol checkpoints for IML, BBBC041 and PlasmoCount, plus all 30 corrected NIH checkpoints (5 seeds × 3 budgets × 2 arms) trained with NIH weighted sampling. All checkpoints are BF16/no scaler. Evaluates only; no training.

Frozen v1.0.0 splits; source-validation F1 threshold; same evaluation transform and 11-view TTA; `cudnn.benchmark=False`. Outputs, image IDs, labels, probabilities, checkpoint SHA-256 and code SHA-256 are isolated under `results/`.

To recompute the published analysis from the NPZ files without loading checkpoints, run `python3 scripts/recompute_resnet_3_5_7.py --verify-published` from the repository root. To rerun inference, provide checkpoint weights plus each run’s `run_summary.json` and `raw_scores_tta.npz` at the paths represented in `raw_predictions/resnet18_3_5_7_false/checkpoint_manifest.csv`, and install the local image patches. These large model/source assets are not distributed. The published predictions and statistics can be verified without them.
