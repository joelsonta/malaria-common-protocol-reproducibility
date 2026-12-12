# ResNet-18 cross-domain predictions, 3/5/7% (corrected, cuDNN benchmark=False)

360 traceable NPZ files: 5 seeds × 4 sources × 3 budgets × 2 arms × 3 distinct targets. Each NPZ contains target validation/test IDs, labels and probabilities; source-validation zero-shot threshold and ID; checkpoint SHA-256; evaluator code SHA-256; TTA/preprocessing and protocol metadata.

Checkpoint provenance is in `checkpoint_manifest.csv` (90 common-protocol checkpoints plus 30 corrected NIH weighted-sampler checkpoints). Checkpoint files are not distributed.

Predictions were newly evaluated with `cudnn.benchmark=False`; no earlier transfer prediction files were reused. The paired analysis and Holm outputs are under `results/article_snapshot/Analyses statistiques/crossdomain_results_3_5_7/`.
