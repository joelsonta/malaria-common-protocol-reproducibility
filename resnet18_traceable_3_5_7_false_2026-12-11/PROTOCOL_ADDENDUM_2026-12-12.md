# Addendum — ResNet-18 cross-domain 3/5/7% evaluation

The 120 evaluated checkpoints comprise 90 common-protocol checkpoints for IML, BBBC041 and PlasmoCount and 30 NIH checkpoints from the weighted-sampler rerun (5 seeds × 3 budgets × 2 arms). All checkpoints record BF16 training without GradScaler. NIH weighted-sampler inclusion was checked in the per-seed training code.

Inference uses the frozen v1.0.0 split, the v1.0.0 evaluation transform, 11-view TTA and `torch.backends.cudnn.benchmark=False`. Source-validation thresholds are retained in every NPZ. No model was retrained and no earlier transfer predictions were reused.

The frozen statistical family remains six two-sided paired-seed tests: ROC-AUC and average precision at 3%, 5% and 7%, with Holm correction across the six tests. F1 and direction-specific tests are exploratory. This addendum does not alter the dated statistical plan.
