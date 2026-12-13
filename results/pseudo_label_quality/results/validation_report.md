# Pseudo-label quality inference report

Scope: 200 retained FixMatch best checkpoints, 2 architectures, 5 budgets,
4 datasets and 5 seeds. No training was performed. Each checkpoint was SHA-256
verified against the authorized manifest/run summary. Every prediction uses the
frozen unlabeled training split (`label_tier > budget_pct`, `label in {0,1}`),
the FixMatch weak augmentation, BF16 inference, `cudnn.benchmark=False`, and
the fixed confidence threshold 0.95. The split SHA and source history SHA are
included per run; per-image outputs preserve the image identifier and true
masked label for audit.

The summary's `acceptance_rate_image_weighted` is computed directly as the
number accepted divided by the number of images in that pool for this new
checkpoint inference. The training-log `mask_rate` is an arithmetic mean of
minibatch acceptance fractions, so the two are not asserted to be identical.
Neither acceptance measure is pseudo-label accuracy. Accuracy is reported
separately as the precision of accepted pseudo-labels against the hidden true
labels, overall and by predicted class. Class-conditional acceptance is given
by predicted pseudo-class and by true class. Confidence histograms and all
per-image confidence/pseudo-label/acceptance records are saved alongside.
