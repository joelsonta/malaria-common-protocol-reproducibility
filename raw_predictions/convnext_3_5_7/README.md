# ConvNeXt-Tiny 3%, 5%, 7% cross-domain predictions

These 360 compressed per-image score files and 360 JSON sidecars are the retained ConvNeXt intermediate-budget evaluation. They were generated on 2026-12-15 from the existing 120 FixMatch/sham checkpoints, with `cudnn.benchmark=False`; no training was performed.

The evaluation uses the frozen 2026-12-02 cross-domain plan, 11-view TTA, the same frozen splits and source-validation thresholds, and includes image IDs, labels, checkpoint SHA-256, split hashes, protocol SHA-256 and evaluator code SHA-256 in its sidecars. All 360 files passed image-ID/label/split/pair validation. The exact evaluator and run summary are in `../../convnext_crossdomain_false_2026-12-12/`; the source evaluation used `cudnn.benchmark=False` for all retained architecture/budget groups.
