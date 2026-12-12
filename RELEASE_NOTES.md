# v1.2.0 — Five-budget result consolidation

This release rebuilds the active transfer scores, statistics, figures and tables from the image-level prediction archives in the five authorized source directories. It contains 1,400 predictions across ResNet-18, ConvNeXt-Tiny and supervised 100% references. It does not contain model weights or dataset images.

The release preserves the dated analysis plans and applies the specified Holm families separately: m=5 per architecture and m=4 for primary 1%/10% architecture comparisons; m=6 per architecture and m=6 for cross-architecture 3%/5%/7% comparisons. Seeds, IDs, labels and frozen splits are verified by the included script.

**Protocol note:** ConvNeXt 3%/5%/7% prediction metadata says `cudnn.benchmark=True`; ResNet at those budgets says `False`. The resulting intermediate-budget architecture contrasts are included under their prespecified family with this difference stated explicitly. No new inference was run.

Rebuild commands are in `README.md`. Verify the bundle with `python3 scripts/verify_bundle.py`.
