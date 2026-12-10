# v1.1.3 — Reproducibility pipeline maintenance

This patch updates the ResNet evaluation/archive scripts to use only the new
image-identified predictions, verifies their internal SHA-256 manifest, and
checks that published CSV inputs regenerate from the NPZ files.

# v1.1.0 — ResNet predictions and consolidated analyses

This release adds all 240 image-identified ResNet-18 transfer predictions at
1% and 10%, evaluated with `cudnn.benchmark=False` to match ConvNeXt. It
replaces the ResNet transfer input CSV and metadata, recalculates target-
validation F1 and the planned seed-level statistics, and regenerates the
affected figures and tables. The prior architecture comparison export was
removed from the current results. Raw predictions, checkpoint hashes, split
hashes and input metadata are included.

Source images and model checkpoints are excluded. See
`REPRODUCIBILITY_STATUS.md` before using the results.

Verification: `python3 scripts/verify_bundle.py` after cloning with
`--recurse-submodules`.
