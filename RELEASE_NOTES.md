# v1.0.0 — Common-protocol reproducibility snapshot

This release contains the ResNet-18 and ConvNeXt-Tiny common-protocol code,
the dated statistical plans, pinned original splits, and the existing CSV
results, figures, tables, and audits. It includes a portable command to
regenerate the current article figures and tables.

The ResNet per-image cross-domain reevaluation is still running and is not
part of this release. Existing ResNet non-NIH transfer scores have partial
image-level provenance. Source images and model checkpoints are excluded.
See `REPRODUCIBILITY_STATUS.md` before using the results.

Verification: `python3 scripts/verify_bundle.py` after cloning with
`--recurse-submodules`.
