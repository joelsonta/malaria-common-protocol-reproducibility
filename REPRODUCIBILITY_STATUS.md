# Reproducibility status — 2026-12-10

This release pins the original v1.0.0 repository as a submodule and includes
the dated common-protocol code, split provenance, input CSVs, statistical
outputs, figure/table sources, and SHA-256 manifest. The included CSVs rebuild
the current article figures and tables without training or inference.

The article snapshot uses BF16 common-protocol experiments. The original
ConvNeXt FP16/early-stopping results remain only in the pinned historical
submodule; they are excluded from common-protocol estimates.

Existing non-NIH ResNet transfer scores have order-and-label provenance rather
than image identifiers; corrected NIH scores have image IDs. Source images and
checkpoints are excluded. Checkpoint hashes in the existing audits identify
the models used.

Native per-image ConvNeXt transfer CSV.GZ files and supervised 100% NPZ files
are included under `raw_predictions/`. No prediction file was converted or
overwritten.

To verify this release, clone with submodules and run
`python3 scripts/verify_bundle.py`. To rebuild current figures and tables, run
the command in `README.md`. A Zenodo DOI has not yet been assigned.
