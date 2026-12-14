# Reproducibility status — current `main` after the v1.2.0 release

## Current validation

- Exactly 1,400 authorized prediction files are present: 1,200 FixMatch/sham transfer evaluations and 200 supervised 100% archives (40 source-validation archives and 160 scored test archives).
- The 1,200 transfer evaluations cover five seeds, four source datasets, 12 directed transfers, two arms and five budgets for both architectures.
- All test image IDs and labels were checked against the frozen v1.0.0 split files. IDs are unique; FixMatch/sham and cross-architecture comparisons use the same image identifiers and labels regardless of row order.
- ResNet checkpoint IDs match their manifests. The corrected NIH weighted-sampler provenance is recorded for all 50 NIH ResNet SSL checkpoints across 1%, 3%, 5%, 7% and 10%; local SHA-256 checks succeeded for the 400 SSL checkpoint files available on this machine.
- Supervised 100% source thresholds were recalculated from the archived source-validation NPZs and matched to the transfer/in-domain archives. The supervised checkpoint ID is consistent between source-validation and scored archives.
- All source-level and root SHA-256 manifests cover their respective files. `scripts/consolidate_authorized_outputs.py --verify-only` rechecks the image-level contracts and outputs.

## Statistical families

The dated analysis plans are unchanged. The consolidated outputs report:

1. Holm m=5 separately for each architecture at 1%/10%: AUC 1%, AP 1%, AUC 10%, AP 10%, and the AUC effect contrast 1% minus 10%.
2. Holm m=4 for the primary cross-architecture contrast: AUC and AP at 1% and 10%.
3. Holm m=6 separately for each architecture at 3%/5%/7%: AUC and AP at each budget.
4. Holm m=6 for intermediate-budget architecture contrasts: AUC and AP at 3%, 5% and 7%.

Each seed is one statistical unit. The 12 direction effects are averaged with equal weights within each seed. Confidence intervals are unadjusted 95% Student-t intervals; raw and Holm-adjusted p-values are both published. Zero-shot F1 at 1% is secondary and pre-specified, reported without multiplicity adjustment. Other F1 summaries and direction-specific effects are descriptive/exploratory.

## Evaluation settings and unavailable material

- All four retained SSL transfer groups (two architectures × primary/intermediate budget groups) use `cudnn.benchmark=False`. The supervised 100% references retain their recorded evaluation setting. The 360 ConvNeXt 3%/5%/7% predictions were regenerated on 2026-12-15 from the retained checkpoints, with frozen target IDs/labels, 11-view TTA and source-validation thresholds. No training was run; the dated statistical plans were not changed.
- The immutable `v1.2.0` release tag preserves its original snapshot. Current `main` contains the validated re-evaluation and regenerated active analyses.
- SSL source-validation probabilities used to determine the zero-shot threshold are not among the 1,400 prediction files. The source validation ID, threshold, and hashes are recorded in sidecars; the threshold is consistent across target directions for each checkpoint, but it cannot be independently recomputed from this bundle alone.
- The 100% checkpoint files are not locally available for independent file-hash verification. The source-validation and scored archives carry matching checkpoint SHA-256 identifiers. Model weights are not published.
- Historical SSL in-domain summaries are excluded because their source prediction files are not among the authorized directories. The in-domain figure contains only verified supervised 100% references.
- The original ConvNeXt FP16/early-stopping release remains pinned as a submodule for historical reproduction and is excluded from current calculations.

No training was run for this update. The separate ConvNeXt re-evaluation used GPU inference; consolidation and figure/table generation use the saved predictions only.
