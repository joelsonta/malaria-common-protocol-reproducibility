# Historical results policy

The original v1.0.0 release remains pinned as a Git submodule solely for its frozen splits, code and historical reproduction. Its FP16/early-stopping ConvNeXt outputs are not inputs to current analyses.

Superseded transfer scores, article tables and statistical summaries have been removed from the active result tree. Git history is retained unchanged; this repository does not rewrite past commits. Current `main` results are rebuilt only from the five authorized directories listed in `README.md`. The immutable v1.2.0 release tag remains an earlier snapshot.

During the v1.2.0 consolidation, the superseded `results/reanalysis_false_only/` exports, dated cross-domain summaries under the November 2026 campaign audit folders, and two paper-input audits tied to the retired legacy inputs were removed after their content and dependencies were checked. The dated protocols, split files, source code and training audits remain. Superseded paper-building and ResNet export utilities are retained under `results/article_snapshot/Code et index/historical/` and `scripts/historical/` for provenance only; they are not run by the active rebuild or CI.

The prior in-domain FixMatch/sham score CSVs are excluded because the underlying per-image predictions are not present in the authorized source directories. Verified supervised 100% in-domain predictions remain available in `raw_predictions/supervised_100/`.
