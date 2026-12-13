# Pseudo-label quality at retained FixMatch checkpoints

This directory contains the new weak-view inference audit for the 200 retained
FixMatch checkpoints: two architectures × five budgets × four datasets × five
seeds. It uses the frozen unlabeled training pool (`label ∈ {0,1}`, `split=train`,
`label_tier > budget_pct`) and the authorized checkpoint manifests/run summaries.
No training was run.

`results/` contains 200 per-image compressed CSVs, 200 run metadata JSON files,
the aggregated `pseudo_label_quality_summary.csv`, and the inference and final
validation reports. Image identifiers, true masked labels, pseudo-labels,
confidence, acceptance, checkpoint SHA-256, split SHA-256, and source-history
SHA-256 are retained per image.

The acceptance threshold is 0.95, matching FixMatch. The inference uses the
training weak augmentation with a fixed audit RNG seed and BF16, with
`cudnn.benchmark=False`. This is a fresh weak-view evaluation of each selected
best checkpoint; it does not reconstruct the stochastic pseudo-label decisions
made during the original training minibatches. The sample-weighted acceptance
rate here is distinct from the logged training `mask_rate`, which averages
minibatch acceptance fractions. Accepted-label precision is reported
separately and is not interchangeable with acceptance rate.

To rerun from the same local layout, with the repository and experiment folders
under the same `experiences` directory:

```bash
python3 results/pseudo_label_quality/evaluate_pseudo_label_quality.py
python3 results/pseudo_label_quality/validate_pseudo_label_quality.py
```

The first command requires the local training checkpoints, frozen split files,
cell images, and CUDA. The second performs CPU-only checks of all 200 outputs,
image IDs, labels, SHA-256 values, threshold decisions, and agreement between
per-image records and the aggregate table. The root `SHA256SUMS.txt` covers all
files in this directory.
