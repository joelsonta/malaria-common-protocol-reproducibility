# Pseudo-label acceptance export validation

Generated from retained common-protocol histories only. No model, image, NPZ
prediction, training, or GPU inference was used.

- Unique FixMatch training runs: **200** (2 architectures × 5 budgets × 4 datasets × 5 seeds).
- Phase-2 observations: **4,000** (20 per run).
- Missing values: **0**.
- Duplicate run/epoch keys: **0**.
- `mask_rate` values outside [0, 1]: **0**.
- Authorized checkpoint/history correspondence: **200/200**.
- Only the 200 retained FixMatch runs are represented in this CSV.

## Definition and comparability

ResNet-18 computes `mask = (conf >= 0.95)`, accumulates `mask.mean()` for
each unlabeled minibatch, and writes `mask_rate = mask_sum / mask_cnt`.
ConvNeXt-Tiny uses the same 0.95 cutoff, accumulates the minibatch
`mask.mean()`, and writes `mask_rate = mask_sum / steps_unlabeled`.
Sham histories were not exported because they have no pseudo-label acceptance and
the requested CSV has no arm column; their retained checkpoints were still
required by the manifests, but do not contribute observations here.

Thus FixMatch values are comparable summaries of the same quantity: an
arithmetic mean of minibatch acceptance fractions. They are not exact
image-weighted pool rates, do not provide class-specific acceptance, and do
not measure pseudo-label correctness. The CSV normalizes source-history
global epochs 6--25 to `phase2_epoch` 1--20.

## Coverage by architecture and budget

| architecture | budget_pct | runs | observations |
|---|---:|---:|---:|
| ResNet-18 | 1 | 20 | 400 |
| ResNet-18 | 3 | 20 | 400 |
| ResNet-18 | 5 | 20 | 400 |
| ResNet-18 | 7 | 20 | 400 |
| ResNet-18 | 10 | 20 | 400 |
| ConvNeXt-Tiny | 1 | 20 | 400 |
| ConvNeXt-Tiny | 3 | 20 | 400 |
| ConvNeXt-Tiny | 5 | 20 | 400 |
| ConvNeXt-Tiny | 7 | 20 | 400 |
| ConvNeXt-Tiny | 10 | 20 | 400 |


## Input provenance

ResNet-18 1/10% histories were resolved through the authorized
`raw_predictions/resnet18_1_10_false/checkpoint_manifest.csv`; ResNet-18
3/5/7% histories through
`raw_predictions/resnet18_3_5_7_false/checkpoint_manifest.csv`. ConvNeXt
histories came from the retained 1/10% campaign plus its retained IML pilot,
and the retained 3/5/7% campaign. For every exported run the checkpoint file
was present and its SHA-256 matched the authorized manifest or run summary;
the source history SHA-256 was computed from the exact CSV read.
