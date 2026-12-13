# Final validation: pseudo-label quality inference

- Authorized FixMatch checkpoints: **200/200 verified**.
- Aggregate summary rows: **200**, with unique architecture/dataset/budget/seed keys.
- Per-image archives and run summaries: **200 + 200**.
- For every archive: IDs and labels match the frozen unlabeled training split; no missing or duplicate IDs.
- For every row: checkpoint, split and source-history hashes match; acceptance equals confidence ≥ 0.95.
- Aggregate accepted counts, image-weighted acceptance, accepted-label precision and mean confidence match the per-image records.
- Audit used CPU only; no training or GPU inference was run.

The separate `validation_report.md` documents the inference method and the
distinction between sample-weighted re-evaluation acceptance and the training
history's mean-of-minibatch `mask_rate`.
