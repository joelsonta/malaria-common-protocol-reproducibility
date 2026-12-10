# ResNet-18 FixMatch–sham, budgets 3/5/7 %

This is a separate continuation of the completed ResNet-18 1/10 % campaign.
It uses all five seeds, four datasets, the v1.0.0 split CSVs, and the frozen
common protocol dated 2026-11-28. The 20 copied training scripts are byte-for-byte
identical to the scripts that produced the completed 1/10 % ResNet runs;
`training_code_sha256.json` records their hashes. Only the orchestration wrapper
accepts budgets 3, 5, and 7 %.

The package has 60 FixMatch–sham pairs (120 runs). `setup_and_run.ps1` verifies
the release, environment, split CSVs, source images, code hashes and ImageNet
weight before training. After every pair, `run.py` verifies finite epoch losses,
the 5+20 epoch schedule, actual Adam steps, split labels and score lengths.
`postcheck.py` also stores image IDs, probabilities and checkpoint SHA-256 in
`predictions_identified.csv.gz` and writes `audits/seed*/<dataset>_<budget>pct.json`.
An anomaly stops the campaign. Existing partial run directories are never
silently overwritten.

On the second Windows PC, extract the tar archive into
`C:\Users\elvis\Desktop\joel sonta`, then run in PowerShell:

```powershell
& 'C:\Users\elvis\Desktop\joel sonta\resnet18_common_midbudgets_2026-11-29\setup_and_run.ps1'
```

The script expects the Python venv already installed at
`C:\Users\elvis\Desktop\joel sonta\.venv` using the release
`requirements-training.txt` (Python 3.12, PyTorch 2.5.1+cu121,
torchvision 0.20.1+cu121). The source images and ResNet ImageNet weight are
included in this package. No training is started by extracting it.
