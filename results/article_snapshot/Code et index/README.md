# Code and index — current main

The current rebuild path is defined by these repository scripts:

- `../../../scripts/consolidate_authorized_outputs.py`: validates the five allowed prediction roots against frozen IDs, labels, splits, and run metadata; generates all consolidated scores and the prespecified statistical families.
- `../../../scripts/export_consolidated_inputs.py`: regenerates the current architecture input CSVs and metadata.
- `../../../scripts/build_consolidated_paper.py`: regenerates the current figures, figure values, tables, and supplements.
- `../../../scripts/verify_bundle.py`: verifies source counts, manifests, the pinned v1.0.0 submodule, and the image-level validation.

`inputs_used.json` lists only the currently authorized raw prediction roots. The ConvNeXt 3%/5%/7% evaluator and completed run report are archived at `../../../convnext_crossdomain_false_2026-12-12/`; its 360 predictions are stored once in `../../../raw_predictions/convnext_3_5_7/`. The files in `historical/` are retained for provenance, may reference superseded analysis directories, and are not run by the current workflow or GitHub Actions. Do not use them to regenerate current results.

From the repository root, install `environment/requirements-analysis.txt`, then run:

```sh
python scripts/verify_bundle.py
python scripts/consolidate_authorized_outputs.py --output results/consolidated_v1_2
python scripts/export_consolidated_inputs.py
python scripts/build_consolidated_paper.py --config inputs/inputs.json --output results/consolidated_v1_2/paper_assets
```

These rebuild commands use saved predictions only and run no training or inference. Recreating the ConvNeXt 3%/5%/7% predictions requires the retained checkpoints and local image workspace described in that evaluator's README.
