#!/usr/bin/env bash
# Copy the completed new ResNet predictions; historical comparisons are not a gate.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
source_dir="$repo/../resnet18_traceable_1_10_2026-12-10/results"
target="$repo/raw_predictions/resnet18_1_10_false"
cd "$repo"
if [[ -e "$target/scores" ]]; then
  echo "Target already exists; refusing overwrite: $target/scores" >&2; exit 1
fi
count=$(find "$source_dir/scores" -name '*.npz' -type f | wc -l)
[[ "$count" -eq 240 ]] || { echo "Expected 240 NPZ, found $count" >&2; exit 1; }
mkdir -p "$target"
cp -a "$source_dir/scores" "$target/"
cp "$source_dir/checkpoint_manifest.csv" "$source_dir/new_metrics.csv" "$source_dir/SHA256SUMS" "$target/"
python3 scripts/build_resnet_transfer_inputs.py
git add -f raw_predictions/resnet18_1_10_false inputs/resnet18_transfer.csv inputs/resnet18_transfer_metadata.csv
python3 scripts/update_manifest.py
git add -A
echo 'Review regenerated analyses, then commit and push.'
