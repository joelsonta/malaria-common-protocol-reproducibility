#!/usr/bin/env bash
# Publish audited ResNet per-image predictions after the detached run completes.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
source_dir="$repo/../resnet18_traceable_1_10_2026-12-10"
target="$repo/raw_predictions/resnet18_1_10_traceable"
cd "$repo"

test -f "$source_dir/run.exit" || { echo 'Run not finished.' >&2; exit 1; }
test "$(cat "$source_dir/run.exit")" = 0 || {
  echo 'Run/comparison reported an error or divergence; inspect run.log and comparison_report.json. Nothing published.' >&2
  exit 1
}
test -f "$source_dir/ResNet-18 reevaluation traceable 1-10.zip" || {
  echo 'Final verified ZIP is missing.' >&2; exit 1;
}
test ! -e "$target" || { echo "Target already exists: $target" >&2; exit 1; }
test -z "$(git status --porcelain)" || { echo 'Git worktree is not clean.' >&2; exit 1; }
git switch main
git pull --ff-only

SOURCE_DIR="$source_dir" python3 - <<'PY'
import json, os
from pathlib import Path
source = Path(os.environ['SOURCE_DIR'])
report = json.loads((source/'results/comparison_report.json').read_text())
scores = list((source/'results/scores').rglob('*.npz'))
if report.get('status') != 'PASS' or report.get('score_files') != 240 or len(scores) != 240:
    raise SystemExit(f'Audit not clean: {report.get("status")}; {len(scores)} NPZ. Nothing published.')
PY
(cd "$source_dir/results" && sha256sum -c SHA256SUMS)

mkdir -p "$target"
cp -a "$source_dir/results/." "$target/"
test "$(find "$target/scores" -name '*.npz' | wc -l)" -eq 240
python3 - <<'PY'
from pathlib import Path
p = Path('README.md')
old = 'ResNet 1/10% per-image NPZ files\nare not included in this snapshot.'
new = 'The audited ResNet 1/10% per-image NPZ files and comparison report are\nunder `raw_predictions/resnet18_1_10_traceable/`.'
text = p.read_text()
if text.count(old) != 1:
    raise SystemExit('README status text changed; review before publishing.')
p.write_text(text.replace(old, new))
PY
git add -f raw_predictions/resnet18_1_10_traceable
git add README.md
python3 scripts/update_manifest.py
git add SHA256SUMS.txt
python3 scripts/verify_bundle.py
git commit -m 'Publish audited ResNet per-image transfer predictions'
git push origin main
echo "Published 240 NPZ and audit: $(git rev-parse --short HEAD)"
