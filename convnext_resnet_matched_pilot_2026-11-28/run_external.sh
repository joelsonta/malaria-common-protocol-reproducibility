#!/usr/bin/env bash
# Exactly one IML/seed42/1% FixMatch–sham pair. No --all mode exists.
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
python_bin="../malaria-v1-training-py312/bin/python"
"$python_bin" -u pilot.py run-pair 2>&1 | tee run.log
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > exit.status
"$python_bin" pilot.py manifest
echo "Pilot exit status: $status"
exit "$status"
