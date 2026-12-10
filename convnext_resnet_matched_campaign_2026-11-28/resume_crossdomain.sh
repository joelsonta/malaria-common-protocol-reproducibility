#!/usr/bin/env bash
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
py="../malaria-v1-training-py312/bin/python"
"$py" -u crossdomain_resume.py run-seed 7 2>&1 | tee -a crossdomain_resume.log
status=${PIPESTATUS[0]}
if [[ "$status" -eq 0 ]]; then
  "$py" -u crossdomain.py analyse 2>&1 | tee -a analysis.log
  status=${PIPESTATUS[0]}
fi
printf '%s\n' "$status" > crossdomain_resume.exit
"$py" crossdomain.py manifest
exit "$status"
