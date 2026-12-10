#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")" || exit 1
PYTHONDONTWRITEBYTECODE=1 ../malaria-v1-training-py312/bin/python -u run.py \
  --seed 42 --dataset iml --budget 1 --execute 2>&1 | tee -a pilot_external.log
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > pilot_external.exit
exit "$status"
