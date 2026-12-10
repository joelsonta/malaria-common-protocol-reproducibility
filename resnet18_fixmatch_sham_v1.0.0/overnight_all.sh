#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")" || exit 1

printf '%s\n' 'Waiting for the IML seed42 1% pilot to finish...' | tee -a overnight_all.log
while [[ ! -f pilot_external.exit ]]; do
  sleep 20
done
pilot_status=$(cat pilot_external.exit)
if [[ "$pilot_status" != 0 ]]; then
  printf 'Pilot failed with exit code %s; campaign not started.\n' "$pilot_status" | tee -a overnight_all.log
  printf '%s\n' "$pilot_status" > overnight_all.exit
  exit "$pilot_status"
fi

printf '%s\n' 'Pilot passed; starting the 40 pairs / 80 runs.' | tee -a overnight_all.log
PYTHONDONTWRITEBYTECODE=1 ../malaria-v1-training-py312/bin/python -u run.py \
  --all --execute 2>&1 | tee -a overnight_all.log
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > overnight_all.exit
exit "$status"
