#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
while [[ ! -f run.exit ]]; do sleep 60; done
run_status=$(cat run.exit)
if [[ "$run_status" != "0" ]]; then
  printf 'Inference run exited with code %s; analysis not started.\n' "$run_status" > results/analysis_watcher.log
  printf '%s\n' "$run_status" > results/analysis.exit
  exit "$run_status"
fi
../malaria-v1-training-py312/bin/python analyze_new_outputs.py > results/analysis_watcher.log 2>&1
status=$?
printf '%s\n' "$status" > results/analysis.exit
exit "$status"
