#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")" || exit 1
mkdir -p crossdomain_results

PYTHONDONTWRITEBYTECODE=1 ../malaria-v1-training-py312/bin/python -u \
  crossdomain_evaluate.py 2>&1 | tee -a crossdomain_results/evaluation.log
eval_status=${PIPESTATUS[0]}
printf '%s\n' "$eval_status" > crossdomain_results/evaluation.exit
if [[ "$eval_status" != 0 ]]; then
  exit "$eval_status"
fi

PYTHONDONTWRITEBYTECODE=1 ../malaria-v1-training-py312/bin/python -u \
  crossdomain_analyse.py 2>&1 | tee -a crossdomain_results/analysis.log
analysis_status=${PIPESTATUS[0]}
printf '%s\n' "$analysis_status" > crossdomain_results/analysis.exit
exit "$analysis_status"
