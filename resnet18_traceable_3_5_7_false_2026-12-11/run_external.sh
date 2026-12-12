#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
rm -f run.exit
../malaria-v1-training-py312/bin/python crossdomain.py 2>&1 | tee run.log
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > run.exit
exit "$status"
