#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=../malaria-v1-training-py312/bin/python
sha256sum -c FROZEN_SHA256.txt
"$python" crossdomain.py --check
"$python" -u crossdomain.py
"$python" -u metrics_from_scores.py
find results -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > results/SHA256SUMS
"$python" -u archive.py
