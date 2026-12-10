#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=../malaria-v1-training-py312/bin/python
sha256sum -c FROZEN_SHA256.txt
"$python" crossdomain.py --check
"$python" -u crossdomain.py
"$python" -u archive.py
