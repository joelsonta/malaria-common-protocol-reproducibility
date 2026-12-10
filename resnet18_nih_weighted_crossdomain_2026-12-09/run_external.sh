#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=../malaria-v1-training-py312/bin/python
sha256sum -c FROZEN_SHA256.txt
"$py" crossdomain_nih.py --check
"$py" -u crossdomain_nih.py
printf 'DONE ResNet NIH weighted cross-domain: 150 evaluations expected\n'
