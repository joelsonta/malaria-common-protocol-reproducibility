#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=../malaria-v1-training-py312/bin/python
sha256sum -c FROZEN_SHA256.txt
"$py" crossdomain_false.py check
"$py" -u crossdomain_false.py run
"$py" -u crossdomain_false.py analyse
"$py" -u crossdomain_false.py manifest
printf 'DONE 360 ConvNeXt cross-domain re-evaluations with cudnn.benchmark=False\n'
