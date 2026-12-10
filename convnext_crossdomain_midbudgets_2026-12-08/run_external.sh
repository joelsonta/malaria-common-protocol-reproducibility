#!/usr/bin/env bash
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
py=../malaria-v1-training-py312/bin/python
if ! sha256sum -c FROZEN_SHA256.txt; then exit 2; fi
"$py" crossdomain_mid.py check || exit 3
"$py" -u crossdomain_mid.py run || exit 4
"$py" -u crossdomain_mid.py analyse || exit 5
"$py" -u crossdomain_mid.py manifest || exit 6
printf 'DONE 360 cross-domain evaluations and paired analysis\n'
