#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
arch="${1:?Choose convnext or resnet}"
case "$arch" in convnext|resnet) ;; *) echo "Invalid architecture: $arch" >&2; exit 2;; esac
py=../malaria-v1-training-py312/bin/python
sha256sum -c FROZEN_SHA256.txt
"$py" evaluate_100.py --arch "$arch" --check
"$py" -u evaluate_100.py --arch "$arch" --run
"$py" evaluate_100.py --arch "$arch" --verify
printf 'DONE %s 100%%: 20 source validations and 60 target evaluations\n' "$arch"
