#!/usr/bin/env bash
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
py=../malaria-v1-training-py312/bin/python
script=run_supervised_100.py
if ! sha256sum -c CONVNEXT_100_FROZEN_SHA256.txt; then exit 2; fi
if [[ -e campaign.exit && $(cat campaign.exit) == 0 ]]; then echo 'Already complete'; exit 0; fi
"$py" "$script" --arch convnext --all || exit 3
for seed in 42 2024 123 314 7; do
  for dataset in iml nih bbbc041 plasmocount; do
    if ! sha256sum -c CONVNEXT_100_FROZEN_SHA256.txt >/dev/null; then echo 'STOP: code changed' | tee -a campaign.log; exit 4; fi
    out="runs/convnext/seed${seed}/${dataset}"
    if [[ -e "$out" && ! -e "$out/run_summary.json" ]]; then
      archive="interrupted/seed${seed}_${dataset}_$(date +%Y%m%dT%H%M%S)"
      mkdir -p interrupted
      mv "$out" "$archive" || exit 5
      (cd "$archive" && find . -type f -print0 | sort -z | xargs -0 sha256sum > ORIGINAL_SHA256SUMS)
      echo "ARCHIVED partial $archive" | tee -a campaign.log
    fi
    if [[ -e "$out/run_summary.json" ]]; then
      "$py" verify_convnext_100.py "$seed" "$dataset" || exit 6
      echo "SKIP verified $seed $dataset" | tee -a campaign.log
      continue
    fi
    echo "START $seed $dataset" | tee -a campaign.log
    "$py" -u "$script" --arch convnext --seed "$seed" --dataset "$dataset" --execute 2>&1 | tee -a campaign.log
    status=${PIPESTATUS[0]}
    if [[ "$status" -ne 0 ]]; then echo "$status" > campaign.exit; exit "$status"; fi
    "$py" verify_convnext_100.py "$seed" "$dataset" || exit 7
    printf '%s\t%s\tPASS\n' "$seed" "$dataset" >> progress_100.tsv
  done
done
printf '0\n' > campaign.exit
printf 'DONE: 20/20 ConvNeXt supervised 100%% runs\n' | tee -a campaign.log
