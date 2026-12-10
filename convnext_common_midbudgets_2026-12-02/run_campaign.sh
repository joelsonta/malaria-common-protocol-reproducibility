#!/usr/bin/env bash
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
py="../malaria-v1-training-py312/bin/python"
if [[ -e progress.tsv ]]; then
  echo 'STOP: progress.tsv exists; inspect before restart' | tee -a campaign.log
  exit 3
fi
printf 'seed\tdataset\tbudget_pct\tstatus\treference\n' > progress.tsv
status=0
for seed in 42 2024 123 314 7; do
  for dataset in iml nih bbbc041 plasmocount; do
    for budget in 3 5 7; do
      if ! sha256sum -c FROZEN_SHA256.txt >/dev/null; then
        echo 'STOP: frozen protocol or worker changed' | tee -a campaign.log
        status=5
        break 3
      fi
      echo "START seed${seed} ${dataset} ${budget}%" | tee -a campaign.log
      "$py" -u campaign_worker.py run-pair "$seed" "$dataset" "$budget" 2>&1 | tee -a campaign.log
      status=${PIPESTATUS[0]}
      if [[ "$status" -ne 0 ]]; then break 3; fi
      "$py" campaign_worker.py verify "$seed" "$dataset" "$budget" 2>&1 | tee -a campaign.log
      status=${PIPESTATUS[0]}
      if [[ "$status" -ne 0 ]]; then break 3; fi
      printf '%s\t%s\t%s\tPASS\tpairs/seed%s/%s_%spct\n' \
        "$seed" "$dataset" "$budget" "$seed" "$dataset" "$budget" >> progress.tsv
      echo "VERIFIED seed${seed} ${dataset} ${budget}%" | tee -a campaign.log
    done
  done
done
if [[ "$status" -eq 0 && $(($(wc -l < progress.tsv)-1)) -ne 60 ]]; then
  echo 'STOP: expected 60 verified pairs' | tee -a campaign.log
  status=4
fi
printf '%s\n' "$status" > training.exit
echo "Training exit status: $status" | tee -a campaign.log
exit "$status"
