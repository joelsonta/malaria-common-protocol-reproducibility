#!/usr/bin/env bash
# Exactly the 39 remaining pairs; each pair is verified before the next starts.
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
python_bin="../malaria-v1-training-py312/bin/python"
pilot_dir="../convnext_resnet_matched_pilot_2026-11-28"

if ! (cd "$pilot_dir" && sha256sum -c PROTOCOL_SHA256.txt >/dev/null &&
      sha256sum -c SHA256SUMS >/dev/null &&
      "$python_bin" -c 'import json; from pathlib import Path; p=Path("verification.json"); d=json.loads(p.read_text()); assert d["status"]=="PASS" and d["phase1_adam_steps_each"]==75 and d["phase2_adam_steps_each"]==14180' ); then
  echo "STOP: frozen protocol or completed pilot failed verification" | tee -a campaign.log
  printf '2\n' > exit.status
  exit 2
fi
if [[ -e progress.tsv ]]; then
  echo "STOP: progress.tsv already exists; refusing accidental campaign restart" | tee -a campaign.log
  exit 3
fi
printf 'seed\tdataset\tbudget_pct\tstatus\treference\n' > progress.tsv
printf '42\timl\t1\tPASS\t%s\n' "$pilot_dir" >> progress.tsv

status=0
for seed in 42 2024 123 314 7; do
  for dataset in iml nih bbbc041 plasmocount; do
    for budget in 1 10; do
      if [[ "$seed" == 42 && "$dataset" == iml && "$budget" == 1 ]]; then
        continue
      fi
      echo "START pair seed${seed} ${dataset} ${budget}%" | tee -a campaign.log
      "$python_bin" -u campaign_worker.py run-pair "$seed" "$dataset" "$budget" 2>&1 | tee -a campaign.log
      status=${PIPESTATUS[0]}
      if [[ "$status" -ne 0 ]]; then break 3; fi
      "$python_bin" campaign_worker.py verify "$seed" "$dataset" "$budget" 2>&1 | tee -a campaign.log
      status=${PIPESTATUS[0]}
      if [[ "$status" -ne 0 ]]; then break 3; fi
      printf '%s\t%s\t%s\tPASS\tpairs/seed%s/%s_%spct\n' \
        "$seed" "$dataset" "$budget" "$seed" "$dataset" "$budget" >> progress.tsv
      echo "VERIFIED pair seed${seed} ${dataset} ${budget}%" | tee -a campaign.log
    done
  done
done

if [[ "$status" -eq 0 ]]; then
  pairs=$(($(wc -l < progress.tsv)-1))
  if [[ "$pairs" -ne 40 ]]; then
    echo "STOP: expected 40 verified pairs, found $pairs" | tee -a campaign.log
    status=4
  fi
fi

if [[ "$status" -eq 0 ]]; then
  printf '0\n' > training.exit
  echo "40 pairs verified; starting frozen cross-domain evaluation" | tee -a campaign.log
  "$python_bin" -u crossdomain.py run 2>&1 | tee -a crossdomain.log
  status=${PIPESTATUS[0]}
fi
if [[ "$status" -eq 0 ]]; then
  "$python_bin" -u crossdomain.py analyse 2>&1 | tee -a analysis.log
  status=${PIPESTATUS[0]}
fi
printf '%s\n' "$status" > exit.status
echo "Campaign exit status: $status" | tee -a campaign.log
"$python_bin" crossdomain.py manifest
exit "$status"
