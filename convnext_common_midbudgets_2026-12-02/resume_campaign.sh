#!/usr/bin/env bash
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
py="../malaria-v1-training-py312/bin/python"
"$py" - <<'PY'
import csv
from pathlib import Path
rows=list(csv.DictReader(Path('progress.tsv').open(),delimiter='\t'))
expected=[(str(s),d,str(b)) for s in (42,2024,123,314,7)
          for d in ('iml','nih','bbbc041','plasmocount') for b in (3,5,7)]
assert [(r['seed'],r['dataset'],r['budget_pct']) for r in rows]==expected[:len(rows)]
assert all(r['status']=='PASS' for r in rows)
print(f'Progress prefix verified: {len(rows)}/60',flush=True)
PY
if [[ "$?" -ne 0 ]]; then exit 2; fi
skip=$(($(wc -l < progress.tsv)-1))
status=0
for seed in 42 2024 123 314 7; do
  for dataset in iml nih bbbc041 plasmocount; do
    for budget in 3 5 7; do
      if ! sha256sum -c FROZEN_SHA256.txt >/dev/null; then
        echo 'STOP: frozen code changed' | tee -a resume.log;status=5;break 3
      fi
      if [[ "$skip" -gt 0 ]]; then
        "$py" campaign_worker.py verify "$seed" "$dataset" "$budget" >>resume.log 2>&1
        status=$?
        if [[ "$status" -ne 0 ]]; then echo "STOP: prior PASS failed: $seed $dataset $budget" | tee -a resume.log;break 3;fi
        skip=$((skip-1));continue
      fi
      pair="pairs/seed${seed}/${dataset}_${budget}pct"
      if [[ -e "$pair" ]]; then
        if "$py" campaign_worker.py verify "$seed" "$dataset" "$budget" >>resume.log 2>&1; then
          printf '%s\t%s\t%s\tPASS\t%s\n' "$seed" "$dataset" "$budget" "$pair" >>progress.tsv
          echo "RECOVERED complete $seed $dataset $budget" | tee -a resume.log
          continue
        fi
        archive="interrupted_runs/seed${seed}_${dataset}_${budget}pct_$(date +%Y%m%dT%H%M%S)"
        if [[ -e "$archive" ]]; then echo "STOP: archive exists $archive" | tee -a resume.log;status=6;break 3;fi
        mkdir -p interrupted_runs
        mv "$pair" "$archive"
        (cd "$archive" && find . -type f -print0 | sort -z | xargs -0 sha256sum > ORIGINAL_SHA256SUMS)
        echo "ARCHIVED partial $archive" | tee -a resume.log
      fi
      echo "START $seed $dataset $budget" | tee -a resume.log
      "$py" -u campaign_worker.py run-pair "$seed" "$dataset" "$budget" 2>&1 | tee -a resume.log
      status=${PIPESTATUS[0]}
      if [[ "$status" -ne 0 ]]; then break 3;fi
      "$py" campaign_worker.py verify "$seed" "$dataset" "$budget" 2>&1 | tee -a resume.log
      status=${PIPESTATUS[0]}
      if [[ "$status" -ne 0 ]]; then break 3;fi
      printf '%s\t%s\t%s\tPASS\t%s\n' "$seed" "$dataset" "$budget" "$pair" >>progress.tsv
      echo "VERIFIED $seed $dataset $budget" | tee -a resume.log
    done
  done
done
if [[ "$status" -eq 0 && $(($(wc -l < progress.tsv)-1)) -ne 60 ]]; then status=7;fi
printf '%s\n' "$status" > resume.exit
echo "Resume exit: $status" | tee -a resume.log
exit "$status"
