#!/usr/bin/env bash
# Resume the frozen campaign after an interrupted pair. Preserve all prior files.
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
python_bin="../malaria-v1-training-py312/bin/python"
pilot_dir="../convnext_resnet_matched_pilot_2026-11-28"

if ! (cd "$pilot_dir" && sha256sum -c PROTOCOL_SHA256.txt >/dev/null &&
      sha256sum -c SHA256SUMS >/dev/null &&
      "$python_bin" -c 'import json; from pathlib import Path; d=json.loads(Path("verification.json").read_text()); assert d["status"]=="PASS" and d["phase1_adam_steps_each"]==75 and d["phase2_adam_steps_each"]==14180'); then
  echo "STOP: pilot or frozen protocol failed verification" | tee -a resume.log
  exit 2
fi

"$python_bin" - <<'PY'
import csv
from pathlib import Path
rows=list(csv.DictReader(Path('progress.tsv').open(),delimiter='\t'))
expected=[('42','iml','1')]
expected += [(str(seed), dataset, str(budget))
             for seed in (42,2024,123,314,7)
             for dataset in ('iml','nih','bbbc041','plasmocount')
             for budget in (1,10)
             if (seed,dataset,budget)!=(42,'iml',1)]
actual=[(r['seed'],r['dataset'],r['budget_pct']) for r in rows]
assert actual==expected[:len(actual)], 'Progress is not an ordered campaign prefix'
assert all(r['status']=='PASS' for r in rows), 'Progress contains a failed pair'
print(f'Validated progress prefix: {len(rows)}/40 pairs')
PY
if [[ "$?" -ne 0 ]]; then
  echo "STOP: progress.tsv invalid" | tee -a resume.log
  exit 3
fi

# Recheck completed pairs before using them as the campaign prefix.
while IFS=$'\t' read -r seed dataset budget status reference; do
  if [[ "$seed" == "seed" || "$seed" == "42" && "$dataset" == "iml" && "$budget" == "1" ]]; then
    continue
  fi
  if ! "$python_bin" campaign_worker.py verify "$seed" "$dataset" "$budget" >>resume.log 2>&1; then
    echo "STOP: prior PASS pair failed verification: seed${seed} ${dataset} ${budget}%" | tee -a resume.log
    exit 4
  fi
done < progress.tsv

completed=$(($(wc -l < progress.tsv)-1))
echo "Resume from ${completed}/40 verified pairs" | tee -a resume.log
skip_remaining=$((completed-1))
status=0
for seed in 42 2024 123 314 7; do
  for dataset in iml nih bbbc041 plasmocount; do
    for budget in 1 10; do
      if [[ "$seed" == 42 && "$dataset" == iml && "$budget" == 1 ]]; then continue; fi
      if [[ "$skip_remaining" -gt 0 ]]; then
        skip_remaining=$((skip_remaining-1))
        continue
      fi

      pair_dir="pairs/seed${seed}/${dataset}_${budget}pct"
      if [[ -e "$pair_dir" ]]; then
        if "$python_bin" campaign_worker.py verify "$seed" "$dataset" "$budget" >>resume.log 2>&1; then
          printf '%s\t%s\t%s\tPASS\t%s\n' "$seed" "$dataset" "$budget" "$pair_dir" >>progress.tsv
          echo "Recovered complete pair: seed${seed} ${dataset} ${budget}%" | tee -a resume.log
          continue
        fi
        archive="interrupted_runs/seed${seed}_${dataset}_${budget}pct_$(date +%Y%m%dT%H%M%S)"
        if [[ -e "$archive" ]]; then echo "STOP: archive collision $archive" | tee -a resume.log; exit 5; fi
        mkdir -p interrupted_runs
        mv "$pair_dir" "$archive"
        (cd "$archive" && find . -type f -print0 | sort -z | xargs -0 sha256sum > ORIGINAL_SHA256SUMS)
        echo "Preserved incomplete pair at $archive" | tee -a resume.log
      fi

      echo "START pair seed${seed} ${dataset} ${budget}%" | tee -a resume.log
      "$python_bin" -u campaign_worker.py run-pair "$seed" "$dataset" "$budget" 2>&1 | tee -a resume.log
      status=${PIPESTATUS[0]}
      if [[ "$status" -ne 0 ]]; then break 3; fi
      "$python_bin" campaign_worker.py verify "$seed" "$dataset" "$budget" 2>&1 | tee -a resume.log
      status=${PIPESTATUS[0]}
      if [[ "$status" -ne 0 ]]; then break 3; fi
      printf '%s\t%s\t%s\tPASS\t%s\n' "$seed" "$dataset" "$budget" "$pair_dir" >>progress.tsv
      echo "VERIFIED pair seed${seed} ${dataset} ${budget}%" | tee -a resume.log
    done
  done
done

if [[ "$status" -eq 0 && $(($(wc -l < progress.tsv)-1)) -ne 40 ]]; then
  echo "STOP: fewer than 40 pairs verified" | tee -a resume.log
  status=6
fi
if [[ "$status" -eq 0 ]]; then
  printf '0\n' > training.exit
  "$python_bin" -u crossdomain.py run 2>&1 | tee -a crossdomain.log
  status=${PIPESTATUS[0]}
fi
if [[ "$status" -eq 0 ]]; then
  "$python_bin" -u crossdomain.py analyse 2>&1 | tee -a analysis.log
  status=${PIPESTATUS[0]}
fi
printf '%s\n' "$status" > resume.exit.status
echo "Resumed campaign exit status: $status" | tee -a resume.log
"$python_bin" crossdomain.py manifest
exit "$status"
