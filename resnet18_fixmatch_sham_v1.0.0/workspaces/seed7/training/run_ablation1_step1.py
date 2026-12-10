import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    ("1/2 Ablation Focal-seul (20 configs)",   ROOT / "train_label_fractions_focal.py"),
    ("2/2 Ablation FixMatch+CE (20 configs)",  ROOT / "train_v2b_fixmatch_ce.py"),
]

def run_step(title, script):
    print("\n" + "=" * 74)
    print(f">>> {title}")
    print(f">>> {script.name}")
    print("=" * 74, flush=True)
    r = subprocess.run([PY, str(script)], cwd=str(script.parent))
    if r.returncode != 0:
        print(f"[AVERTISSEMENT] '{title}' s'est termine avec le code {r.returncode}. "
              f"On continue -- relancer run_ablation1_step1.py reprendra proprement.", flush=True)

def main():
    t0 = time.time()
    print(f"\n########## ABLATION 1 -- ETAPE 1 (seed 42, pilote) : {time.strftime('%Y-%m-%d %H:%M:%S')} ##########")
    for title, script in STEPS:
        run_step(title, script)
    total_h = (time.time() - t0) / 3600
    print(f"\n{'='*74}\nETAPE 1 TERMINEE en {total_h:.2f}h\n{'='*74}")

if __name__ == "__main__":
    main()
