import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASES = [
    ("Baseline 100% (tous BD)", "train_baseline.py"),
    ("Baselines paliers 1/3/5/7/10% (tous BD)", "train_label_fractions.py"),
    ("SSL FixMatch+Focal 1/3/5/7/10% (tous BD)", "train_v2b_fixmatch.py"),
]

def main():
    t0 = time.time()
    results = []
    for i, (label, script) in enumerate(PHASES, 1):
        print(f"\n{'='*72}\n[PHASE {i}/{len(PHASES)}] {label}\n{'='*72}", flush=True)
        r = subprocess.run([sys.executable, str(HERE / script)])
        ok = r.returncode == 0
        results.append((label, script, ok, r.returncode))
        if not ok:
            print(f"\n!! Phase {i} ({script}) a echoue (code {r.returncode}) "
                  f"-- on continue quand meme.", flush=True)

    print(f"\n{'='*72}\nRECAP ({(time.time()-t0)/60:.1f} min au total)\n{'='*72}")
    for label, script, ok, code in results:
        print(f"  [{'OK ' if ok else 'ECHEC'}] {script:<26} {label}"
              + ("" if ok else f"  (code {code})"))
    if all(ok for *_, ok, _ in results):
        print("\nTOUS LES ENTRAINEMENTS TERMINES.")
    else:
        print("\nCertaines phases ont echoue -- relance cet orchestrateur pour completer "
              "(resume-safe, il ne refera que ce qui manque).")

if __name__ == "__main__":
    main()
