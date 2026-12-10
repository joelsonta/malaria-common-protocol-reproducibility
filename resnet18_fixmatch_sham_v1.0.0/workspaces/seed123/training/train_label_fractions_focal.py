import gc
import sys
import time
import traceback

import torch

import train_baseline_focal as tb

ACTIVE_DATASETS = ["iml", "nih", "bbbc041", "plasmocount"]
FRACTIONS = [1, 3, 5, 7, 10]

MIN_UPDATES_PER_EPOCH = 4
MIN_BATCH_SIZE = 4
MAX_BATCH_SIZE = tb.BATCH_SIZE

def adaptive_batch_size(dataset_name: str, fraction: int) -> int:
    train_df, _, _ = tb.load_splits(dataset_name, fraction)
    train_size = len(train_df)
    raw = train_size // MIN_UPDATES_PER_EPOCH
    return max(MIN_BATCH_SIZE, min(MAX_BATCH_SIZE, raw))

def main():
    tb.RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = tb.RUNS_ROOT / "training_log.txt"
    log_file = open(log_path, "a", encoding="utf-8")
    sys.stdout = tb.Tee(sys.__stdout__, log_file)

    torch.backends.cudnn.benchmark = True

    grand_t0 = time.time()
    print(f"\n\n########## ABLATION FOCAL-SEUL, PALIERS REDUITS: {time.strftime('%Y-%m-%d %H:%M:%S')} ##########")
    print(f"Datasets: {ACTIVE_DATASETS} | Paliers: {FRACTIONS}")
    print(f"Batch size adaptatif: clamp(train_size // {MIN_UPDATES_PER_EPOCH}, "
          f"{MIN_BATCH_SIZE}, {MAX_BATCH_SIZE})")

    total_runs = len(ACTIVE_DATASETS) * len(FRACTIONS)
    run_idx = 0

    for dataset_name in ACTIVE_DATASETS:
        for fraction in FRACTIONS:
            run_idx += 1
            output_dir = tb.RUNS_ROOT / f"{dataset_name}_{fraction}pct"
            summary_path = output_dir / "run_summary.json"

            pct = 100 * (run_idx - 1) / total_runs
            print(f"\n{'='*70}")
            print(f"[{run_idx}/{total_runs} -- {pct:.0f}%] {dataset_name} ({fraction}%) -- FOCAL-SEUL")
            print(f"{'='*70}")

            if summary_path.exists():
                print(f"  Deja termine (run_summary.json present) -> saute.")
                continue

            start_batch_size = adaptive_batch_size(dataset_name, fraction)
            print(f"  Batch size choisi pour ce run: {start_batch_size}")

            try:
                tb.run_dataset_with_oom_retry(dataset_name, fraction, start_batch_size)
            except Exception:
                print(f"  ERREUR sur {dataset_name} ({fraction}%) -- passage au suivant.")
                traceback.print_exc()
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()

    grand_total = time.time() - grand_t0
    print(f"\n{'='*70}")
    print(f"ABLATION FOCAL-SEUL TERMINEE en {grand_total/60:.1f} min")
    print(f"{'='*70}")

    sys.stdout = sys.__stdout__
    log_file.close()

if __name__ == "__main__":
    main()
