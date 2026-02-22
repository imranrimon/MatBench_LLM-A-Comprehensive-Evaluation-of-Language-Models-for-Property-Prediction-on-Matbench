"""
Master Ablation Script: Run BERT experiments across techniques and models.
Uses subprocess isolation so each experiment gets a clean CUDA context.

Usage:
    python run_ablation.py --techniques baseline,attention_pooling --models matscibert,roberta-base --datasets expt_gap
    python run_ablation.py --techniques all --models all --datasets all --folds 5 --epochs 50
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

# Import only for metadata (no CUDA loaded in orchestrator)
from run_matbench_leaderboard import DEFAULT_DATASETS, MODEL_NAMES, TOP_10_MODELS


TECHNIQUES = [
    "baseline",
    "attention_pooling_mean",
    "attention_pooling_learned",
    "cif_to_text",
    "chunked_encoding",
    "domain_pretrain",
]


def parse_args():
    parser = argparse.ArgumentParser(description="BERT Ablation Study Framework")
    
    # Experiment selection
    parser.add_argument("--techniques", type=str, default="baseline",
                        help="Comma-separated techniques or 'all'. Options: " + ", ".join(TECHNIQUES))
    parser.add_argument("--models", type=str, default="matscibert",
                        help="Comma-separated model keys, 'all', or 'top10'. See MODEL_NAMES dict.")
    parser.add_argument("--datasets", type=str, default="expt_gap",
                        help="Comma-separated dataset names or 'all'.")
    
    # Training config
    parser.add_argument("--data_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\data\Matbench_CSV"))
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_ablation"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    
    # Experiment control
    parser.add_argument("--skip_existing", action="store_true", 
                        help="Skip experiments that already have results")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print experiment plan without executing")
    
    return parser.parse_args()


def run_ablation_study(base_args):
    """Execute ablation study using subprocess isolation for each experiment."""
    
    # Parse selections
    if base_args.techniques == "all":
        techniques = list(TECHNIQUES)
    else:
        techniques = [t.strip() for t in base_args.techniques.split(",")]
    
    if base_args.models == "all":
        models = list(MODEL_NAMES.keys())
    elif base_args.models == "top10":
        models = list(TOP_10_MODELS)
    else:
        models = [m.strip() for m in base_args.models.split(",")]
    
    if base_args.datasets == "all":
        datasets = [d["name"] for d in DEFAULT_DATASETS]
    else:
        datasets = [d.strip() for d in base_args.datasets.split(",")]
    
    # Build experiment plan
    experiments = []
    for technique in techniques:
        for model_key in models:
            for ds_name in datasets:
                experiments.append((technique, model_key, ds_name))
    
    total = len(experiments)
    print(f"\n{'='*80}")
    print(f"ABLATION STUDY PLAN")
    print(f"{'='*80}")
    print(f"  Techniques: {techniques}")
    print(f"  Models:     {models}")
    print(f"  Datasets:   {datasets}")
    print(f"  Total experiments: {total}")
    print(f"  Subprocess isolation: ENABLED (each experiment gets clean CUDA context)")
    print(f"{'='*80}\n")
    
    if base_args.dry_run:
        for i, (tech, model, ds) in enumerate(experiments, 1):
            print(f"  [{i:4d}/{total}] {tech} × {model} × {ds}")
        print(f"\nDry run complete. {total} experiments planned.")
        return
    
    # Track results
    results_file = base_args.runs_dir / "ablation_results_final.json"
    results = {}
    successes = 0
    failures = 0
    skipped = 0
    
    for i, (technique, model_key, ds_name) in enumerate(experiments, 1):
        print(f"\n{'='*80}")
        print(f"Experiment {i}/{total}: [{technique}] × [{model_key}] × [{ds_name}]")
        print(f"{'='*80}")
        
        # Check if already done
        result_file = (base_args.runs_dir / technique / model_key / 
                      f"{ds_name}__{model_key}__agg_5fold.json")
        
        if base_args.skip_existing and result_file.exists():
            print(f"  ⏭ SKIP: Already exists")
            skipped += 1
            
            # Load existing result for tracking
            try:
                with open(result_file) as f:
                    data = json.load(f)
                results.setdefault(technique, {}).setdefault(model_key, {})[ds_name] = data
            except Exception:
                pass
            continue
        
        # Auto-retry loop for OOM recovery
        current_batch_size = base_args.batch_size
        current_grad_accum = base_args.gradient_accumulation_steps
        max_retries = 2
        
        for attempt in range(max_retries + 1):
            # Build subprocess command
            cmd = [
                sys.executable, "run_single_experiment.py",
                "--technique", technique,
                "--model", model_key,
                "--dataset", ds_name,
                "--data_dir", str(base_args.data_dir),
                "--runs_dir", str(base_args.runs_dir),
                "--folds", str(base_args.folds),
                "--epochs", str(base_args.epochs),
                "--batch_size", str(current_batch_size),
                "--lr", str(base_args.lr),
                "--max_len", str(base_args.max_len),
                "--gradient_accumulation_steps", str(current_grad_accum),
            ]
            
            if attempt > 0:
                print(f"  ⚠ Retry {attempt}/{max_retries}: Reduced batch size {current_batch_size}, Grad accum {current_grad_accum}")
            
            start_time = time.time()
            
            try:
                # Run as subprocess — CUDA memory fully freed on exit
                proc = subprocess.run(
                    cmd,
                    cwd=str(Path(__file__).parent),
                    timeout=86400,  # 24 hour timeout per experiment
                    capture_output=False,  # Show output in real-time
                )
                
                elapsed = time.time() - start_time
                
                if proc.returncode == 0:
                    print(f"  ✓ Success ({elapsed:.0f}s)")
                    successes += 1
                    
                    # Load result
                    if result_file.exists():
                        try:
                            with open(result_file) as f:
                                data = json.load(f)
                            results.setdefault(technique, {}).setdefault(model_key, {})[ds_name] = data
                        except Exception:
                            pass
                    break # Success, exit retry loop
                    
                else:
                    print(f"  ✗ FAILED with exit code {proc.returncode} ({elapsed:.0f}s)")
                    
                    # If this was the last attempt, record failure
                    if attempt == max_retries:
                        failures += 1
                        results.setdefault(technique, {}).setdefault(model_key, {})[ds_name] = {
                            "error": f"exit_code_{proc.returncode}"
                        }
                    else:
                        # Prepare for retry
                        current_batch_size = max(1, current_batch_size // 2)
                        current_grad_accum = current_grad_accum * 2
            
            except subprocess.TimeoutExpired:
                print(f"  ✗ TIMEOUT (>24 hours)")
                failures += 1
                results.setdefault(technique, {}).setdefault(model_key, {})[ds_name] = {
                    "error": "timeout"
                }
                break # Don't retry on timeout
                
            except Exception as e:
                print(f"  ✗ ERROR: {e}")
                failures += 1
                results.setdefault(technique, {}).setdefault(model_key, {})[ds_name] = {
                    "error": str(e)
                }
                break # Don't retry on generic python error
        
        # Save partial results after each experiment
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        # Progress report
        done = successes + failures + skipped
        print(f"\n  Progress: {done}/{total} | ✓ {successes} | ✗ {failures} | ⏭ {skipped}")
    
    # Final summary
    print(f"\n{'='*80}")
    print(f"ABLATION STUDY COMPLETE")
    print(f"{'='*80}")
    print(f"  Total:     {total}")
    print(f"  Successes: {successes}")
    print(f"  Failures:  {failures}")
    print(f"  Skipped:   {skipped}")
    print(f"  Results:   {results_file}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    args = parse_args()
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    run_ablation_study(args)
