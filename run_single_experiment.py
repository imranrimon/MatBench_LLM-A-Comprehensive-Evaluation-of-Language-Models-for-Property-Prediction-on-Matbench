"""
Single Experiment Runner: Run ONE technique × model × dataset combination.
Called as a subprocess by run_ablation.py for CUDA memory isolation.

Usage:
    python run_single_experiment.py --technique baseline --model matscibert --dataset expt_gap --folds 5 --epochs 50
"""

import argparse
import json
import sys
from pathlib import Path

# Import experiment modules
from experiments.baseline import run_baseline_experiment
from experiments.attention_pooling import run_attention_pooling_experiment
from experiments.cif_to_text import run_cif_to_text_experiment
from experiments.chunked_encoding import run_chunked_encoding_experiment
from experiments.domain_pretrain import run_domain_pretrain_experiment

from run_matbench_leaderboard import DEFAULT_DATASETS, MODEL_NAMES

TECHNIQUE_MAP = {
    "baseline": run_baseline_experiment,
    "attention_pooling_mean": lambda ds, m, a: run_attention_pooling_experiment(ds, m, a, "mean"),
    "attention_pooling_learned": lambda ds, m, a: run_attention_pooling_experiment(ds, m, a, "attention"),
    "cif_to_text": run_cif_to_text_experiment,
    "chunked_encoding": lambda ds, m, a: run_chunked_encoding_experiment(ds, m, a, 3, "attention"),
    "domain_pretrain": lambda ds, m, a: run_domain_pretrain_experiment(ds, m, a, 3),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run a single ablation experiment")
    parser.add_argument("--technique", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    
    # Training config
    parser.add_argument("--data_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\data\Matbench_CSV"))
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_ablation"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    
    return parser.parse_args()


def build_experiment_args(base_args):
    """Build args object for a specific experiment."""
    args = argparse.Namespace(**vars(base_args))
    
    # Set experiment-specific paths
    args.runs_dir = base_args.runs_dir / base_args.technique / base_args.model
    args.ckpt_dir = args.runs_dir / "checkpoints"
    args.npz_root = args.runs_dir / "npz"
    
    # Create directories
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.npz_root.mkdir(parents=True, exist_ok=True)
    
    # Set standard args
    args.pin_memory = True
    args.warmup_ratio = 0.06
    args.grad_clip = 1.0
    args.num_workers = 0
    args.patience = 10
    args.seed = 42
    args.use_numeric = True
    args.use_lora = True
    args.use_qlora = False  # Changed to False: BNB 4-bit quantization is fatally unstable on Windows for some classification tasks. Standard LoRA is fine for BERT sizes.
    args.debug = False
    
    return args


def main():
    base_args = parse_args()
    
    technique = base_args.technique
    model_key = base_args.model
    ds_name = base_args.dataset
    
    # Find dataset config
    dataset_cfg = None
    for d in DEFAULT_DATASETS:
        if d["name"] == ds_name:
            dataset_cfg = d
            break
    
    if dataset_cfg is None:
        print(f"ERROR: Dataset '{ds_name}' not found")
        sys.exit(1)
    
    if technique not in TECHNIQUE_MAP:
        print(f"ERROR: Technique '{technique}' not found")
        sys.exit(1)
    
    if model_key not in MODEL_NAMES:
        print(f"ERROR: Model '{model_key}' not found")
        sys.exit(1)
    
    # Build args
    exp_args = build_experiment_args(base_args)
    
    # Check if already done
    result_file = (base_args.runs_dir / technique / model_key / 
                  f"{ds_name}__{model_key}__agg_5fold.json")
    
    if result_file.exists():
        print(f"SKIP: Already exists: {result_file}")
        sys.exit(0)
    
    # Run experiment
    print(f"\n[{technique}] Running {ds_name} with {model_key}\n")
    
    run_fn = TECHNIQUE_MAP[technique]
    result = run_fn(dataset_cfg, model_key, exp_args)
    
    print(f"\nSUCCESS: {json.dumps(result.get('agg_metrics', {}), indent=2)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
