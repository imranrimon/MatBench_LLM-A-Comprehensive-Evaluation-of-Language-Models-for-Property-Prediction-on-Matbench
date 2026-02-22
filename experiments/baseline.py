"""
Baseline Experiment: Standard BERT encoding with CLS pooling (512 tokens).
This is the current approach used in run_matbench_leaderboard.py.
"""

from pathlib import Path
import sys

# Import from parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from run_matbench_leaderboard import (
    run_dataset_model_5fold,
    DEFAULT_DATASETS,
    MODEL_NAMES
)

def run_baseline_experiment(dataset_cfg, model_key, args):
    """
    Run baseline experiment (no modifications).
    Uses standard BERT with CLS pooling and 512 max tokens.
    """
    print(f"\n[BASELINE] Running {dataset_cfg['name']} with {model_key}")
    return run_dataset_model_5fold(dataset_cfg, model_key, args)


if __name__ == "__main__":
    # Quick test
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\data\Matbench_CSV"))
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_ablation\baseline"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--use_qlora", action="store_true", default=True)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--models", nargs="+", default=["matscibert"])
    
    args = parser.parse_args()
    args.ckpt_dir = args.runs_dir / "checkpoints"
    args.npz_root = args.runs_dir / "npz"
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.npz_root.mkdir(parents=True, exist_ok=True)
    args.pin_memory = True
    args.warmup_ratio = 0.06
    args.grad_clip = 1.0
    args.gradient_accumulation_steps = 4
    args.num_workers = 0
    args.patience = 10
    args.seed = 42
    args.use_numeric = True
    args.use_lora = True
    args.debug = False
    
    # Test on one dataset
    test_ds = [d for d in DEFAULT_DATASETS if d["name"] == "expt_gap"][0]
    result = run_baseline_experiment(test_ds, "matscibert", args)
    print("Baseline test result:", result)
