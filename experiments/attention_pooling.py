"""
Attention Pooling Experiment: Replace CLS token with mean or learned attention pooling.
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
import copy

sys.path.insert(0, str(Path(__file__).parent.parent))

from run_matbench_leaderboard import (
    HybridEncoderHeadQLoRA,
    run_dataset_model_5fold,
    DEFAULT_DATASETS
)


class AttentionPooledEncoder(HybridEncoderHeadQLoRA):
    """
    Modified encoder using attention or mean pooling instead of CLS token.
    """
    def __init__(self, pooling_type="mean", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pooling_type = pooling_type
        
        if pooling_type == "attention":
            # Learnable attention pooling
            hidden_size = self.encoder.config.hidden_size
            self.attention_query = nn.Parameter(torch.randn(1, hidden_size))
            self.attention_proj = nn.Linear(hidden_size, 1)
    
    def forward(self, enc_inputs, x_num=None):
        """Override forward to use custom pooling."""
        outputs = self.encoder(**enc_inputs)
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden)
        
        # Apply pooling strategy
        if self.pooling_type == "mean":
            # Mean pooling over all tokens
            attention_mask = enc_inputs.get("attention_mask", None)
            if attention_mask is not None:
                # Mask out padding tokens
                mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                h = sum_hidden / sum_mask
            else:
                h = hidden_states.mean(dim=1)
        
        elif self.pooling_type == "attention":
            # Learned attention pooling
            attn_scores = self.attention_proj(hidden_states).squeeze(-1)  # (batch, seq_len)
            attention_mask = enc_inputs.get("attention_mask", None)
            if attention_mask is not None:
                attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e9)
            attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(1)  # (batch, 1, seq_len)
            h = torch.bmm(attn_weights, hidden_states).squeeze(1)  # (batch, hidden)
        
        else:  # "cls" fallback
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                h = outputs.pooler_output
            else:
                h = hidden_states[:, 0, :]
        
        # Rest is same as parent
        if self.use_num and x_num is not None and x_num.numel() > 0:
            x = self.ln_num(x_num)
            x = self.num_proj(x)
            h = torch.cat([h, x], dim=1)
        
        h = self.fuse(h)
        y = self.head(h)
        
        if self.task_type == "regression":
            y = y.squeeze(-1)
        return y


def run_attention_pooling_experiment(dataset_cfg, model_key, args, pooling_type="mean"):
    """
    Run experiment with attention/mean pooling instead of CLS.
    
    Args:
        pooling_type: "mean" or "attention"
    """
    print(f"\n[ATTENTION-POOLING-{pooling_type.upper()}] Running {dataset_cfg['name']} with {model_key}")
    
    # Monkey-patch HybridEncoderHeadQLoRA to use AttentionPooledEncoder
    import run_matbench_leaderboard
    original_class = run_matbench_leaderboard.HybridEncoderHeadQLoRA
    
    # Create wrapper that injects pooling_type
    class PoolingWrapper(AttentionPooledEncoder):
        def __init__(self, *args, **kwargs):
            kwargs['pooling_type'] = pooling_type
            super().__init__(*args, **kwargs)
    
    run_matbench_leaderboard.HybridEncoderHeadQLoRA = PoolingWrapper
    
    try:
        result = run_dataset_model_5fold(dataset_cfg, model_key, args)
    finally:
        # Restore original
        run_matbench_leaderboard.HybridEncoderHeadQLoRA = original_class
    
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\data\Matbench_CSV"))
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_ablation\attention_pooling"))
    parser.add_argument("--pooling_type", choices=["mean", "attention"], default="mean")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--use_qlora", action="store_true", default=True)
    parser.add_argument("--max_len", type=int, default=512)
    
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
    args.models = ["matscibert"]
    
    test_ds = [d for d in DEFAULT_DATASETS if d["name"] == "expt_gap"][0]
    result = run_attention_pooling_experiment(test_ds, "matscibert", args, pooling_type=args.pooling_type)
    print(f"Attention pooling ({args.pooling_type}) result:", result)
