"""
Chunked Encoding Experiment: Split CIF into multiple chunks for hierarchical encoding.
This overcomes the 512-token limitation by processing different CIF sections separately.
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
import re

sys.path.insert(0, str(Path(__file__).parent.parent))

from run_matbench_leaderboard import (
    HybridEncoderHeadQLoRA,
    run_dataset_model_5fold,
    DEFAULT_DATASETS,
    NpzDataset
)


def split_cif_into_chunks(cif_text, num_chunks=3):
    """
    Split CIF file into semantic chunks:
    1. Header + Lattice parameters
    2. Symmetry + Space group info
    3. Atomic positions
    
    Returns:
        list of str: CIF chunks
    """
    if not cif_text or len(cif_text) < 50:
        # Too short, duplicate across chunks
        return [cif_text] * num_chunks
    
    lines = cif_text.split('\n')
    
    # Identify section boundaries
    lattice_keywords = ['_cell_length', '_cell_angle']
    symmetry_keywords = ['_symmetry', '_space_group']
    atom_keywords = ['loop_', '_atom_site']
    
    lattice_lines = []
    symmetry_lines = []
    atom_lines = []
    header_lines = []
    
    in_loop = False
    for line in lines:
        line_lower = line.lower()
        
        if any(kw in line_lower for kw in lattice_keywords):
            lattice_lines.append(line)
        elif any(kw in line_lower for kw in symmetry_keywords):
            symmetry_lines.append(line)
        elif 'loop_' in line_lower:
            in_loop = True
            atom_lines.append(line)
        elif in_loop or any(kw in line_lower for kw in atom_keywords):
            atom_lines.append(line)
        elif line.strip() and not line.startswith('#'):
            header_lines.append(line)
    
    # Construct chunks
    chunk1 = '\n'.join(header_lines + lattice_lines)
    chunk2 = '\n'.join(symmetry_lines)
    chunk3 = '\n'.join(atom_lines)
    
    # Fallback: if chunking failed, split by length
    chunks = [chunk1, chunk2, chunk3]
    chunks = [c if c.strip() else cif_text for c in chunks]
    
    return chunks


class ChunkedHybridEncoder(HybridEncoderHeadQLoRA):
    """
    Encoder that processes multiple CIF chunks and pools them.
    """
    def __init__(self, num_chunks=3, chunk_pooling="attention", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_chunks = num_chunks
        self.chunk_pooling = chunk_pooling
        
        if chunk_pooling == "attention":
            hidden_size = self.encoder.config.hidden_size
            self.chunk_attention = nn.Linear(hidden_size, 1)
    
    def forward(self, enc_inputs_list, x_num=None):
        """
        Forward pass with multiple chunks.
        
        Args:
            enc_inputs_list: List of tokenized chunks or single enc_inputs dict
            x_num: Numeric features
        """
        # Handle single input (backward compatibility)
        if isinstance(enc_inputs_list, dict):
            return super().forward(enc_inputs_list, x_num)
        
        # Process each chunk
        chunk_embeddings = []
        for enc_inputs in enc_inputs_list:
            outputs = self.encoder(**enc_inputs)
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                h = outputs.pooler_output
            else:
                h = outputs.last_hidden_state[:, 0, :]
            chunk_embeddings.append(h)
        
        # Pool chunks
        chunk_stack = torch.stack(chunk_embeddings, dim=1)  # (batch, num_chunks, hidden)
        
        if self.chunk_pooling == "mean":
            h = chunk_stack.mean(dim=1)
        elif self.chunk_pooling == "attention":
            # Learned attention over chunks
            attn_scores = self.chunk_attention(chunk_stack).squeeze(-1)  # (batch, num_chunks)
            attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(1)  # (batch, 1, num_chunks)
            h = torch.bmm(attn_weights, chunk_stack).squeeze(1)  # (batch, hidden)
        else:  # "max"
            h = chunk_stack.max(dim=1)[0]
        
        # Continue with standard head
        if self.use_num and x_num is not None and x_num.numel() > 0:
            x = self.ln_num(x_num)
            x = self.num_proj(x)
            h = torch.cat([h, x], dim=1)
        
        h = self.fuse(h)
        y = self.head(h)
        
        if self.task_type == "regression":
            y = y.squeeze(-1)
        return y


class ChunkedNpzDataset(NpzDataset):
    """
    Modified dataset that loads multiple chunks per sample.
    """
    def __init__(self, num_chunks=3, *args, **kwargs):
        self.num_chunks = num_chunks
        super().__init__(*args, **kwargs)
    
    def __getitem__(self, idx):
        # Load chunks (assuming they're stored as chunk0, chunk1, chunk2 in npz)
        chunk_inputs = []
        for i in range(self.num_chunks):
            chunk_key = f"chunk{i}"
            if chunk_key in self.npz_data:
                enc = {
                    "input_ids": torch.from_numpy(self.npz_data[f"{chunk_key}_input_ids"][idx]),
                    "attention_mask": torch.from_numpy(self.npz_data[f"{chunk_key}_attention_mask"][idx]),
                }
                if f"{chunk_key}_token_type_ids" in self.npz_data:
                    enc["token_type_ids"] = torch.from_numpy(self.npz_data[f"{chunk_key}_token_type_ids"][idx])
                chunk_inputs.append(enc)
        
        # Fallback: if no chunks, load standard
        if not chunk_inputs:
            enc, x_num, target = super().__getitem__(idx)
            return [enc] * self.num_chunks, x_num, target
        
        # Load numeric and target
        x_num = torch.from_numpy(self.numeric_features[idx]) if self.use_numeric else torch.tensor([])
        target = torch.tensor(self.targets[idx])
        
        return chunk_inputs, x_num, target


def run_chunked_encoding_experiment(dataset_cfg, model_key, args, num_chunks=3, chunk_pooling="attention"):
    """
    Run experiment with chunked CIF encoding.
    
    Args:
        num_chunks: Number of chunks to split CIF into
        chunk_pooling: "mean", "attention", or "max"
    """
    print(f"\n[CHUNKED-ENCODING] Running {dataset_cfg['name']} with {model_key}")
    print(f"  Chunks: {num_chunks}, Pooling: {chunk_pooling}")
    
    # NOTE: This requires preprocessing CIFs into chunks and saving to NPZ
    # For now, this is a placeholder that falls back to baseline
    # Full implementation requires modifying pretokenize_to_npz to handle chunking
    
    print("  WARNING: Chunked encoding requires custom preprocessing.")
    print("  Falling back to baseline for now. Implement chunk preprocessing to enable.")
    
    from experiments.baseline import run_baseline_experiment
    return run_baseline_experiment(dataset_cfg, model_key, args)


if __name__ == "__main__":
    # Test chunking
    test_cif = """
data_test
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'Pm-3m'
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Fe 0.0 0.0 0.0
O 0.5 0.5 0.5
"""
    
    chunks = split_cif_into_chunks(test_cif, num_chunks=3)
    print("Test CIF chunking:")
    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i+1} ---")
        print(chunk[:200])  # Show first 200 chars
