"""
CIF-to-Text Experiment: Convert crystallographic CIF files to natural language descriptions.
This makes CIF content interpretable by BERT models trained on text.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from run_matbench_leaderboard import (
    run_dataset_model_5fold,
    DEFAULT_DATASETS,
    pretokenize_to_npz
)

try:
    from pymatgen.core import Structure
    HAS_PYMATGEN = True
except ImportError:
    HAS_PYMATGEN = False
    print("WARNING: pymatgen not available. CIF-to-text will use fallback to composition string.")


def cif_to_natural_language(cif_string):
    """
    Convert CIF to natural language description.
    
    Returns:
        str: Natural language description of the structure
    """
    if not HAS_PYMATGEN or not cif_string or pd.isna(cif_string):
        return "unknown material"
    
    try:
        struct = Structure.from_str(cif_string, fmt="cif")
        
        # Extract key properties
        comp = struct.composition.reduced_formula
        lattice = struct.lattice
        spacegroup = "unknown"
        
        # Try to get space group (may fail for some structures)
        try:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            sga = SpacegroupAnalyzer(struct)
            spacegroup = sga.get_space_group_symbol()
        except:
            pass
        
        # Build description
        desc_parts = [
            f"Formula: {comp}.",
            f"Crystal system: {lattice.get_wigner_seitz_cell()}." if hasattr(lattice, 'get_wigner_seitz_cell') else "",
            f"Space group: {spacegroup}." if spacegroup != "unknown" else "",
            f"Lattice: a={lattice.a:.3f} Å, b={lattice.b:.3f} Å, c={lattice.c:.3f} Å.",
            f"Angles: alpha={lattice.alpha:.1f}°, beta={lattice.beta:.1f}°, gamma={lattice.gamma:.1f}°.",
            f"Volume: {lattice.volume:.2f} ų.",
            f"Density: {struct.density:.2f} g/cm³.",
        ]
        
        # Add element info
        elements = [str(el) for el in struct.composition.elements]
        desc_parts.append(f"Contains elements: {', '.join(elements)}.")
        
        # Add site info (limited to avoid excessive length)
        if len(struct.sites) <= 20:
            site_desc = []
            for site in struct.sites[:10]:  # Max 10 sites
                site_desc.append(f"{site.specie} at ({site.frac_coords[0]:.2f}, {site.frac_coords[1]:.2f}, {site.frac_coords[2]:.2f})")
            desc_parts.append(f"Sites: {'; '.join(site_desc)}.")
        
        description = " ".join([p for p in desc_parts if p])
        return description
    
    except Exception as e:
        # Fallback: try to extract composition from CIF text
        try:
            struct = Structure.from_str(cif_string, fmt="cif")
            return f"Material with composition {struct.composition.reduced_formula}"
        except:
            return "unknown material structure"


def preprocess_cif_dataset(dataset_cfg, output_csv):
    """
    Preprocess CIF dataset by converting to natural language.
    Saves a new CSV with text_col replaced by descriptions.
    """
    from run_matbench_leaderboard import load_dataset_csv
    
    print(f"Converting CIF to text for {dataset_cfg['name']}...")
    df = load_dataset_csv(dataset_cfg)
    
    text_col = dataset_cfg.get("text_col", "cif_content")
    
    # Check if already text-based (composition)
    if text_col != "cif_content":
        print(f"  Dataset already uses text column '{text_col}', no conversion needed.")
        return dataset_cfg
    
    # Convert CIF to text
    df["text_description"] = df[text_col].apply(lambda x: cif_to_natural_language(x))
    
    # Save to new CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"  Saved text-converted dataset to {output_csv}")
    
    # Return modified config
    new_cfg = dataset_cfg.copy()
    new_cfg["filename"] = str(output_csv)
    new_cfg["text_col"] = "text_description"
    
    return new_cfg


def run_cif_to_text_experiment(dataset_cfg, model_key, args):
    """
    Run experiment with CIF converted to natural language text.
    """
    print(f"\n[CIF-TO-TEXT] Running {dataset_cfg['name']} with {model_key}")
    
    # Preprocess dataset if needed
    processed_csv = args.runs_dir / "processed" / f"{dataset_cfg['name']}_text.csv"
    
    if not processed_csv.exists():
        modified_cfg = preprocess_cif_dataset(dataset_cfg, processed_csv)
    else:
        print(f"Using cached text-converted dataset: {processed_csv}")
        modified_cfg = dataset_cfg.copy()
        modified_cfg["filename"] = str(processed_csv)
        modified_cfg["text_col"] = "text_description"
    
    # Run with modified config
    result = run_dataset_model_5fold(modified_cfg, model_key, args)
    return result


if __name__ == "__main__":
    # Test CIF-to-text conversion
    test_cif = """
data_Fe2O3
_cell_length_a 5.035
_cell_length_b 5.035
_cell_length_c 13.747
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_symmetry_space_group_name_H-M 'R -3 c'
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Fe 0.0000 0.0000 0.3553
O  0.3059 0.0000 0.2500
"""
    
    desc = cif_to_natural_language(test_cif)
    print("Test CIF-to-text conversion:")
    print(desc)
    print("\n" + "="*70)
    
    # Quick experiment test
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\data\Matbench_CSV"))
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_ablation\cif_to_text"))
    parser.add_argument("--folds", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    
    args = parser.parse_args()
    args.ckpt_dir = args.runs_dir / "checkpoints"
    args.npz_root = args.runs_dir / "npz"
    args.batch_size = 8
    args.lr = 3e-4
    args.use_qlora = True
    args.max_len = 512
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
    
    test_ds = [d for d in DEFAULT_DATASETS if d["name"] == "is_metal"][0]
    result = run_cif_to_text_experiment(test_ds, "matscibert", args)
    print("CIF-to-text result:", result)
