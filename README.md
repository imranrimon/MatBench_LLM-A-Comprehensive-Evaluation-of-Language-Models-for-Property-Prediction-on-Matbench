# MatBench_LLM: A Comprehensive Evaluation of Language Models for Property Prediction on Matbench

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

**MatBench_LLM** is a robust framework designed to systematically evaluate and overcome the limitations of Small Language Models (SLMs) and foundational text models (like BERT, RoBERTa, MatSciBERT, MatBERT) on the **Matbench** materials science dataset. 

This repository houses a comprehensive ablation study investigating how different structural encoding strategies—such as Hierarchical Chunking, CIF-to-Text natural language translation, and Attention Pooling—impact the predictive performance of Language Models on crystallographic data constraints like the 512-token limit.

## 🚀 Key Features

*   **Modular Ablation Framework**: Easily mix and match techniques (Baseline, CIF-to-Text, Chunked Encoding, Attention Pooling) across multiple foundational models and datasets.
*   **Broad Model Support**: Out-of-the-box support for materials-specific models (`m3rg-iitd/matscibert`, `alan-yahya/MatBERT`) and general-purpose models (`roberta-base`, `scibert`, `deberta-v3`).
*   **Hardware Optimized**: Built to run on consumer hardware with intelligent fallbacks, mixed-precision (FP16) stability guards, robust OOM auto-recovery, and dynamic batch sizing.
*   **Subprocess Isolation**: Prevents cascading CUDA memory fragmentation during massive, multi-day benchmark suites.

## 📂 Project Structure

```text
Materials_LLM/
├── run_ablation.py              # Master orchestration script for the ablation study
├── run_single_experiment.py     # Subprocess runner ensuring clean CUDA state per run
├── run_matbench_leaderboard.py  # Core training loop, K-Fold CV, and model definitions
├── experiments/                 # Modular technique implementations
│   ├── baseline.py              # Standard 512-token CLS pooling
│   ├── cif_to_text.py           # Natural language structural descriptions
│   ├── chunked_encoding.py      # Multi-branch hierarchical encoding for large CIFs
│   ├── attention_pooling.py     # Learnable attention over token sequences
│   └── domain_pretrain.py       # Domain-adaptive MLM pre-training
├── scripts/                     # Helper scripts 
│   └── compare_ablations.py     # Aggregates results into comparative pivot tables
├── data/                        # Matbench datasets (auto-downloaded)
└── runs_ablation/               # Saved checkpoints, metrics, and token caches
```

## 🛠️ Installation

```bash
git clone https://github.com/imranrimon/MatBench_LLM-A-Comprehensive-Evaluation-of-Language-Models-for-Property-Prediction-on-Matbench.git
cd MatBench_LLM-A-Comprehensive-Evaluation-of-Language-Models-for-Property-Prediction-on-Matbench

conda create -n matllm python=3.10
conda activate matllm
pip install -r requirements.txt
```

## 📊 Usage

**Run the Full Ablation Study**
Executes all combinations of techniques, models, and datasets. Includes automatic timeout handling and OOM recovery.
```bash
python run_ablation.py --techniques all --models all --datasets all --folds 5 --epochs 50 --skip_existing
```

**Run a Specific Setup**
Test specific models and techniques on a single dataset:
```bash
python run_ablation.py --techniques baseline,cif_to_text --models matscibert,roberta-base --datasets expt_gap --folds 5 --epochs 50
```

**Analyze Results**
After experiments conclude, aggregate the output metrics into a comparison table:
```bash
python scripts/compare_ablations.py
```

## ⚙️ Methodology Highlight: Overcoming the Token Limit

A major bottleneck for LLMs in materials science is the generic 512-token limit of BERT architectures, which truncates complex CIF strings. This framework explores:
1.  **CIF-to-Text:** Converting rigid CIF formats into descriptive English sentences using `pymatgen`, allowing the text-encoder to leverage its natural language understanding.
2.  **Chunked Encoding:** Splitting large CIFs into 3 contiguous chunks (Lattice, Symmetry, Coordinates), encoding them independently, and fusing representations.
3.  **Learnable Pooling:** Replacing the default `[CLS]` token with an attention-weighted mean of all tokens to better capture scattered structural motifs.

---
*Created for rigorous benchmarking and formal evaluation of Language Models in Materials Informatics.*
