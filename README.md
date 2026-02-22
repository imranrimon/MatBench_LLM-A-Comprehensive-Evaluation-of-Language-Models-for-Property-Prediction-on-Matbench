# MatBench_LLM-A-Comprehensive-Evaluation-of-Language-Models-for-Property-Prediction-on-Matbench

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

This project provides a comprehensive and modular ablation study framework for evaluating foundational Language Models (like MatSciBERT, RoBERTa, Longformer, etc.) on the Matbench materials science dataset. It systematically explores tokenization limits and crystallographic representation strategies (e.g., hierarchical chunking, CIF-to-Text conversion, and attention pooling).

## Features
- **Extensive Model Support:** Effortlessly test multiple architectures from standard BERT to Longformer and specialized material models.
- **Robust Out-of-Memory (OOM) Protection:** Includes OS-level subprocess isolation, automatic batch size reduction, and mixed-precision Fallbacks.
- **Smart Caching:** Automatically caches tokenized datasets (`.npz`) per fold and model, accelerating iterative testing.
- **Experiment Modularity:** Easily add or remove encoding techniques (CIF-to-Text, chunked encoding, domain adaptive pre-training) in the `experiments/` directory.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/imranrimon/MatBench_LLM-A-Comprehensive-Evaluation-of-Language-Models-for-Property-Prediction-on-Matbench.git
    cd MatBench_LLM-A-Comprehensive-Evaluation-of-Language-Models-for-Property-Prediction-on-Matbench
    ```

2.  **Create a conda environment:**
    ```bash
    conda create -n matllm python=3.10
    conda activate matllm
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

**Run the Full Ablation Study:**
```bash
python run_ablation.py --techniques all --models all --datasets all --folds 5 --epochs 50 --skip_existing
```

**Run a specific task (e.g., band gap with a specific model):**
```bash
python run_single_experiment.py --technique baseline --model matscibert --dataset expt_gap --folds 5
```

## Structure
- `run_ablation.py`: Master orchestrator for parallel/sequential ablation experiments.
- `run_single_experiment.py`: Subprocess worker to isolate CUDA environments and memory.
- `experiments/`: Custom techniques (Baseline, Attention Pooling, CIF-to-Text, Chunked Encoding).
- `scripts/`: Helpers like `compare_ablations.py` to aggregate results into analytical CSVs.
- `data/`: Matbench CSV files (auto-generated or placed manually).

## Results
Please refer to the generated `ablation_comparison.csv` for aggregate results and metrics across tasks.
