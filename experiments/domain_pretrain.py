"""
Domain-Adaptive Pre-Training: Fine-tune BERT on CIF corpus using MLM before downstream tasks.
This adapts the model to understand crystallographic notation better.
"""

from pathlib import Path
import sys
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).parent.parent))


def collect_cif_corpus(data_dir, max_samples=10000):
    """
    Collect CIF files from Matbench datasets for MLM training.
    
    Returns:
        list of str: CIF texts
    """
    import pandas as pd
    
    cif_texts = []
    data_dir = Path(data_dir)
    
    # Gather all CIF files from datasets
    for csv_file in data_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv_file)
            if "cif_content" in df.columns:
                texts = df["cif_content"].dropna().astype(str).tolist()
                cif_texts.extend(texts)
                print(f"  Collected {len(texts)} CIFs from {csv_file.name}")
        except Exception as e:
            print(f"  Skipping {csv_file.name}: {e}")
    
    # Limit corpus size
    if len(cif_texts) > max_samples:
        import random
        random.shuffle(cif_texts)
        cif_texts = cif_texts[:max_samples]
    
    print(f"Total CIF corpus: {len(cif_texts)} samples")
    return cif_texts


def pretrain_on_cif_corpus(model_name, cif_corpus, output_dir, epochs=3, batch_size=8):
    """
    Pre-train BERT model on CIF corpus using Masked Language Modeling.
    
    Args:
        model_name: HuggingFace model identifier
        cif_corpus: List of CIF text strings
        output_dir: Where to save adapted model
        epochs: Number of MLM epochs
        batch_size: Training batch size
    
    Returns:
        Path to saved model
    """
    print(f"\n[DOMAIN-PRETRAIN] Adapting {model_name} on {len(cif_corpus)} CIF samples...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer and model for MLM
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    
    # Tokenize corpus
    print("Tokenizing corpus...")
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=512,
            return_special_tokens_mask=True
        )
    
    dataset = Dataset.from_dict({"text": cif_corpus})
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing CIF corpus"
    )
    
    # Data collator for MLM (randomly masks 15% of tokens)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        save_steps=500,
        save_total_limit=2,
        logging_steps=100,
        learning_rate=5e-5,
        weight_decay=0.01,
        warmup_steps=100,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("Starting MLM pre-training...")
    trainer.train()
    
    # Save adapted model
    final_model_path = output_dir / "adapted_model"
    model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    
    print(f"Adapted model saved to: {final_model_path}")
    return final_model_path


def run_domain_pretrain_experiment(dataset_cfg, model_key, args, pretrain_epochs=3):
    """
    Run experiment with domain-adapted BERT model.
    
    This first adapts the model on CIF corpus, then runs downstream task.
    """
    print(f"\n[DOMAIN-PRETRAIN] Running {dataset_cfg['name']} with {model_key}")
    
    from run_matbench_leaderboard import MODEL_NAMES, run_dataset_model_5fold
    
    base_model_name = MODEL_NAMES[model_key]
    adapted_model_path = args.runs_dir / "pretrained" / f"{model_key}_cif_adapted"
    
    # Check if already pre-trained
    if not (adapted_model_path / "config.json").exists():
        print(f"Pre-training {model_key} on CIF corpus...")
        cif_corpus = collect_cif_corpus(args.data_dir, max_samples=10000)
        
        if len(cif_corpus) < 100:
            print("WARNING: CIF corpus too small, skipping pre-training.")
            return run_dataset_model_5fold(dataset_cfg, model_key, args)
        
        pretrain_on_cif_corpus(
            base_model_name,
            cif_corpus,
            adapted_model_path.parent,
            epochs=pretrain_epochs,
            batch_size=8
        )
    else:
        print(f"Using cached adapted model: {adapted_model_path}")
    
    # Temporarily modify MODEL_NAMES to use adapted model
    import run_matbench_leaderboard
    original_name = run_matbench_leaderboard.MODEL_NAMES[model_key]
    run_matbench_leaderboard.MODEL_NAMES[model_key] = str(adapted_model_path)
    
    try:
        # Run downstream task with adapted model
        result = run_dataset_model_5fold(dataset_cfg, model_key, args)
    finally:
        # Restore original
        run_matbench_leaderboard.MODEL_NAMES[model_key] = original_name
    
    return result


if __name__ == "__main__":
    # Test corpus collection
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\data\Matbench_CSV"))
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_ablation\domain_pretrain"))
    parser.add_argument("--pretrain_epochs", type=int, default=1)
    parser.add_argument("--pretrain_only", action="store_true", help="Only run pre-training, don't run downstream task")
    
    args = parser.parse_args()
    
    if args.pretrain_only:
        # Just test pre-training
        from run_matbench_leaderboard import MODEL_NAMES
        cif_corpus = collect_cif_corpus(args.data_dir, max_samples=1000)
        pretrain_on_cif_corpus(
            MODEL_NAMES["matscibert"],
            cif_corpus,
            args.runs_dir / "pretrained" / "matscibert_cif_adapted",
            epochs=args.pretrain_epochs,
            batch_size=8
        )
    else:
        # Full experiment
        from run_matbench_leaderboard import DEFAULT_DATASETS
        args.ckpt_dir = args.runs_dir / "checkpoints"
        args.npz_root = args.runs_dir / "npz"
        args.batch_size = 8
        args.lr = 3e-4
        args.use_qlora = True
        args.max_len = 512
        args.folds = 1
        args.epochs = 2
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
        
        test_ds = [d for d in DEFAULT_DATASETS if d["name"] == "expt_gap"][0]
        result = run_domain_pretrain_experiment(test_ds, "matscibert", args, pretrain_epochs=args.pretrain_epochs)
        print("Domain pre-train result:", result)
