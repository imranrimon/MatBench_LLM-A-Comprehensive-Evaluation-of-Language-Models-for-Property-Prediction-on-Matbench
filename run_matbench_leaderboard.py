
import os, json, random, argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import gc
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup, BitsAndBytesConfig
from tqdm.auto import tqdm

try:
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    print("WARNING: 'peft' not installed. LoRA will be disabled.")


try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False
    print("WARNING: 'bitsandbytes' not installed. QLoRA will be disabled.")

# ---------------- Config Defaults ----------------
DEFAULT_DATASETS = [
    dict(name="dielectric", filename="matbench_dielectric.csv", task="regression", text_col="cif_content", target_col="label"),
    dict(name="elastic_G", filename="matbench_elasticity_log10(G_VRH).csv", task="regression", text_col="cif_content", target_col="label"),
    dict(name="elastic_K", filename="matbench_elasticity_log10(K_VRH).csv", task="regression", text_col="cif_content", target_col="label"),
    dict(name="phonon", filename="matbench_phonon.csv", task="regression", text_col="cif_content", target_col="label"),
    dict(name="jdft2d", filename="matbench_jdft2d.csv", task="regression", text_col="cif_content", target_col="label"),
    dict(name="expt_gap", filename="matbench_expt_gap.csv", task="regression", text_col="composition", target_col="gap expt"),
    dict(name="steels", filename="matbench_steels.csv", task="regression", text_col="composition", target_col="yield strength"),
    dict(name="is_metal", filename="matbench_is_metal.csv", task="classification", text_col="cif_content", target_col="is_metal"),
    dict(name="expt_is_metal", filename="matbench_expt_is_metal.csv", task="classification", text_col="mat_name", target_col="expt_is_metal"),
    dict(name="glass", filename="materials_glass_data.csv", task="classification", text_col="mat_name", target_col="is_glass"),
    dict(name="perovskites", filename="matbench_perovskites.csv", task="regression", text_col="cif_content", target_col="label"),
]

MODEL_NAMES = {
    # Materials Science BERT
    "matbert": "alan-yahya/MatBERT",
    "matscibert": "m3rg-iitd/matscibert",
    "materialsbert": "pranav-s/MaterialsBERT",
    
    # General Scientific BERT
    "scibert": "allenai/scibert_scivocab_uncased",
    "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    "biolinkbert": "michiyasunaga/BioLinkBERT-base",
    
    # Standard BERT Variants
    "bert-base": "bert-base-uncased",
    "bert-large": "bert-large-uncased",
    
    # RoBERTa (1024 context)
    "roberta-base": "roberta-base",
    "roberta-large": "roberta-large",
    "distilroberta": "distilroberta-base",
    
    # DeBERTa (Improved architecture)
    "deberta-base": "microsoft/deberta-base",
    "deberta-v3-base": "microsoft/deberta-v3-base",
    "deberta-v3-large": "microsoft/deberta-v3-large",
    
    # Long-Context Models
    "longformer": "allenai/longformer-base-4096",
    "bigbird": "google/bigbird-roberta-base",
    
    # Chemistry-Specific
    "chemberta-mlm": "DeepChem/ChemBERTa-77M-MLM",
    "chemberta-mtr": "DeepChem/ChemBERTa-77M-MTR",
    
    # Efficient Models
    "minilm": "microsoft/MiniLM-L12-H384-uncased",
    "distilbert": "distilbert-base-uncased",
    "tinybert": "huawei-noah/TinyBERT_General_4L_312D",
    "albert-base": "albert-base-v2",
    "electra-base": "google/electra-base-discriminator",
    "electra-small": "google/electra-small-discriminator",
    
    # XLNet (Permutation-based)
    "xlnet-base": "xlnet-base-cased",
}

# Top 10 models recommended for materials property prediction ablation
TOP_10_MODELS = [
    "matscibert",        # 1. Materials science specialist (MUST INCLUDE)
    "deberta-v3-base",   # 2. SOTA architecture, best general performance
    "roberta-large",     # 3. Strong baseline, 1024 context
    "scibert",           # 4. Scientific domain pre-training
    "pubmedbert",        # 5. Scientific literature, beats SciBERT on some tasks
    "longformer",        # 6. Long context (4096) for full CIF files
    "chemberta-mlm",     # 7. Chemistry-specific tokenization
    "bert-base",         # 8. Standard baseline for comparison
    "distilbert",        # 9. Fast & efficient (2x speed for iteration)
    "electra-base",      # 10. Discriminative pre-training (different approach)
]

# ---------------- Utils ----------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_lora_target_modules(model_type):
    if "distilbert" in model_type:
        return ["q_lin", "k_lin", "v_lin", "lin1", "lin2", "out_lin"]
    elif "roberta" in model_type or "bert" in model_type:
        return ["query", "key", "value", "dense"]
    else:
        return ["query", "key", "value"]

def prepare_classification_targets(df: pd.DataFrame, target_col: str):
    cat = df[target_col].astype("category")
    df[target_col] = cat.cat.codes.astype("int64")
    return df, list(cat.cat.categories)

def split_inner_train_val(df_trainval, text_col, target_col, seed, train_ratio=0.80, use_numeric=False):
    # Matbench uses nested CV usually, but standard practice is often just a simple validation split from the training fold
    # We use 80/20 split for inner train/val to maximize training data while keeping standard validation size
    df_trainval = df_trainval.dropna(subset=[text_col, target_col]).reset_index(drop=True)
    feature_cols = [c for c in df_trainval.columns if c not in [text_col, target_col]]
    num_cols = [c for c in feature_cols if np.issubdtype(df_trainval[c].dtype, np.number)]
    train_df, val_df = train_test_split(df_trainval, train_size=train_ratio, random_state=seed, shuffle=True)
    scaler = None
    if use_numeric and num_cols:
        scaler = StandardScaler()
        train_df[num_cols] = scaler.fit_transform(train_df[num_cols].values)
        val_df[num_cols]   = scaler.transform(val_df[num_cols].values)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), num_cols, scaler

def pretokenize_to_npz(train_df, val_df, test_df, text_col, target_col, num_cols, tokenizer, max_len, out_dir: Path, tag: str, use_numeric=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    def encode_and_save(df, split_name):
        path = out_dir / f"{tag}_{split_name}.npz"
        if path.exists():
            print(f"  [Cache] Found existing tokens: {path}")
            return path
            
        texts = df[text_col].astype(str).tolist()
        enc = tokenizer(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="np")
        y = df[target_col].values.astype("float32")
        if use_numeric and num_cols:
            x_num = df[num_cols].values.astype("float32")
        else:
            x_num = None
        path = out_dir / f"{tag}_{split_name}.npz"
        if x_num is not None:
            np.savez_compressed(path, input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], targets=y, x_num=x_num)
        else:
            np.savez_compressed(path, input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], targets=y)
        return path
    return encode_and_save(train_df, "train"), encode_and_save(val_df, "val"), encode_and_save(test_df, "test")

class NpzDataset(Dataset):
    def __init__(self, npz_path: Path, task_type="regression"):
        self.task_type = task_type
        # Load data using context manager and simple local variable to ensure file handle is closed
        # and not stored in the dataset instance, which breaks pickling on Windows.
        with np.load(npz_path, allow_pickle=False) as data:
            self.input_ids = data["input_ids"]
            self.attention_mask = data["attention_mask"]
            self.targets = data["targets"]
            self.has_x_num = "x_num" in data.files
            self.x_num = data["x_num"] if self.has_x_num else None
        if self.task_type == "classification":
            self.targets = self.targets.astype("int64")
    def __len__(self): return len(self.targets)
    def __getitem__(self, idx):
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "targets": torch.tensor(self.targets[idx]),
        }
        if self.has_x_num:
            item["x_num"] = torch.tensor(self.x_num[idx], dtype=torch.float32)
        return item

def make_dataloaders(train_npz, val_npz, test_npz, task_type, batch_size, num_workers, pin_memory):
    train_ds = NpzDataset(train_npz, task_type); val_ds = NpzDataset(val_npz, task_type); test_ds = NpzDataset(test_npz, task_type)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader

# ---------------- Model ----------------
class HybridEncoderHeadQLoRA(nn.Module):
    def __init__(self, encoder_name, task_type="regression", n_classes=None, d_num=0, use_lora=True, use_qlora=False):
        super().__init__(); self.task_type = task_type
        
        # QLoRA Config
        if use_qlora and HAS_BNB:
            # Force QLoRA for ALL models to save memory
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16 # Changed to float16 for stability; bfloat16 can cause CUBLAS errors on non-Ampere GPUs
            )
            self.encoder = AutoModel.from_pretrained(encoder_name, quantization_config=bnb_config)
            self.encoder = prepare_model_for_kbit_training(self.encoder)
        else:
            self.encoder = AutoModel.from_pretrained(encoder_name)
        
        # Enable Gradient Checkpointing for memory efficiency
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            pass # DISABLED for ablation: Causing CUBLAS execution failures on backward pass. RTX 8000 has 48GB VRAM anyway.
            # self.encoder.gradient_checkpointing_enable()
        
        if use_lora and HAS_PEFT:
            target_modules = get_lora_target_modules(self.encoder.config.model_type)
            print(f"LoRA Target Modules for {self.encoder.config.model_type}: {target_modules}")
            cfg = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=16, lora_alpha=32, lora_dropout=0.05,
                             bias="none", target_modules=target_modules)
            try:
                self.encoder = get_peft_model(self.encoder, cfg)
                print("LoRA initialized successfully.")
                self.encoder.print_trainable_parameters()
            except Exception as e:
                print(f"CRITICAL WARNING: LoRA init failed: {e}. Proceeding with full fine-tuning (HIGH MEMORY USAGE).")
        
        hidden_size = self.encoder.config.hidden_size
        in_dim = hidden_size + (d_num if d_num else 0)
        if task_type == "regression":
            self.head = nn.Linear(in_dim, 1)
        else:
            if n_classes is None: raise ValueError("n_classes must be provided for classification.")
            self.head = nn.Linear(in_dim, n_classes)

    def forward(self, enc_inputs, x_num=None):
        outputs = self.encoder(**enc_inputs)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            h = outputs.pooler_output
        else:
            h = outputs.last_hidden_state[:, 0, :] # CLS token
        if x_num is not None:
            h = torch.cat([h, x_num], dim=-1)
        logits = self.head(h)
        return logits.squeeze(-1) if self.task_type == "regression" else logits

# ---------------- Metrics ----------------
def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64); y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_pred - y_true
    mae = np.mean(np.abs(diff)); rmse = np.sqrt(np.mean(diff ** 2)); max_err = np.max(np.abs(diff))
    return {"mae": float(mae), "rmse": float(rmse), "max_error": float(max_err)}

def classification_metrics(y_true, y_pred_probs):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, balanced_accuracy_score
    y_true = np.asarray(y_true, dtype=np.int64); y_pred_probs = np.asarray(y_pred_probs, dtype=np.float64)
    y_pred = np.argmax(y_pred_probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    classes = np.unique(y_true)
    if len(classes) == 2:
        pos_class = classes.max()
        if y_pred_probs.shape[1] > 1:
             pos_idx = int(np.where(classes == pos_class)[0][0])
             if pos_idx >= y_pred_probs.shape[1]: pos_idx = 1 
             rocauc = roc_auc_score(y_true, y_pred_probs[:, pos_idx])
        else:
             rocauc = 0.0 
    else:
        try:
            rocauc = roc_auc_score(y_true, y_pred_probs, multi_class="ovr", average="macro")
        except:
            rocauc = 0.0
    return {"acc": float(acc), "precision_macro": float(p), "recall_macro": float(r),
            "f1_macro": float(f1), "balanced_accuracy": float(bal_acc), "rocauc_macro": float(rocauc)}

# ---------------- Training Loop ----------------
def train_one_experiment(train_loader, val_loader, test_loader, encoder_name, task_type, n_classes, d_num, tag, args, seed):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridEncoderHeadQLoRA(encoder_name=encoder_name, task_type=task_type, n_classes=n_classes, d_num=d_num, use_lora=args.use_lora, use_qlora=args.use_qlora).to(device)
    
    criterion = nn.MSELoss() if task_type == "regression" else nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(args.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    
    best_state, best_val_loss, best_epoch = None, float("inf"), -1
    epochs_no_improve = 0
    
    for epoch in range(1, args.epochs + 1):
        model.train(); train_losses = []
        optimizer.zero_grad() # Initialize gradients
        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"[{tag}] Train {epoch}/{args.epochs}", leave=False)):
            # optimizer.zero_grad() # Moved to accumulation step
            input_ids = batch["input_ids"].to(device); attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].to(device)
            x_num = batch.get("x_num", None)
            if x_num is not None: x_num = x_num.to(device)
            
            enc_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            outputs = model(enc_inputs, x_num=x_num)
            loss = criterion(outputs, targets.float() if task_type=="regression" else targets.long())
            
            if torch.isnan(loss):
                print(f"[{tag}] WARNING: NaN loss detected! Skipping batch.")
                optimizer.zero_grad()
                continue
                
            # Gradient Accumulation
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            
            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                if args.grad_clip is not None: nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step(); scheduler.step()
                optimizer.zero_grad()
                
            train_losses.append(loss.item() * args.gradient_accumulation_steps)
            
            # Aggressive memory cleanup
            del loss, outputs, enc_inputs, targets
            if x_num is not None: del x_num
            
            # Periodic cleanup
            if (batch_idx + 1) % (args.gradient_accumulation_steps * 50) == 0:
                 gc.collect()
                 torch.cuda.empty_cache()
            
        model.eval(); val_losses = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"[{tag}] Val {epoch}/{args.epochs}", leave=False):
                input_ids = batch["input_ids"].to(device); attention_mask = batch["attention_mask"].to(device)
                targets = batch["targets"].to(device)
                x_num = batch.get("x_num", None)
                if x_num is not None: x_num = x_num.to(device)
                
                enc_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
                outputs = model(enc_inputs, x_num=x_num)
                loss = criterion(outputs, targets.float() if task_type=="regression" else targets.long())
                val_losses.append(loss.item())
                del loss, outputs, enc_inputs, targets
            
        # Cleanup after validation
        gc.collect()
        torch.cuda.empty_cache()
                
        train_loss = float(np.mean(train_losses)); val_loss = float(np.mean(val_losses))
        print(f"[{tag}] Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            # Only save trainable parameters (LoRA adapters + head) to avoid QLoRA serialization issues and save RAM
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items() if v.requires_grad}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if args.patience is not None and epochs_no_improve >= args.patience:
                print(f"[{tag}] Early stopping at epoch {epoch}"); break
                
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
        print(f"[{tag}] Loaded best epoch {best_epoch} (val_loss={best_val_loss:.4f})")
        
    ckpt_path = args.ckpt_dir / f"{tag}_best.pt"
    # Save only the best state (trainable params)
    torch.save({"model_state": best_state, "best_epoch": best_epoch}, ckpt_path)
    print(f"[{tag}] Saved best checkpoint -> {ckpt_path}")
    
    model.eval(); all_targets, all_preds = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"[{tag}] Test", leave=False):
            input_ids = batch["input_ids"].to(device); attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].cpu().numpy()
            x_num = batch.get("x_num", None)
            if x_num is not None: x_num = x_num.to(device)
            
            enc_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            outputs = model(enc_inputs, x_num=x_num)
            preds = outputs.cpu().numpy() if task_type=="regression" else torch.softmax(outputs, dim=-1).cpu().numpy()
            all_targets.append(targets); all_preds.append(preds)
            
    all_targets = np.concatenate(all_targets, axis=0); all_preds = np.concatenate(all_preds, axis=0)
    metrics = regression_metrics(all_targets, all_preds) if task_type=="regression" else classification_metrics(all_targets, all_preds)
    metrics["best_epoch"] = int(best_epoch); metrics["best_val_loss"] = float(best_val_loss)
    
    # ---- Critical: Free GPU memory before returning ----
    del model, optimizer, scheduler, criterion, best_state
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{tag}] GPU memory freed.")
    
    return metrics, all_preds, all_targets

# ---------------- Main Driver ----------------
def run_dataset_model_5fold(dataset_cfg, model_key, args):
    model_name = MODEL_NAMES[model_key]
    csv_path = args.data_dir / dataset_cfg["filename"]
    if not csv_path.exists():
        print("Missing file:", csv_path); return {"status": "missing"}
        
    ds_name = dataset_cfg["name"]; task = dataset_cfg["task"]
    text_col = dataset_cfg["text_col"]; target_col = dataset_cfg["target_col"]
    
    print("\n==============================")
    print(f"Dataset: {ds_name} | Model: {model_key} ({model_name})")
    print("==============================")
    
    df = pd.read_csv(csv_path)
    if task == "classification":
        df, class_names = prepare_classification_targets(df, target_col)
        n_classes = len(class_names)
    else:
        df[target_col] = df[target_col].astype("float32")
        class_names, n_classes = None, None
        
    df = df.dropna(subset=[text_col, target_col]).reset_index(drop=True)
    y = df[target_col].values
    
    # Use stratified K-Fold for both classification AND regression
    # For regression: create bins based on quantiles to ensure balanced folds
    if task == "classification":
        stratify_labels = y
    else:
        # Regression: bin targets into quantiles for stratification
        # This ensures each fold has similar target distribution
        n_bins = min(10, max(2, len(y) // max(args.folds, 2)))  # At least 10 bins or dataset_size/n_folds
        try:
            # Create bins using quantiles
            bins = pd.qcut(y, q=n_bins, labels=False, duplicates='drop')
        except ValueError:
            # If qcut fails (e.g., too many duplicate values), use equal-width bins
            bins = pd.cut(y, bins=n_bins, labels=False, duplicates='drop')
        stratify_labels = bins
        
    # Generate splits
    if args.folds == 1:
        # Single 80/20 train/test split for rapid ablation testing
        trainval_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=args.seed, stratify=stratify_labels)
        splits = [(trainval_idx, test_idx)]
    else:
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = list(splitter.split(np.zeros(len(y)), stratify_labels))
        
    fold_results = []
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    for fold_idx, (trainval_idx, test_idx) in enumerate(splits):
        fold_seed = args.seed + fold_idx
        df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
        df_test = df.iloc[test_idx].reset_index(drop=True)
        
        train_df, val_df, num_cols, _ = split_inner_train_val(df_trainval, text_col, target_col, seed=fold_seed, train_ratio=0.85, use_numeric=args.use_numeric)
        d_num = len(num_cols) if (args.use_numeric and num_cols) else 0
        
        tag = f"{ds_name}__{model_key}__fold{fold_idx}"
        npz_dir = args.npz_root / tag
        fold_path = args.runs_dir / f"{tag}_results.json"
        
        if fold_path.exists() and not args.debug:
            print(f"[{ds_name} | {model_key}] Fold {fold_idx} already done. Loading...")
            try:
                existing_res = json.loads(fold_path.read_text())
                fold_results.append({"fold": fold_idx, "metrics": existing_res["metrics"]})
                continue
            except:
                print("  Error loading fold result, re-running...")

        train_npz, val_npz, test_npz = pretokenize_to_npz(train_df, val_df, df_test, text_col, target_col, num_cols, tokenizer, args.max_len, npz_dir, tag, use_numeric=args.use_numeric)
        train_loader, val_loader, test_loader = make_dataloaders(train_npz, val_npz, test_npz, task, args.batch_size, args.num_workers, args.pin_memory)
        
        metrics, preds, targets = train_one_experiment(train_loader, val_loader, test_loader, encoder_name=model_name,
                                       task_type=task, n_classes=n_classes, d_num=d_num, tag=tag,
                                       args=args, seed=fold_seed)
        
        # Save predictions
        if task == "classification":
            # For classification, preds are probabilities. We might want the class index or probability of positive class.
            # Matbench usually expects probability of positive class for binary, or class index.
            # Let's save the probability of the positive class (index 1) if binary, else the predicted class.
            if n_classes == 2:
                 df_test["prediction"] = preds[:, 1]
            else:
                 df_test["prediction"] = np.argmax(preds, axis=1)
        else:
            df_test["prediction"] = preds
            
        csv_path = args.runs_dir / f"{tag}_predictions.csv"
        df_test.to_csv(csv_path, index=False)
        
        fold_results.append({"fold": fold_idx, "metrics": metrics})
        fold_path = args.runs_dir / f"{tag}_results.json"
        fold_path.write_text(json.dumps({"dataset": ds_name, "model_key": model_key, "model_name": model_name,
                                         "task": task, "fold": fold_idx, "metrics": metrics}, indent=2))
        print(f"[{ds_name} | {model_key}] Saved fold {fold_idx} -> {fold_path}")
        print(f"[{ds_name} | {model_key}] Saved predictions -> {csv_path}")
        
    # Aggregate
    if task == "classification":
        roc_list = [r["metrics"]["rocauc_macro"] for r in fold_results]
        f1_list  = [r["metrics"]["f1_macro"] for r in fold_results]
        bal_list = [r["metrics"]["balanced_accuracy"] for r in fold_results]
        acc_list = [r["metrics"]["acc"] for r in fold_results]
        agg_metrics = {
            "mean_rocauc": float(np.mean(roc_list)), "std_rocauc": float(np.std(roc_list)),
            "mean_f1_macro": float(np.mean(f1_list)), "std_f1_macro": float(np.std(f1_list)),
            "mean_balanced_accuracy": float(np.mean(bal_list)), "std_balanced_accuracy": float(np.std(bal_list)),
            "mean_acc": float(np.mean(acc_list)), "std_acc": float(np.std(acc_list)),
        }
    else:
        rmse_list = [r["metrics"]["rmse"] for r in fold_results]
        mae_list  = [r["metrics"]["mae"] for r in fold_results]
        agg_metrics = {
            "mean_rmse": float(np.mean(rmse_list)), "std_rmse": float(np.std(rmse_list)),
            "mean_mae": float(np.mean(mae_list)),   "std_mae": float(np.std(mae_list)),
        }
        
    result = {
        "status": "ok", "dataset": ds_name, "filename": dataset_cfg["filename"],
        "model_key": model_key, "model_name": model_name, "task": task,
        "class_names": class_names, "n_outer_folds": args.folds,
        "folds": fold_results, "agg_metrics": agg_metrics,
    }
    agg_path = args.runs_dir / f"{ds_name}__{model_key}__agg_5fold.json"
    agg_path.write_text(json.dumps(result, indent=2))
    print(f"[{ds_name} | {model_key}] Aggregated metrics -> {agg_path}")
    print("  agg_metrics:", agg_metrics)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\data\Matbench_CSV"))
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_leaderboard"))
    parser.add_argument("--models", nargs="+", default=["matscibert"], help="Models to run (keys from MODEL_NAMES)")
    parser.add_argument("--datasets", nargs="+", default=None, help="Dataset names to run (default: all)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (higher for LoRA)")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_numeric", action="store_true", default=True, help="Use numeric features if available")
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--use_qlora", action="store_true", default=False, help="Use 4-bit quantization (QLoRA)")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Number of steps to accumulate gradients")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--debug", action="store_true", help="Run fast debug mode (2 folds, 1 epoch, small data)")
    
    args = parser.parse_args()
    
    # Setup Dirs
    args.ckpt_dir = args.runs_dir / "checkpoints"
    args.npz_root = args.runs_dir / "npz"
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.npz_root.mkdir(parents=True, exist_ok=True)
    
    args.pin_memory = torch.cuda.is_available()
    args.warmup_ratio = 0.06
    args.grad_clip = 1.0
    
    if args.debug:
        print("!!! DEBUG MODE ENABLED !!!")
        args.folds = 2
        args.epochs = 1
        args.batch_size = 4
        # Filter to small datasets for debug
        args.datasets = ["steels", "glass"]
        
    # Select Datasets
    if args.datasets:
        selected_datasets = [d for d in DEFAULT_DATASETS if d["name"] in args.datasets]
    else:
        selected_datasets = DEFAULT_DATASETS
        
    all_results = {}
    for ds_cfg in selected_datasets:
        ds_name = ds_cfg["name"]
        all_results[ds_name] = {}
        for model_key in args.models:
            if model_key not in MODEL_NAMES:
                print(f"Skipping unknown model: {model_key}"); continue
            
            # Check if already done
            agg_path = args.runs_dir / f"{ds_name}__{model_key}__agg_5fold.json"
            if agg_path.exists() and not args.debug:
                print(f"[{ds_name} | {model_key}] Already finished. Skipping.")
                try:
                    all_results[ds_name][model_key] = json.loads(agg_path.read_text())
                except:
                    print("  Error loading existing result, re-running...")
                    res = run_dataset_model_5fold(ds_cfg, model_key, args)
                    all_results[ds_name][model_key] = res
                continue

            try:
                res = run_dataset_model_5fold(ds_cfg, model_key, args)
                all_results[ds_name][model_key] = res
            except Exception as e:
                print(f"ERROR on dataset={ds_name}, model={model_key}: {e}")
                import traceback
                traceback.print_exc()
                all_results[ds_name][model_key] = {"status": "error", "error": str(e)}
            
            # Memory cleanup
            import gc
            gc.collect()
            torch.cuda.empty_cache()
                
    summary_path = args.runs_dir / "summary_all.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print("\nAll tasks done. Summary ->", summary_path)

if __name__ == "__main__":
    main()
