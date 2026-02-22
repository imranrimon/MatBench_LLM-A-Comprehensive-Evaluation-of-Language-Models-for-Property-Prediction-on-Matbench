
import os, json, random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from tqdm.auto import tqdm

try:
    from peft import LoraConfig, get_peft_model, TaskType
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    print("WARNING: 'peft' not installed. LoRA will be disabled.")

# ---------------- Config ----------------
# DEBUG: Reduced datasets
DATASETS = [
    dict(name="steels", filename="matbench_steels.csv", task="regression", text_col="composition", target_col="yield strength"),
    dict(name="glass", filename="materials_glass_data.csv", task="classification", text_col="mat_name", target_col="is_glass"),
]

MODEL_NAMES = {
    "matbert": "alan-yahya/MatBERT",
    "matscibert": "m3rg-iitd/matscibert",
    "materialsbert": "pranav-s/MaterialsBERT",
    "scibert": "allenai/scibert_scivocab_uncased",
    "bert-base": "bert-base-uncased",
    "minilm": "microsoft/MiniLM-L12-H384-uncased",
    "distilbert": "distilbert-base-uncased",
}

# DEBUG: Reduced models
SELECTED_MODELS = ["distilbert"]

SEED = 42
# DEBUG: Reduced folds
N_OUTER_FOLDS = 2

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

DATA_DIR = Path(r"E:\\Materials\\Materials_LLM\\data\\Matbench_CSV")
# DEBUG: Separate debug runs dir
RUNS_DIR = Path(r"E:\\Materials\\Materials_LLM\\runs_debug")
CKPT_DIR = RUNS_DIR / "checkpoints"
NPZ_ROOT = RUNS_DIR / "npz"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
NPZ_ROOT.mkdir(parents=True, exist_ok=True)

MAX_LEN      = 320
BATCH_SIZE   = 8 # DEBUG: Reduced batch size
MAX_EPOCHS   = 1 # DEBUG: Reduced epochs
LR           = 5e-5
WARMUP_RATIO = 0.06
GRAD_CLIP    = 1.0
PATIENCE     = None
NUM_WORKERS = 0
PIN_MEMORY  = (DEVICE.type == "cuda")
USE_LORA    = True
USE_NUMERIC = False

# ------------- Utils -------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def prepare_classification_targets(df: pd.DataFrame, target_col: str):
    cat = df[target_col].astype("category")
    df[target_col] = cat.cat.codes.astype("int64")
    return df, list(cat.cat.categories)

def split_inner_train_val(df_trainval, text_col, target_col, seed, train_ratio=0.75):
    df_trainval = df_trainval.dropna(subset=[text_col, target_col]).reset_index(drop=True)
    feature_cols = [c for c in df_trainval.columns if c not in [text_col, target_col]]
    num_cols = [c for c in feature_cols if np.issubdtype(df_trainval[c].dtype, np.number)]
    train_df, val_df = train_test_split(df_trainval, train_size=train_ratio, random_state=seed, shuffle=True)
    scaler = None
    if USE_NUMERIC and num_cols:
        scaler = StandardScaler()
        train_df[num_cols] = scaler.fit_transform(train_df[num_cols].values)
        val_df[num_cols]   = scaler.transform(val_df[num_cols].values)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), num_cols, scaler

def pretokenize_to_npz(train_df, val_df, test_df, text_col, target_col, num_cols, tokenizer, max_len, out_dir: Path, tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    def encode_and_save(df, split_name):
        texts = df[text_col].astype(str).tolist()
        enc = tokenizer(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="np")
        y = df[target_col].values.astype("float32")
        if USE_NUMERIC and num_cols:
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
        self.data = np.load(npz_path, allow_pickle=False)
        self.task_type = task_type
        self.input_ids = self.data["input_ids"]
        self.attention_mask = self.data["attention_mask"]
        self.targets = self.data["targets"]
        self.has_x_num = "x_num" in self.data.files
        self.x_num = self.data["x_num"] if self.has_x_num else None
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

def make_dataloaders(train_npz, val_npz, test_npz, task_type):
    train_ds = NpzDataset(train_npz, task_type); val_ds = NpzDataset(val_npz, task_type); test_ds = NpzDataset(test_npz, task_type)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    return train_loader, val_loader, test_loader

# ------------- Model & metrics -------------
class HybridEncoderHeadQLoRA(nn.Module):
    def __init__(self, encoder_name, task_type="regression", n_classes=None, d_num=0, use_lora=True):
        super().__init__(); self.task_type = task_type
        self.encoder = AutoModel.from_pretrained(encoder_name)
        if use_lora and HAS_PEFT:
            cfg = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=16, lora_alpha=32, lora_dropout=0.05,
                             bias="none", target_modules=["query", "key", "value", "dense"])
            # Try/Except for get_peft_model in case of compatibility issues
            try:
                self.encoder = get_peft_model(self.encoder, cfg)
                print("LoRA enabled.")
            except Exception as e:
                print(f"LoRA failed to init: {e}. Continuing without LoRA.")
        elif use_lora and not HAS_PEFT:
            print("USE_LORA=True but 'peft' not installed → running without LoRA.")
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
            h = outputs.last_hidden_state[:, 0, :]
        if x_num is not None:
            h = torch.cat([h, x_num], dim=-1)
        logits = self.head(h)
        return logits.squeeze(-1) if self.task_type == "regression" else logits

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
        # Ensure we have probabilities for the positive class
        if y_pred_probs.shape[1] > 1:
             pos_idx = int(np.where(classes == pos_class)[0][0])
             # Check if pos_idx is valid
             if pos_idx >= y_pred_probs.shape[1]:
                 pos_idx = 1 # Fallback
             rocauc = roc_auc_score(y_true, y_pred_probs[:, pos_idx])
        else:
             rocauc = 0.0 # Should not happen with 2 classes and softmax
    else:
        try:
            rocauc = roc_auc_score(y_true, y_pred_probs, multi_class="ovr", average="macro")
        except:
            rocauc = 0.0
    return {"acc": float(acc), "precision_macro": float(p), "recall_macro": float(r),
            "f1_macro": float(f1), "balanced_accuracy": float(bal_acc), "rocauc_macro": float(rocauc)}

# ------------- Train one experiment (inner) -------------
def train_one_experiment(train_loader, val_loader, test_loader, encoder_name, task_type, n_classes, d_num, tag, max_epochs, seed):
    set_seed(seed)
    model = HybridEncoderHeadQLoRA(encoder_name=encoder_name, task_type=task_type, n_classes=n_classes, d_num=d_num, use_lora=USE_LORA).to(DEVICE)
    criterion = nn.MSELoss() if task_type == "regression" else nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR)
    total_steps = len(train_loader) * max_epochs
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    best_state, best_val_loss, best_epoch = None, float("inf"), -1
    epochs_no_improve = 0
    for epoch in range(1, max_epochs + 1):
        model.train(); train_losses = []
        for batch in tqdm(train_loader, desc=f"[{tag}] Train {epoch}/{max_epochs}", leave=False):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE); attention_mask = batch["attention_mask"].to(DEVICE)
            targets = batch["targets"].to(DEVICE)
            x_num = batch.get("x_num", None); 
            if x_num is not None: x_num = x_num.to(DEVICE)
            enc_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            outputs = model(enc_inputs, x_num=x_num)
            loss = criterion(outputs, targets.float() if task_type=="regression" else targets.long())
            loss.backward()
            if GRAD_CLIP is not None: nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); scheduler.step()
            train_losses.append(loss.item())
        model.eval(); val_losses = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"[{tag}] Val {epoch}/{max_epochs}", leave=False):
                input_ids = batch["input_ids"].to(DEVICE); attention_mask = batch["attention_mask"].to(DEVICE)
                targets = batch["targets"].to(DEVICE)
                x_num = batch.get("x_num", None); 
                if x_num is not None: x_num = x_num.to(DEVICE)
                enc_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
                outputs = model(enc_inputs, x_num=x_num)
                loss = criterion(outputs, targets.float() if task_type=="regression" else targets.long())
                val_losses.append(loss.item())
        train_loss = float(np.mean(train_losses)); val_loss = float(np.mean(val_losses))
        print(f"[{tag}] Epoch {epoch}/{max_epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if PATIENCE is not None and epochs_no_improve >= PATIENCE:
                print(f"[{tag}] Early stopping at epoch {epoch}"); break
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[{tag}] Loaded best epoch {best_epoch} (val_loss={best_val_loss:.4f})")
    ckpt_path = CKPT_DIR / f"{tag}_best.pt"
    torch.save({"model_state": model.state_dict(), "best_epoch": best_epoch}, ckpt_path)
    print(f"[{tag}] Saved best checkpoint → {ckpt_path}")
    model.eval(); all_targets, all_preds = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"[{tag}] Test", leave=False):
            input_ids = batch["input_ids"].to(DEVICE); attention_mask = batch["attention_mask"].to(DEVICE)
            targets = batch["targets"].cpu().numpy()
            x_num = batch.get("x_num", None); 
            if x_num is not None: x_num = x_num.to(DEVICE)
            enc_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            outputs = model(enc_inputs, x_num=x_num)
            preds = outputs.cpu().numpy() if task_type=="regression" else torch.softmax(outputs, dim=-1).cpu().numpy()
            all_targets.append(targets); all_preds.append(preds)
    all_targets = np.concatenate(all_targets, axis=0); all_preds = np.concatenate(all_preds, axis=0)
    metrics = regression_metrics(all_targets, all_preds) if task_type=="regression" else classification_metrics(all_targets, all_preds)
    metrics["best_epoch"] = int(best_epoch); metrics["best_val_loss"] = float(best_val_loss)
    return metrics

# ------------- Outer 5-fold NCV for one dataset+model -------------
def run_dataset_model_5fold(dataset_cfg, model_key):
    model_name = MODEL_NAMES[model_key]
    csv_path = DATA_DIR / dataset_cfg["filename"]
    if not csv_path.exists():
        print("Missing file:", csv_path); return {"status": "missing"}
    ds_name = dataset_cfg["name"]; task = dataset_cfg["task"]
    text_col = dataset_cfg["text_col"]; target_col = dataset_cfg["target_col"]
    print("\\n==============================")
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
    if task == "classification":
        splitter = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED)
    else:
        splitter = KFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    for fold_idx, (trainval_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y)):
        fold_seed = SEED + fold_idx
        df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
        df_test = df.iloc[test_idx].reset_index(drop=True)
        train_df, val_df, num_cols, _ = split_inner_train_val(df_trainval, text_col, target_col, seed=fold_seed, train_ratio=0.75)
        d_num = len(num_cols) if (USE_NUMERIC and num_cols) else 0
        tag = f"{ds_name}__{model_key}__fold{fold_idx}"
        npz_dir = NPZ_ROOT / tag
        train_npz, val_npz, test_npz = pretokenize_to_npz(train_df, val_df, df_test, text_col, target_col, num_cols, tokenizer, MAX_LEN, npz_dir, tag)
        train_loader, val_loader, test_loader = make_dataloaders(train_npz, val_npz, test_npz, task)
        metrics = train_one_experiment(train_loader, val_loader, test_loader, encoder_name=model_name,
                                       task_type=task, n_classes=n_classes, d_num=d_num, tag=tag,
                                       max_epochs=MAX_EPOCHS, seed=fold_seed)
        fold_results.append({"fold": fold_idx, "metrics": metrics})
        fold_path = RUNS_DIR / f"{tag}_results.json"
        fold_path.write_text(json.dumps({"dataset": ds_name, "model_key": model_key, "model_name": model_name,
                                         "task": task, "fold": fold_idx, "metrics": metrics}, indent=2))
        print(f"[{ds_name} | {model_key}] Saved fold {fold_idx} → {fold_path}")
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
        "class_names": class_names, "n_outer_folds": N_OUTER_FOLDS,
        "folds": fold_results, "agg_metrics": agg_metrics,
    }
    agg_path = RUNS_DIR / f"{ds_name}__{model_key}__agg_5fold.json"
    agg_path.write_text(json.dumps(result, indent=2))
    print(f"[{ds_name} | {model_key}] Aggregated 5-fold metrics → {agg_path}")
    print("  agg_metrics:", agg_metrics)
    return result

# ------------- Main sweep: all datasets × models -------------
def main():
    all_results = {}
    for ds_cfg in DATASETS:
        ds_name = ds_cfg["name"]
        all_results[ds_name] = {}
        for model_key in SELECTED_MODELS:
            try:
                res = run_dataset_model_5fold(ds_cfg, model_key)
                all_results[ds_name][model_key] = res
            except Exception as e:
                print(f"ERROR on dataset={ds_name}, model={model_key}: {e}")
                import traceback
                traceback.print_exc()
                all_results[ds_name][model_key] = {"status": "error", "error": str(e)}
    summary_path = RUNS_DIR / "summary_all_datasets_all_models_5fold.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print("\\nAll tasks done. Summary →", summary_path)

if __name__ == "__main__":
    main()
