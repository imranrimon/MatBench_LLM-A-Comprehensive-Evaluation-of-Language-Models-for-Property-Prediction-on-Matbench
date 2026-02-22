
import torch
from transformers import AutoModel
try:
    from peft import LoraConfig, get_peft_model, TaskType
    print("PEFT imported successfully.")
except ImportError as e:
    print(f"PEFT import failed: {e}")
    exit(1)

try:
    model_name = "distilbert-base-uncased"
    encoder = AutoModel.from_pretrained(model_name)
    cfg = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=16, lora_alpha=32, lora_dropout=0.05,
                        bias="none", target_modules=["query", "key", "value", "dense"])
    # Note: distilbert uses 'q_lin', 'k_lin', 'v_lin', 'out_lin' etc. or 'lin1', 'lin2'.
    # The target_modules=["query", "key", "value", "dense"] might be wrong for distilbert.
    # BERT uses query, key, value.
    # DistilBERT uses: transformer.layer.0.attention.q_lin, k_lin, v_lin.
    
    print("Attempting to get_peft_model...")
    encoder = get_peft_model(encoder, cfg)
    print("LoRA initialized successfully.")
    encoder.print_trainable_parameters()
except Exception as e:
    print(f"LoRA init failed: {e}")
