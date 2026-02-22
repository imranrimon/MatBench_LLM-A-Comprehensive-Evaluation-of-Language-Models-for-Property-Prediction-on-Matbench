"""
TOP 10 BERT MODELS FOR MATERIALS PROPERTY PREDICTION
=====================================================

Curated list optimized for Matbench ablation studies.
Use with: python run_ablation.py --models top10

"""

# Model Rankings & Rationale
rankings = {
    1: {
        "model": "matscibert",
        "name": "MatSciBERT",
        "params": "110M",
        "context": "512",
        "rationale": "Pre-trained on 2M+ materials science abstracts. Domain specialist. MUST-TEST baseline.",
        "expected_strength": "All materials tasks",
    },
    
    2: {
        "model": "deberta-v3-base",
        "name": "DeBERTa-v3 Base",
        "params": "184M",
        "context": "512",
        "rationale": "Microsoft's SOTA architecture. Disentangled attention. Beats BERT/RoBERTa on most NLP benchmarks.",
        "expected_strength": "General best performer",
    },
    
    3: {
        "model": "roberta-large",
        "name": "RoBERTa Large",
        "params": "355M",
        "context": "1024",
        "rationale": "Strong baseline. 2× context of BERT. Dynamic masking during pre-training.",
        "expected_strength": "Long CIFs, robust across tasks",
    },
    
    4: {
        "model": "scibert",
        "name": "SciBERT",
        "params": "110M",
        "context": "512",
        "rationale": "Pre-trained on 1.14M scientific papers. Scientific vocabulary tokenizer.",
        "expected_strength": "Scientific notation, formulas",
    },
    
    5: {
        "model": "pubmedbert",
        "name": "PubMedBERT",
        "params": "110M",
        "context": "512",
        "rationale": "Trained on 14M PubMed abstracts. Outperforms SciBERT on biomedical/scientific tasks.",
        "expected_strength": "Technical descriptions, scientific concepts",
    },
    
    6: {
        "model": "longformer",
        "name": "Longformer",
        "params": "149M",
        "context": "4096",
        "rationale": "Sparse attention for long documents. 8× context of BERT. Handles full CIF files without truncation.",
        "expected_strength": "Large structures, complex CIFs",
    },
    
    7: {
        "model": "chemberta-mlm",
        "name": "ChemBERTa-MLM",
        "params": "77M",
        "context": "512",
        "rationale": "Chemistry-specific tokenizer. Element symbols are atomic tokens (never split).",
        "expected_strength": "Chemical formulas, composition-based tasks",
    },
    
    8: {
        "model": "bert-base",
        "name": "BERT Base",
        "params": "110M",
        "context": "512",
        "rationale": "Standard baseline for comparison. Everyone knows this model.",
        "expected_strength": "Reference baseline",
    },
    
    9: {
        "model": "distilbert",
        "name": "DistilBERT",
        "params": "66M",
        "context": "512",
        "rationale": "Distilled BERT. 40% smaller, 60% faster. ~95% of BERT's performance.",
        "expected_strength": "Fast iteration, prototyping",
    },
    
    10: {
        "model": "electra-base",
        "name": "ELECTRA Base",
        "params": "110M",
        "context": "512",
        "rationale": "Discriminative pre-training (replace token detection). Different training objective from BERT.",
        "expected_strength": "Sample-efficient learning",
    },
}


# Quick Selection Guide
selection_guide = """
QUICK SELECTION GUIDE
=====================

Need BEST ACCURACY?
→ deberta-v3-base, roberta-large, pubmedbert

Need SPEED (for prototyping)?
→ distilbert (2x faster)

Have LONG CIF FILES?
→ longformer (4096 context), roberta-large (1024)

Working on COMPOSITION tasks?
→ chemberta-mlm, matscibert

Working on STRUCTURE tasks?
→ longformer, roberta-large (with CIF-to-text preprocessing)

Want a SAFE BASELINE?
→ matscibert (domain), bert-base (standard)


RUNNING THE TOP 10
==================

Full ablation with top 10 models:
    python run_ablation.py --models top10 --techniques baseline,cif_to_text --datasets all --folds 5 --epochs 50

Quick test (2 folds, 10 epochs):
    python run_ablation.py --models top10 --techniques baseline --datasets expt_gap --folds 2 --epochs 10

Compare top 3 only:
    python run_ablation.py --models matscibert,deberta-v3-base,roberta-large --techniques all --datasets expt_gap,is_metal


EXPECTED RUNTIME (per model × technique × dataset)
===================================================
Fast models (distilbert): ~30 min per fold
Standard (matscibert, bert-base): ~1 hour per fold
Large (roberta-large, deberta-v3-base): ~2 hours per fold
Very long (longformer 4096 context): ~3 hours per fold

Full top 10 × 5 techniques × 11 datasets × 5 folds = ~2750 experiments
Estimated time: 5-7 days on single GPU (with --skip_existing)
"""


if __name__ == "__main__":
    print("TOP 10 BERT MODELS FOR MATERIALS PROPERTY PREDICTION\n")
    print("="*70)
    
    for rank, info in rankings.items():
        print(f"\n{rank}. {info['name']} ({info['model']})")
        print(f"   Params: {info['params']} | Context: {info['context']} tokens")
        print(f"   Rationale: {info['rationale']}")
        print(f"   Best for: {info['expected_strength']}")
    
    print("\n" + "="*70)
    print(selection_guide)
