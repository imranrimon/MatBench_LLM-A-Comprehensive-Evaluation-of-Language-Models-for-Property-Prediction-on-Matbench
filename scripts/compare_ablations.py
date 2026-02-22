"""
Ablation Comparison Script: Analyze and compare results across all techniques and models.

Usage:
    python scripts/compare_ablations.py
    python scripts/compare_ablations.py --runs_dir runs_ablation --output ablation_comparison.csv
"""

import argparse
import json
import pandas as pd
from pathlib import Path


def aggregate_ablation_results(runs_dir):
    """
    Collect all results from runs_ablation/ directory.
    
    Returns:
        list of dict: Results with technique, model, dataset, and metrics
    """
    runs_dir = Path(runs_dir)
    results = []
    
    # Pattern: runs_ablation/{technique}/{model}/{dataset}__{model}__agg_5fold.json
    for technique_dir in runs_dir.iterdir():
        if not technique_dir.is_dir():
            continue
        
        technique = technique_dir.name
        
        for model_dir in technique_dir.iterdir():
            if not model_dir.is_dir():
                continue
            
            model = model_dir.name
            
            # Find aggregated result files
            for result_file in model_dir.glob("*__agg_5fold.json"):
                try:
                    with open(result_file) as f:
                        data = json.load(f)
                    
                    dataset = data.get("dataset", result_file.stem.split("__")[0])
                    metrics = data.get("agg_metrics", {})
                    
                    row = {
                        "technique": technique,
                        "model": model,
                        "dataset": dataset,
                    }
                    
                    # Add metrics
                    for k, v in metrics.items():
                        if isinstance(v, (int, float)):
                            row[k] = v
                    
                    results.append(row)
                    
                except Exception as e:
                    print(f"Error reading {result_file}: {e}")
    
    return results


def create_pivot_tables(df, metric_col="mean_mae"):
    """
    Create pivot tables for easy comparison.
    
    Args:
        df: Results dataframe
        metric_col: Primary metric to compare (mean_mae, mean_rocauc, etc.)
    
    Returns:
        dict of DataFrames: Pivot tables
    """
    pivots = {}
    
    if metric_col not in df.columns:
        print(f"Warning: {metric_col} not found in results. Available: {df.columns.tolist()}")
        return pivots
    
    # Pivot: Technique × Model (averaged over datasets)
    try:
        pivot_tech_model = df.pivot_table(
            values=metric_col,
            index="technique",
            columns="model",
            aggfunc="mean"
        )
        pivots["technique_x_model"] = pivot_tech_model
    except Exception as e:
        print(f"Could not create technique×model pivot: {e}")
    
    # Pivot: Dataset × Technique (averaged over models)
    try:
        pivot_ds_tech = df.pivot_table(
            values=metric_col,
            index="dataset",
            columns="technique",
            aggfunc="mean"
        )
        pivots["dataset_x_technique"] = pivot_ds_tech
    except Exception as e:
        print(f"Could not create dataset×technique pivot: {e}")
    
    # Pivot: Dataset × Model (showing baseline only)
    try:
        df_baseline = df[df["technique"] == "baseline"]
        if not df_baseline.empty:
            pivot_ds_model = df_baseline.pivot_table(
                values=metric_col,
                index="dataset",
                columns="model",
                aggfunc="mean"
            )
            pivots["dataset_x_model_baseline"] = pivot_ds_model
    except Exception as e:
        print(f"Could not create dataset×model pivot: {e}")
    
    return pivots


def find_best_configurations(df, metric_col="mean_mae", lower_is_better=True):
    """
    Identify best technique × model combination for each dataset.
    
    Returns:
        DataFrame: Best configurations per dataset
    """
    if metric_col not in df.columns:
        return pd.DataFrame()
    
    best_configs = []
    
    for dataset in df["dataset"].unique():
        df_ds = df[df["dataset"] == dataset]
        
        if lower_is_better:
            best_row = df_ds.loc[df_ds[metric_col].idxmin()]
        else:
            best_row = df_ds.loc[df_ds[metric_col].idxmax()]
        
        best_configs.append({
            "dataset": dataset,
            "best_technique": best_row["technique"],
            "best_model": best_row["model"],
            f"best_{metric_col}": best_row[metric_col],
        })
    
    return pd.DataFrame(best_configs)


def main():
    parser = argparse.ArgumentParser(description="Compare ablation study results")
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_ablation"))
    parser.add_argument("--output_csv", type=Path, default=Path(r"E:\Materials\Materials_LLM\ablation_comparison.csv"))
    parser.add_argument("--output_pivots", type=Path, default=Path(r"E:\Materials\Materials_LLM\ablation_pivots.xlsx"))
    args = parser.parse_args()
    
    print("Collecting ablation results...")
    results = aggregate_ablation_results(args.runs_dir)
    
    if not results:
        print(f"No results found in {args.runs_dir}")
        return
    
    df = pd.DataFrame(results)
    print(f"Found {len(df)} results across {df['technique'].nunique()} techniques, "
          f"{df['model'].nunique()} models, {df['dataset'].nunique()} datasets\n")
    
    # Save full results
    df.to_csv(args.output_csv, index=False)
    print(f"Full results saved to: {args.output_csv}\n")
    
    # Determine primary metric
    if "mean_mae" in df.columns:
        metric_col = "mean_mae"
        lower_is_better = True
    elif "mean_rmse" in df.columns:
        metric_col = "mean_rmse"
        lower_is_better = True
    elif "mean_rocauc" in df.columns:
        metric_col = "mean_rocauc"
        lower_is_better = False
    elif "mean_acc" in df.columns:
        metric_col = "mean_acc"
        lower_is_better = False
    else:
        print("No standard metric found. Skipping analysis.")
        return
    
    print(f"Analyzing results using metric: {metric_col}\n")
    
    # Create pivot tables
    pivots = create_pivot_tables(df, metric_col)
    
    # Find best configurations
    best_configs = find_best_configurations(df, metric_col, lower_is_better)
    
    if not best_configs.empty:
        print("="*80)
        print("BEST CONFIGURATIONS PER DATASET")
        print("="*80)
        print(best_configs.to_string(index=False))
        print("\n")
    
    # Display pivot tables
    for name, pivot in pivots.items():
        print("="*80)
        print(f"PIVOT: {name.upper().replace('_', ' ')}")
        print("="*80)
        print(pivot.to_string())
        print("\n")
    
    # Save pivots to Excel (if multiple sheets needed)
    if pivots and args.output_pivots.suffix == ".xlsx":
        try:
            with pd.ExcelWriter(args.output_pivots) as writer:
                for name, pivot in pivots.items():
                    pivot.to_excel(writer, sheet_name=name[:31])  # Excel sheet name limit
                if not best_configs.empty:
                    best_configs.to_excel(writer, sheet_name="best_configs", index=False)
            print(f"Pivot tables saved to: {args.output_pivots}")
        except Exception as e:
            print(f"Could not save Excel file: {e}")
    
    print("\nComparison complete!")


if __name__ == "__main__":
    main()
