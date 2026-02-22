import json
import pandas as pd
from pathlib import Path
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_leaderboard"))
    parser.add_argument("--output_agg", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_leaderboard\leaderboard_summary.csv"))
    parser.add_argument("--output_folds", type=Path, default=Path(r"E:\Materials\Materials_LLM\runs_leaderboard\leaderboard_folds.csv"))
    args = parser.parse_args()

    rows_agg = []
    rows_folds = []
    
    # Glob all aggregated result files
    agg_files = list(args.runs_dir.glob("*__agg_5fold.json"))
    print(f"Found {len(agg_files)} aggregated result files.")
    
    for agg_file in agg_files:
        try:
            data = json.loads(agg_file.read_text())
            dataset = data.get("dataset", "unknown")
            model_name = data.get("model_key", "unknown")
            metrics = data.get("agg_metrics", {})
            folds = data.get("folds", [])

            # Aggregate Row
            row_agg = {
                "dataset": dataset,
                "model": model_name,
            }
            # Flatten metrics
            for k, v in metrics.items():
                if isinstance(v, (int, float, str)):
                    row_agg[k] = v
            rows_agg.append(row_agg)
            
            # Per-Fold Rows
            for f in folds:
                fold_idx = f.get("fold", -1)
                fold_metrics = f.get("metrics", {})
                row_fold = {
                    "dataset": dataset,
                    "model": model_name,
                    "fold": fold_idx
                }
                for k, v in fold_metrics.items():
                    if isinstance(v, (int, float, str)):
                        row_fold[k] = v
                rows_folds.append(row_fold)

        except Exception as e:
            print(f"Error reading {agg_file}: {e}")

    # Save Aggregated
    if rows_agg:
        df_agg = pd.DataFrame(rows_agg)
        # Reorder columns to put dataset and model first
        cols = ["dataset", "model"] + [c for c in df_agg.columns if c not in ["dataset", "model"]]
        df_agg = df_agg[cols]
        print(f"Saving aggregated summary to {args.output_agg}")
        df_agg.to_csv(args.output_agg, index=False)
        print(df_agg)
    else:
        print("No aggregated results found.")

    # Save Folds
    if rows_folds:
        df_folds = pd.DataFrame(rows_folds)
        # Reorder columns
        cols = ["dataset", "model", "fold"] + [c for c in df_folds.columns if c not in ["dataset", "model", "fold"]]
        df_folds = df_folds[cols]
        print(f"Saving per-fold summary to {args.output_folds}")
        df_folds.to_csv(args.output_folds, index=False)
        print(f"Saved {len(df_folds)} fold results.")
    else:
        print("No fold results found.")

if __name__ == "__main__":
    main()
