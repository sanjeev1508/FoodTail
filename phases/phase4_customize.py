import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from rich.console import Console

console = Console()

def customize_dataset(cleaned_paths: list, output_dir: str, task: str, target: str, model_family: str):
    """
    Takes the first cleanly processed dataset for customization (or appends logic if merging).
    Here, we'll pick the largest/most promising dataset from the list as the primary one.
    """
    if not cleaned_paths:
        return None, "No datasets to customize."
        
    # Heuristically pick the best one by size
    best_path = max(cleaned_paths, key=os.path.getsize)
    console.print(f"  Selected primary dataset: {os.path.basename(best_path)}")
    
    df = pd.read_csv(best_path)
    changes = []
    
    # 1. Target identification
    actual_target = target
    if not actual_target or actual_target not in df.columns:
        # Find a suitable target heuristically if specified isn't there
        candidate_cols = [c for c in df.columns if 'target' in c.lower() or 'class' in c.lower() or 'label' in c.lower() or 'churn' in c.lower()]
        if candidate_cols:
            actual_target = candidate_cols[0]
            console.print(f"  [blue]Auto-selected target: {actual_target}[/blue]")
        else:
            actual_target = list(df.columns)[-1]
            console.print(f"  [blue]Auto-selected last column as target: {actual_target}[/blue]")
    
    # 2. task-based prep
    if task == 'classification':
        console.print("  Applying classification preprocessing...")
        # Handle NA in target
        df.dropna(subset=[actual_target], inplace=True)
        # Check imbalance
        if df[actual_target].nunique() <= 10: # ensure it's categorical
            vc = df[actual_target].value_counts(normalize=True)
            if float(vc.min()) < 0.1:
                console.print("  [dim]Warning: Classes are imbalanced.[/dim]")
                changes.append("Identified class imbalance in target variable.")
                
    elif task == 'regression':
        console.print("  Applying regression preprocessing...")
        df.dropna(subset=[actual_target], inplace=True)
        # Ensure target is numeric
        if not pd.api.types.is_numeric_dtype(df[actual_target]):
            from sklearn.preprocessing import LabelEncoder
            df[actual_target] = LabelEncoder().fit_transform(df[actual_target].astype(str))
            changes.append(f"Label encoded non-numeric regression target {actual_target}.")
            
    # 3. Model family prep
    if model_family in ['linear', 'neural']:
        # standard scale numeric features
        num_cols = df.select_dtypes(include=[np.number]).columns
        # don't scale target
        num_cols = [c for c in num_cols if c != actual_target]
        if num_cols:
            scaler = StandardScaler()
            df[num_cols] = scaler.fit_transform(df[num_cols])
            changes.append("Standardized numeric columns for linear/neural model compatibility.")
    
    # Handle Missing Values globally
    missing_before = df.isna().sum().sum()
    if missing_before > 0:
        for col in df.columns:
            if df[col].isna().sum() > 0:
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown", inplace=True)
        changes.append(f"Imputed missing values (median for numerical, mode for categorical).")
    
    # Text/categorical basic encoding if tree
    if model_family == 'tree':
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        cat_cols = [c for c in cat_cols if c != actual_target]
        for c in cat_cols:
            # Simple ordinal coding for tree models
            df[c] = pd.factorize(df[c])[0]
        if len(cat_cols) > 0:
            changes.append(f"Factorized {len(cat_cols)} categorical columns for tree algorithms.")
            
    final_output = os.path.join(output_dir, "final_dataset_ready.csv")
    df.to_csv(final_output, index=False)
    
    return final_output, {
        "target": actual_target,
        "task": task,
        "model_family": model_family,
        "transformations": changes,
        "final_shape": df.shape
    }
