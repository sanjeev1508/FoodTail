import os
import pandas as pd
import json
from rich.console import Console
from groq import Groq

console = Console()

def evaluate_semantic_duplicates(df: pd.DataFrame):
    """
    Use Groq LLM to find semantic duplicates in column names.
    """
    col_names = list(df.columns)
    if len(col_names) < 2:
        return []
        
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        console.print("  [yellow]No GROQ_API_KEY found, skipping semantic deduplication.[/yellow]")
        return []
        
    try:
        client = Groq(api_key=api_key)
        prompt = f"""
        Given the following list of dataset columns: {col_names}
        Identify any pairs or groups of columns that have semantically duplicated meaning. 
        For example, 'age' and 'customer_age', or 'id' and 'customer_id'.
        Return ONLY a JSON list of strings, where each string is a column name that should be DROPPED because it is a duplicate of another column. Keep the more descriptive or strictly formatted column.
        If there are no duplicates, return an empty list [].
        Do not output anything other than the JSON list.
        """
        
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a data engineering assistant. Output strictly JSON arrays."},
                {"role": "user", "content": prompt}
            ],
            model="llama3-8b-8192",
        )
        
        content = chat_completion.choices[0].message.content.strip()
        # Clean json backticks if any
        if content.startswith("```json"): content = content[7:]
        if content.startswith("```"): content = content[3:]
        if content.endswith("```"): content = content[:-3]
        
        dropped_cols = json.loads(content.strip())
        if not isinstance(dropped_cols, list): return []
        
        return [c for c in dropped_cols if c in df.columns]
    except Exception as e:
        console.print(f"  [red]Semantic dedup LLM call failed: {e}[/red]")
        return []

def analyse_features(dataset_paths: list, output_dir: str):
    processed_dir = "./data/processed"
    cleaned_paths = []
    insights_list = []
    
    for path in dataset_paths:
        console.print(f"\n  [cyan]Analyzing: {os.path.basename(path)}[/cyan]")
        try:
            df = pd.read_csv(path)
        except Exception as e:
            console.print(f"  [red]Failed to load {path}: {e}[/red]")
            continue
            
        initial_shape = df.shape
        dropped_cols_report = []
        
        # 3a. Structural Analysis
        cols_to_drop = []
        for col in df.columns:
            # Constant columns
            if df[col].nunique() <= 1:
                cols_to_drop.append(col)
                dropped_cols_report.append((col, "Constant column"))
                continue
                
            # Leakage / pure ID columns (High cardinality string/int that exactly matches row count or > 95%)
            if df[col].nunique() >= len(df) * 0.95 and pd.api.types.is_numeric_dtype(df[col]):
                cols_to_drop.append(col)
                dropped_cols_report.append((col, "Likely an ID/Index column"))
                
        if cols_to_drop:
            console.print(f"  Dropping structural anamolies: {cols_to_drop}")
            df.drop(columns=cols_to_drop, inplace=True)
            
        # 3b. Semantic Deduplication
        semantic_dupes = evaluate_semantic_duplicates(df)
        if semantic_dupes:
            console.print(f"  Semantic duplicates identified and dropped: {semantic_dupes}")
            df.drop(columns=semantic_dupes, inplace=True)
            for num, c in enumerate(semantic_dupes):
                if num < 5:  # avoid huge logs
                   dropped_cols_report.append((c, "Semantic duplicate"))
                
        # 3c. Row Deduplication
        initial_rows = len(df)
        df.drop_duplicates(inplace=True)
        rows_dropped = initial_rows - len(df)
        if rows_dropped > 0:
            console.print(f"  Dropped {rows_dropped} duplicate rows.")
            
        # Save
        clean_name = os.path.basename(path).replace("_raw.csv", "_clean.csv")
        # Ensure name doesn't conflict, if it doesn't have raw
        if "raw" not in clean_name: clean_name = "clean_" + clean_name
        
        out_file = os.path.join(processed_dir, clean_name)
        df.to_csv(out_file, index=False)
        cleaned_paths.append(out_file)
        
        insights = {
            'file': out_file,
            'initial_shape': initial_shape,
            'final_shape': df.shape,
            'dropped_cols': dropped_cols_report,
            'rows_dropped': rows_dropped,
            'columns': list(df.columns)
        }
        insights_list.append(insights)
        console.print(f"  [green]Cleaned Shape: {df.shape}[/green]")
        
    return cleaned_paths, insights_list
