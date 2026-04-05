import os
import glob
import pandas as pd
import zipfile
from rich.console import Console
from rich.progress import track

console = Console()

def convert_to_csv(filepath: str, output_path: str):
    ext = os.path.splitext(filepath)[1].lower()
    
    if ext == '.csv':
        df = pd.read_csv(filepath, on_bad_lines='skip', low_memory=False)
    elif ext in ['.xlsx', '.xls']:
        df = pd.read_excel(filepath)
    elif ext == '.json':
        df = pd.read_json(filepath)
    elif ext == '.parquet':
        df = pd.read_parquet(filepath)
    else:
        raise ValueError(f"Unsupported format: {ext}")
        
    df.to_csv(output_path, index=False)
    return df

def download_datasets(datasets: list, output_dir: str):
    """
    Downloads datasets to data/raw, converts them to CSV.
    """
    raw_dir = "./data/raw"
    processed_files = []
    
    for i, ds in enumerate(datasets):
        name_safe = ds['name'].replace("/", "_")
        csv_filename = os.path.join(raw_dir, f"dataset_{i+1}_{name_safe}.csv")
        
        if os.path.exists(csv_filename):
            console.print(f"  [dim]Skipping download, {csv_filename} exists.[/dim]")
            processed_files.append(csv_filename)
            continue
            
        success = False
        try:
            if ds['source'] == 'Kaggle':
                from kaggle.api.kaggle_api_extended import KaggleApi
                api = KaggleApi()
                api.authenticate()
                console.print(f"  Downloading Kaggle dataset: {ds['name']}")
                temp_dir = os.path.join(raw_dir, f"temp_{i}")
                os.makedirs(temp_dir, exist_ok=True)
                api.dataset_download_files(ds['name'], path=temp_dir, unzip=True)
                
                downloaded_files = glob.glob(os.path.join(temp_dir, "*.csv")) + glob.glob(os.path.join(temp_dir, "*.json"))
                
                if downloaded_files:
                    largest_file = max(downloaded_files, key=os.path.getsize)
                    df = convert_to_csv(largest_file, csv_filename)
                    success = True
                    
            elif ds['source'] == 'HuggingFace':
                from datasets import load_dataset
                console.print(f"  Downloading HF dataset: {ds['name']}")
                # We attempt to load the first split
                ds_hf = load_dataset(ds['name'])
                split_name = list(ds_hf.keys())[0]  # usually 'train'
                df = ds_hf[split_name].to_pandas()
                df.to_csv(csv_filename, index=False)
                success = True
                
        except Exception as e:
            console.print(f"  [red]Failed to download {ds['name']} from {ds['source']}: {str(e)}[/red]")
            
        if success:
            console.print(f"  [green]Saved: {csv_filename} (Rows: {len(df)}, Cols: {len(df.columns)})[/green]")
            processed_files.append(csv_filename)
            
    return processed_files
