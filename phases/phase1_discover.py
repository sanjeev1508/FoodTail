import os
import time
from rich.console import Console

console = Console()

def discover_datasets(idea: str):
    """
    Search for datasets related to the ML project idea using Kaggle and HuggingFace APIs.
    """
    datasets = []
    
    stopwords = {'using', 'only', 'data', 'dataset', 'datasets', 'for', 'the', 'with', 'and', 'predict', 'prediction', 'model', 'machine', 'learning'}
    keywords = [w.strip(',.') for w in idea.lower().split() if w.strip(',.') not in stopwords and len(w) > 2]
    query = " ".join(keywords[:6]) if keywords else idea
    
    console.print(f"  [dim]Searching Kaggle and HuggingFace for: '{query}'[/dim]")
    
    # 1. Search Kaggle
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        kaggle_results = api.dataset_list(search=query, max_size=2000000) # Max 2GB, removed sort_by='votes' to prioritize relevance
        for i, res in enumerate(kaggle_results[:3]):
            datasets.append({
                'name': res.ref,
                'source': 'Kaggle',
                'url': f'https://www.kaggle.com/{res.ref}',
                'relevance': 100 - i * 10
            })
    except Exception as e:
        console.print(f"  [red]Kaggle search failed: {str(e)}[/red]")
        console.print("  [dim]- Make sure KAGGLE_USERNAME and KAGGLE_KEY are in your .env or environment[/dim]")
        
    # 2. Search HuggingFace
    try:
        from huggingface_hub import HfApi
        hf_api = HfApi()
        hf_results = hf_api.list_datasets(search=query, sort="downloads", direction=-1, limit=3)
        for i, res in enumerate(hf_results):
            datasets.append({
                'name': res.id,
                'source': 'HuggingFace',
                'url': f'https://huggingface.co/datasets/{res.id}',
                'relevance': 95 - i * 10 # slightly prioritize kaggle usually for tabular
            })
    except Exception as e:
        console.print(f"  [red]HuggingFace search failed: {str(e)}[/red]")
        
    # Sort and rank
    datasets = sorted(datasets, key=lambda x: x['relevance'], reverse=True)
    top_5 = datasets[:5]
    
    # Print ranked table
    if top_5:
        from rich.table import Table
        table = Table(title="Top 5 Discovered Datasets")
        table.add_column("Rank", justify="right", style="cyan")
        table.add_column("Name", style="magenta")
        table.add_column("Source", style="green")
        table.add_column("Relevance")
        
        for idx, ds in enumerate(top_5):
            table.add_row(str(idx+1), ds['name'], ds['source'], f"{ds['relevance']}")
        console.print(table)
    
    return top_5
