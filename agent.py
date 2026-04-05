import argparse
import sys
import os
from rich.console import Console
from rich.panel import Panel
from dotenv import load_dotenv

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv()

from phases.phase1_discover import discover_datasets
from phases.phase2_download import download_datasets
from phases.phase3_analyse import analyse_features
from phases.phase4_customize import customize_dataset
from phases.phase5_report import generate_report

from synthetic.schema_builder import build_schema
from synthetic.generator import generate_synthetic_data

console = Console()

def run_real_pipeline(args):
    console.print(Panel(f"[bold cyan]Starting Real Dataset Pipeline for:[/bold cyan] {args.idea}"))
    
    # Phase 1
    console.print("[yellow][Phase 1 ⏳] Discovering datasets...[/yellow]")
    top_datasets = discover_datasets(args.idea)
    if not top_datasets:
        console.print("[red][Phase 1 ❌] No datasets found. Exiting.[/red]")
        return
    console.print("[green][Phase 1 ✓] Found top datasets[/green]")
    
    # Phase 2
    console.print("[yellow][Phase 2 ⏳] Downloading & Converting to CSV...[/yellow]")
    downloaded_files = download_datasets(top_datasets, args.output)
    if not downloaded_files:
        console.print("[red][Phase 2 ❌] Download failed. Exiting.[/red]")
        return
    console.print("[green][Phase 2 ✓] Downloaded datasets[/green]")
    
    # Phase 3
    console.print("[yellow][Phase 3 ⏳] Feature Analysis & Deduplication...[/yellow]")
    cleaned_files, insights = analyse_features(downloaded_files, args.output)
    console.print("[green][Phase 3 ✓] Cleaned datasets[/green]")
    
    # Phase 4
    console.print(f"[yellow][Phase 4 ⏳] Customizing for {args.task}...[/yellow]")
    final_dataset, changes_report = customize_dataset(
        cleaned_files, args.output, args.task, args.target, args.model
    )
    console.print("[green][Phase 4 ✓] Dataset customized[/green]")
    
    # Phase 5
    console.print("[yellow][Phase 5 ⏳] Generating Report...[/yellow]")
    report_path = generate_report(final_dataset, insights, changes_report, args.output)
    console.print(f"[bold green][Phase 5 ✓] Pipeline Complete! Report saved to {report_path}[/bold green]")


def run_synthetic_pipeline(args):
    console.print(Panel(f"[bold magenta]Starting Synthetic Data Pipeline for:[/bold magenta] {args.idea}"))
    
    console.print("[yellow][Step 1 ⏳] Building Schema...[/yellow]")
    schema = build_schema(args.idea, args.rows, args.task, args.target)
    console.print("[green][Step 1 ✓] Schema built[/green]")
    
    console.print("[yellow][Step 2-4 ⏳] Generating Synthetic Data & Validating...[/yellow]")
    dataset_path, report_path = generate_synthetic_data(schema, args.output)
    console.print("[green][Step 5 ✓] Output saved[/green]")
    
    console.print(f"[bold green]Synthetic Pipeline Complete! Data at: {dataset_path}[/bold green]")


def main():
    parser = argparse.ArgumentParser(description="ML Dataset Intelligence Agent")
    parser.add_argument("--idea", type=str, required=True, help="ML project description")
    parser.add_argument("--mode", type=str, choices=["real", "synthetic", "hybrid"], required=True)
    parser.add_argument("--rows", type=int, default=10000, help="Target row count for synthetic")
    parser.add_argument("--task", type=str, default="classification", help="ML task type")
    parser.add_argument("--target", type=str, default=None, help="Target column name")
    parser.add_argument("--model", type=str, default="tree", help="Model family")
    parser.add_argument("--output", type=str, default="./data/output", help="Output directory")
    
    args = parser.parse_args()
    
    # Ensure directories
    os.makedirs(args.output, exist_ok=True)
    os.makedirs("./data/raw", exist_ok=True)
    os.makedirs("./data/processed", exist_ok=True)
    os.makedirs("./reports", exist_ok=True)

    if args.mode == "real":
        run_real_pipeline(args)
    elif args.mode == "synthetic":
        run_synthetic_pipeline(args)
    else:
        console.print("[red]Hybrid mode not yet implemented.[/red]")
        sys.exit(1)

if __name__ == "__main__":
    main()
