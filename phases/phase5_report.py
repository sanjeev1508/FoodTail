import os
import pandas as pd
from datetime import datetime

def generate_report(final_dataset_path: str, insights_list: list, changes_report: dict, output_dir: str):
    """
    Generates a Markdown report of the dataset processing pipeline.
    """
    report_file = os.path.join("./reports", "dataset_report.md")
    df = pd.read_csv(final_dataset_path)
    
    # We mainly discuss the primary dataset which was passed down
    primary_insight = insights_list[-1] if insights_list else {}
    
    with open(report_file, 'w') as f:
        f.write("# ML Dataset Intelligence Agent Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## 1. Final Dataset Overview\n")
        f.write(f"- **File:** `{os.path.basename(final_dataset_path)}`\n")
        if primary_insight:
            f.write(f"- **Original Shape:** {primary_insight.get('initial_shape')}\n")
        f.write(f"- **Final Shape:** {changes_report.get('final_shape', df.shape)}\n\n")
        
        f.write("## 2. ML Goal Configuration\n")
        f.write(f"- **Task Type:** {changes_report.get('task')}\n")
        f.write(f"- **Target Variable:** `{changes_report.get('target')}`\n")
        f.write(f"- **Model Family:** {changes_report.get('model_family')}\n\n")
        
        f.write("## 3. Preprocessing & Customizations\n")
        if changes_report.get('transformations'):
            for t in changes_report['transformations']:
                f.write(f"- {t}\n")
        else:
            f.write("- No advanced transformations applied.\n")
        f.write("\n")
        
        f.write("## 4. Feature Trimming (Deduplication & Analysis)\n")
        if primary_insight and primary_insight.get('dropped_cols'):
            f.write("| Column Dropped | Reason |\n")
            f.write("| --- | --- |\n")
            for col, reason in primary_insight['dropped_cols']:
                f.write(f"| `{col}` | {reason} |\n")
            f.write("\n")
        else:
            f.write("- No features were dropped during analysis.\n\n")
            
        f.write("## 5. Next Steps\n")
        f.write(f"- The dataset is optimized for a **{changes_report.get('model_family')}** based **{changes_report.get('task')}** task.\n")
        f.write(f"- You can load it via: `pd.read_csv('{final_dataset_path}')`\n")
        
    return report_file
