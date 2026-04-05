import os
import json
from rich.console import Console

console = Console()

def build_schema(idea: str, rows: int, task: str, target: str):
    """
    Heuristically generates a synthetic schema mapping data fields to types.
    For more complex systems, you can use the LLM to generate the JSON.
    """
    console.print(f"  [dim]Drafting schema based on idea: '{idea}'[/dim]")
    
    # Very basic static keyword logic mapping (real agent uses LLMs here)
    schema = {
        "_rows": rows,
        "task": task,
        "target_col": target if target else "target",
        "fields": {
            "id": "uuid",
            "created_at": "datetime"
        }
    }
    
    idea_lc = idea.lower()
    
    if "churn" in idea_lc or "customer" in idea_lc:
        schema["fields"].update({
            "age": "int_range_18_90",
            "monthly_charges": "float_positive",
            "total_charges": "float_positive",
            "contract_type": ["Month-to-month", "One year", "Two year"],
            "payment_method": ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
        })
        schema["target_col"] = target if target else "churn_status"
        schema["fields"][schema["target_col"]] = [0, 1]
        
    elif "fraud" in idea_lc or "transaction" in idea_lc:
        schema["fields"].update({
            "amount": "float_positive",
            "merchant_category": ["Retail", "Online", "Travel", "Food"],
            "location": "country"
        })
        schema["target_col"] = target if target else "is_fraud"
        schema["fields"][schema["target_col"]] = [0, 1]
        
    else:
        # Generic defaults
        schema["fields"].update({
            "feature_1": "float_normal",
            "feature_2": "float_normal",
            "category_1": ["A", "B", "C", "D"],
            "category_2": ["X", "Y"]
        })
        if task == "classification":
            schema["fields"][schema["target_col"]] = [0, 1]
        else:
            schema["fields"][schema["target_col"]] = "float_normal"
            
    with open("synthetic_schema.json", "w") as f:
        json.dump(schema, f, indent=4)
        
    return schema
