from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import json
import os
import uvicorn
from dotenv import load_dotenv

from phases.phase1_discover import discover_datasets
from phases.phase2_download import download_datasets
from phases.phase3_analyse import analyse_features
from synthetic.generator import generate_synthetic_data
from synthetic.schema_builder import build_schema

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv()

app = FastAPI(title="ML Dataset Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InitRequest(BaseModel):
    prompt: str
    mode: str # 'real' or 'hybrid'
    task: str = "classification"

class ChatRequest(BaseModel):
    message: str

# Global state for prototype (in production use DB/Redis)
CURRENT_DF = None
CURRENT_SCHEMA = None

def apply_llm_pandas_transform(df: pd.DataFrame, instruction: str):
    from groq import Groq
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return df, False, "No GROQ_API_KEY found in environment."

    try:
        client = Groq(api_key=api_key)
        sys_prompt = "You are an expert pandas assistant. Return ONLY valid python code that assigns a new modified dataframe to the variable `df`. The existing dataframe is named `df`. Columns: " + str(list(df.columns)) + ". Instruction: " + instruction + " Do not wrap in ```python or ```"
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": sys_prompt}],
            model="llama3-8b-8192",
        )
        code = chat_completion.choices[0].message.content.strip()
        if code.startswith("```"):
            code = "\n".join(code.split("\n")[1:-1])
            
        print("Generated modification code:", code)
        
        local_scope = {"df": df.copy(), "pd": pd}
        exec(code, {}, local_scope)
        return local_scope["df"], True, "Success"
        
    except Exception as e:
        print("Transform error:", e)
        return df, False, f"Error applied transform: {str(e)}"


@app.post("/api/init_dataset")
async def init_dataset(req: InitRequest):
    global CURRENT_DF
    try:
        # 1. Pipeline entry
        if req.mode == 'real':
            # Discover
            datasets = discover_datasets(req.prompt)
            if not datasets:
                raise HTTPException(400, "No datasets found.")
                
            # Download top 2 to merge
            files = download_datasets(datasets[:2], "./data/raw")
            if not files:
                 raise HTTPException(400, "Failed to download.")
                 
            # Merge Top 2 heuristically
            df_list = [pd.read_csv(f) for f in files]
            master_df = pd.concat(df_list, axis=0, ignore_index=True)
            master_df.drop_duplicates(inplace=True)
            
            master_df.to_csv("./data/processed/master.csv", index=False)
            CURRENT_DF = master_df
            
            return {"status": "success", "message": f"Merged {len(files)} datasets.", "shape": list(master_df.shape)}
            
        elif req.mode == 'hybrid':
            schema = build_schema(req.prompt, 500, req.task, "target")
            path, _ = generate_synthetic_data(schema, "./data/output")
            master_df = pd.read_csv(path)
            CURRENT_DF = master_df
            return {"status": "success", "message": "Synthetic dataset generated.", "shape": list(master_df.shape)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat")
async def chat_update(req: ChatRequest):
    global CURRENT_DF
    if CURRENT_DF is None:
        raise HTTPException(400, "No dataset loaded. Run initialization first.")
        
    # Try an LLM dynamic transform
    new_df, success, msg = apply_llm_pandas_transform(CURRENT_DF, req.message)
    
    if success:
        CURRENT_DF = new_df
        reply = f"Successfully applied changes for: '{req.message}'"
    else:
        reply = f"Operation Failed: {msg}. Please try rewording based on available columns."
        
    return {
        "status": "success" if success else "error", 
        "reply": reply,
        "shape": list(CURRENT_DF.shape)
    }

@app.get("/api/preview")
async def get_preview():
    global CURRENT_DF
    if CURRENT_DF is None:
        return {"data": [], "columns": [], "shape": [0,0]}
        
    head_df = CURRENT_DF.head(100)
    # Handle NaNs for JSON serialization
    head_df = head_df.fillna("NaN")
    
    return {
        "data": head_df.to_dict(orient="records"),
        "columns": list(CURRENT_DF.columns),
        "shape": list(CURRENT_DF.shape)
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
