from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import os
import uvicorn
from dotenv import load_dotenv

# Load both .env files
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv()

from phases.phase1_discover import discover_datasets
from phases.phase2_download import download_datasets
from synthetic.generator import generate_synthetic_data
from synthetic.schema_builder import build_schema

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
    mode: str  # 'real' or 'hybrid'
    task: str = "classification"


class ChatRequest(BaseModel):
    message: str


# Global state
CURRENT_DF: pd.DataFrame = None


def parse_cpe_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand a CPE string column into structured fields.
    CPE 2.3 format: cpe:2.3:{part}:{vendor}:{product}:{version}:...
    """
    cpe_col = None
    for c in df.columns:
        if 'cpe' in c.lower() and 'name' in c.lower():
            cpe_col = c
            break
    if cpe_col is None and 'cpe_name' in df.columns:
        cpe_col = 'cpe_name'
    if cpe_col is None:
        return df

    def parse_cpe(cpe_str):
        try:
            parts = str(cpe_str).split(':')
            return {
                'part':    parts[2] if len(parts) > 2 else '',
                'vendor':  parts[3] if len(parts) > 3 else '',
                'name':    parts[4] if len(parts) > 4 else '',
                'version': parts[5] if len(parts) > 5 else '',
            }
        except:
            return {'part': '', 'vendor': '', 'name': '', 'version': ''}

    parsed = df[cpe_col].apply(parse_cpe).apply(pd.Series)
    df = df.rename(columns={cpe_col: 'target'})
    df = pd.concat([parsed, df], axis=1)
    return df


# ─── Rule-based transform engine (no LLM required) ────────────────────────────

def rule_based_transform(df: pd.DataFrame, instruction: str):
    """
    Parse natural-language instructions into pandas operations.
    Supports: drop/remove columns, filter rows, keep N rows, rename columns,
    fill NaN, sort, reset index, and more.
    """
    msg = instruction.lower().strip()
    original_cols = list(df.columns)

    try:
        # ── Row count / limit ───────────────────────────────────────────────
        import re
        m = re.search(r'(?:keep|only|limit|need|want|take)\s+(\d[\d,]*)\s*(?:rows?|records?|samples?|entries?)?', msg)
        if m:
            n = int(m.group(1).replace(',', ''))
            return df.head(n), f"Kept top {n} rows (from {len(df)})"

        # ── CPE / NVD column parsing ─────────────────────────────────────────
        if any(k in msg for k in ['cpe string', 'parse cpe', 'expand cpe', 'name, vendor', 'vendor, version', 'name vendor version']):
            new_df = parse_cpe_column(df)
            if list(new_df.columns) != list(df.columns):
                return new_df, f"Parsed CPE strings into: {list(new_df.columns)}"

        # ── Drop / remove columns ───────────────────────────────────────────
        if any(k in msg for k in ['drop', 'remove', 'delete', 'exclude']):
            cols_to_drop = [c for c in original_cols if c.lower() in msg]
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop)
                return df, f"Dropped columns: {cols_to_drop}"

        # ── Keep / select specific columns ──────────────────────────────────
        if any(k in msg for k in ['keep only', 'select only', 'show only', 'columns:']):
            cols_to_keep = [c for c in original_cols if c.lower() in msg]
            if cols_to_keep:
                df = df[cols_to_keep]
                return df, f"Kept columns: {cols_to_keep}"

        # ── Filter rows by value ─────────────────────────────────────────────
        # e.g. "filter where rating > 4" or "keep apple rows"
        for col in original_cols:
            if col.lower() in msg:
                # Numeric comparisons
                m_gt = re.search(rf'{re.escape(col.lower())}\s*[>]\s*(\d+\.?\d*)', msg)
                m_lt = re.search(rf'{re.escape(col.lower())}\s*[<]\s*(\d+\.?\d*)', msg)
                m_eq = re.search(rf'{re.escape(col.lower())}\s*(?:==|=|is)\s*["\']?(\w[\w\s]*)["\']?', msg)
                if m_gt:
                    val = float(m_gt.group(1))
                    df = df[df[col] > val]
                    return df, f"Filtered {col} > {val} ({len(df)} rows remain)"
                if m_lt:
                    val = float(m_lt.group(1))
                    df = df[df[col] < val]
                    return df, f"Filtered {col} < {val} ({len(df)} rows remain)"
                if m_eq:
                    val = m_eq.group(1).strip()
                    mask = df[col].astype(str).str.lower() == val.lower()
                    if mask.sum() > 0:
                        df = df[mask]
                        return df, f"Filtered {col} = '{val}' ({len(df)} rows remain)"

        # ── Fill missing values ──────────────────────────────────────────────
        if any(k in msg for k in ['fill nan', 'fill missing', 'fill null', 'fillna', 'impute']):
            m_val = re.search(r'(?:fill|replace|impute)\s+(?:with\s+)?(-?[\d.]+|mean|median|mode|zero|0)', msg)
            if m_val:
                v = m_val.group(1)
                if v in ['mean', 'average']:
                    df = df.fillna(df.mean(numeric_only=True))
                elif v == 'median':
                    df = df.fillna(df.median(numeric_only=True))
                elif v == 'mode':
                    df = df.fillna(df.mode().iloc[0])
                else:
                    df = df.fillna(float(v) if '.' in v else int(v))
                return df, "Filled missing values"
            else:
                df = df.dropna()
                return df, f"Dropped NaN rows — {len(df)} rows remain"

        # ── Drop NaN rows ────────────────────────────────────────────────────
        if any(k in msg for k in ['drop nan', 'drop null', 'drop missing', 'remove null', 'remove nan']):
            before = len(df)
            df = df.dropna()
            return df, f"Dropped NaN rows: {before - len(df)} removed, {len(df)} remain"

        # ── Sort ─────────────────────────────────────────────────────────────
        if 'sort' in msg:
            asc = 'desc' not in msg and 'descending' not in msg
            for col in original_cols:
                if col.lower() in msg:
                    df = df.sort_values(col, ascending=asc)
                    return df, f"Sorted by {col} ({'asc' if asc else 'desc'})"

        # ── Reset index ──────────────────────────────────────────────────────
        if 'reset index' in msg:
            df = df.reset_index(drop=True)
            return df, "Reset index"

        # ── Deduplicate ──────────────────────────────────────────────────────
        if any(k in msg for k in ['deduplicate', 'drop duplicates', 'remove duplicates', 'unique']):
            before = len(df)
            df = df.drop_duplicates()
            return df, f"Removed {before - len(df)} duplicate rows, {len(df)} remain"

        # ── Generate N rows (only valid for synthetic data) ──────────────────
        m_gen = re.search(r'generate\s+(\d[\d,]*)\s*(?:rows?|records?|samples?)?', msg)
        if m_gen:
            n = int(m_gen.group(1).replace(',', ''))
            return df.head(n), f"Showing {n} rows (use Hybrid Mix mode to generate synthetic data)"

        return df, None  # Let caller fall back to LLM

    except Exception as e:
        return df, f"Rule engine error: {e}"


def llm_transform(df: pd.DataFrame, instruction: str):
    """Try Groq LLM for complex transforms not handled by rules."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None, "No GROQ_API_KEY available for complex transforms"
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        prompt = (
            f"Return ONLY valid Python code (no markdown). "
            f"The existing dataframe is `df`. Columns: {list(df.columns)}. "
            f"Instruction: {instruction}. "
            f"Assign result back to `df`."
        )
        resp = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama3-8b-8192",
            temperature=0.1
        )
        code = resp.choices[0].message.content.strip()
        if code.startswith("```"):
            code = "\n".join(code.split("\n")[1:-1])
        scope = {"df": df.copy(), "pd": pd}
        exec(code, {}, scope)
        return scope["df"], None
    except Exception as e:
        return None, str(e)


def apply_transform(df: pd.DataFrame, instruction: str):
    """Try rule-based first, fall back to LLM."""
    new_df, msg = rule_based_transform(df, instruction)
    if msg is not None:
        if "error" in msg.lower():
            return df, False, msg
        return new_df, True, msg

    # Rule engine couldn't handle — try LLM
    ldf, err = llm_transform(df, instruction)
    if ldf is not None:
        return ldf, True, f"Applied: '{instruction}'"
    return df, False, f"Could not apply '{instruction}'. Try: 'keep 5000 rows', 'drop [column]', 'filter [col] > [value]'"


# ─── Smart column alignment ────────────────────────────────────────────────────

def align_columns_heuristic(base_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    """Rename target columns to match base columns using string similarity."""
    from difflib import SequenceMatcher

    base_cols  = list(base_df.columns)
    target_cols = list(target_df.columns)
    mapping = {}

    for tc in target_cols:
        best_match, best_score = None, 0
        for bc in base_cols:
            score = SequenceMatcher(None, tc.lower(), bc.lower()).ratio()
            if score > best_score and score > 0.6:
                best_match, best_score = bc, score
        if best_match and best_match not in mapping.values():
            mapping[tc] = best_match

    if mapping:
        print(f"Column alignment mapping: {mapping}")
        target_df = target_df.rename(columns=mapping)
    return target_df


# ─── API Endpoints ─────────────────────────────────────────────────────────────

@app.post("/api/init_dataset")
async def init_dataset(req: InitRequest):
    global CURRENT_DF
    try:
        if req.mode == 'real':
            datasets = discover_datasets(req.prompt)
            if not datasets:
                return {
                    "status": "error",
                    "error": "No datasets found",
                    "reason": "no_results",
                    "suggestion": "Try broader terms or switch to Hybrid Mix mode"
                }

            files = download_datasets(datasets[:2], "./data/raw")
            if not files:
                return {"status": "error", "error": "Download failed", "reason": "download_failed"}

            df_list = [pd.read_csv(f, low_memory=False) for f in files]
            if len(df_list) > 1:
                df_list[1] = align_columns_heuristic(df_list[0], df_list[1])

            master_df = pd.concat(df_list, axis=0, ignore_index=True)
            master_df.drop_duplicates(inplace=True)

            # Drop columns with >60% NaN
            thresh = int(len(master_df) * 0.4)
            master_df = master_df.dropna(axis=1, thresh=thresh)

            os.makedirs("./data/processed", exist_ok=True)
            master_df.to_csv("./data/processed/master.csv", index=False)
            CURRENT_DF = master_df

            return {
                "status": "success",
                "message": f"Merged {len(files)} dataset(s) — {master_df.shape[0]} rows × {master_df.shape[1]} cols",
                "shape": list(master_df.shape)
            }

        elif req.mode == 'hybrid':
            schema = build_schema(req.prompt, 500, req.task, "target")
            path, _ = generate_synthetic_data(schema, "./data/output")
            master_df = pd.read_csv(path)
            CURRENT_DF = master_df
            return {
                "status": "success",
                "message": f"Synthetic dataset generated — {master_df.shape[0]} rows × {master_df.shape[1]} cols",
                "shape": list(master_df.shape)
            }

    except Exception as e:
        print(f"init_dataset error: {e}")
        return {"status": "error", "error": str(e)}


@app.post("/api/chat")
async def chat_update(req: ChatRequest):
    global CURRENT_DF
    if CURRENT_DF is None:
        return {"status": "error", "reply": "No dataset loaded yet. Please submit your idea first."}

    new_df, success, reply = apply_transform(CURRENT_DF, req.message)

    if success:
        CURRENT_DF = new_df

    return {
        "status": "success" if success else "error",
        "reply": reply,
        "shape": list(CURRENT_DF.shape)
    }


@app.get("/api/preview")
async def get_preview():
    global CURRENT_DF
    if CURRENT_DF is None:
        return {"data": [], "columns": [], "shape": [0, 0]}

    head = CURRENT_DF.head(200).fillna("").astype(str)
    return {
        "data": head.to_dict(orient="records"),
        "columns": list(CURRENT_DF.columns),
        "shape": list(CURRENT_DF.shape)
    }


@app.post("/api/reset")
async def reset_dataset():
    global CURRENT_DF
    CURRENT_DF = None
    return {"status": "success", "message": "Dataset cleared"}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
