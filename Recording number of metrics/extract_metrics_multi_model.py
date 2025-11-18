"""
  export OPENAI_API_KEY=sk-...  # define your key 

How to run:
  python extract_metrics_multi_model.py \
    --input "all_model_inference_results.xlsx" \
    --output "AutoMetrics_combined_long.xlsx" \
    --response_cols "deepseek_r1_7b_response,deepseek-reasoner_response,deepseek-chat_response" \
    --model_map "deepseek_r1_7b_response=deepseek_r1_7b,deepseek-reasoner_response=deepseek-reasoner,deepseek-chat_response=deepseek-chat" \
    --chat_model "gpt-4o-mini" \
    --base_url "https://api.openai.com/v1" \
    --rate_limit_per_min 60 \
    --human_rows "1-10,101-110"

Required libraries to install:
  pip install pandas numpy openpyxl tqdm tenacity requests
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential_jitter
from tqdm import tqdm

# ---- Config for metric columns ----
FEATURE_COLS = [
    'X1\u200b: Self-reflection',
    'X2\u200b: Hesitation words',
    'X3\u200b: Logical progression',
    'X4\u200b: Unique Answers',
    'X5\u200b: Number of Loops (A-B-A)',
    'X6\u200b: Contradict w/o revising',
    'X7\u200b: Revise w/o contradicting',
]

# System prompt with definitions and guidelines
SYSTEM_PROMPT = """You are a careful annotator. Extract exact counts from the ASSISTANT'S RESPONSE according to the rubric.
Return ONLY a compact JSON object with integer counts for each field; no extra text.

Definitions:
- X1: Self-reflection = meta-cognitive phrases ("let me think", "I'll reason", "wait", "hold on").
- X2: Hesitation words = "maybe", "perhaps", "might", "possibly", "unless", "not sure".
- X3: Logical progression = markers like "so", "therefore", "hence", "thus", "because", "as a result", "consequently".
- X4: Unique Answers = distinct final answers/solutions (deduplicate exact matches; ignore intermediate notes).
- X5: Number of Loops (A-B-A) = explicit returns to a previously abandoned conclusion / oscillation between alternatives.
- X6: Contradict w/o revising = provides a counterargument but keeps the same final conclusion unmodified.
- X7: Revise w/o contradicting = changes the conclusion without directly refuting the prior one.

Guidelines:
- Count literal occurrences; be conservative; if unsure, pick the lower count.
- Focus on the ASSISTANT response only.
- Return valid JSON with the exact keys below and integer values.
"""

USER_TEMPLATE = """ASSISTANT RESPONSE (to analyze):
{response}

Return JSON with keys:
{{
  "X1: Self-reflection": <int>,
  "X2: Hesitation words": <int>,
  "X3: Logical progression": <int>,
  "X4: Unique Answers": <int>,
  "X5: Number of Loops (A-B-A)": <int>,
  "X6: Contradict w/o revising": <int>,
  "X7: Revise w/o contradicting": <int>,
  "confidence": <float between 0 and 1>
}}
"""

def parse_model_map(s: str):
    """
    Parses "colA=nameA,colB=nameB" into dict {colA: nameA, colB: nameB}
    """
    out = {}
    if not s:
        return out
    for part in [p.strip() for p in s.split(",") if p.strip()]:
        if "=" in part:
            col, name = part.split("=", 1)
            out[col.strip()] = name.strip()
    return out

def parse_list_arg(s: str):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []

def parse_human_rows_spec(spec: str):
    """
    Parse a human rows spec like: "2-11,102-111" (1-based inclusive ranges).
    Returns a Python set of 0-based indices.
    """
    out = set()
    if not spec:
        return out
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    for p in parts:
        if "-" in p:
            a, b = p.split("-")
            a, b = int(a), int(b)
            for i in range(a, b + 1):
                out.add(i - 1)  # convert to 0-based
        else:
            out.add(int(p) - 1)
    return out

@retry(stop=stop_after_attempt(5), wait=wait_exponential_jitter(initial=1, max=20))
def call_chat_api(base_url, api_key, model, system_prompt, user_prompt, temperature=0.0):
    """
    Calls an OpenAI-compatible /chat/completions endpoint.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    data = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"}
    }
    r = requests.post(url, headers=headers, data=json.dumps(data), timeout=120)
    if r.status_code >= 300:
        raise RuntimeError(f"API error {r.status_code}: {r.text[:400]}")
    return r.json()["choices"][0]["message"]["content"]

# Main 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to manually_analyzed_dataset.xlsx")
    ap.add_argument("--output", required=True, help="Output Excel path for long-format combined data")
    ap.add_argument("--response_cols", required=True, help="Comma-separated response column names")
    ap.add_argument("--model_map", required=True, help="Mapping col=model_name, e.g., 'colA=nameA,colB=nameB'")
    ap.add_argument("--chat_model", default="gpt-4o-mini", help="ChatGPT model to use for extraction")
    ap.add_argument("--base_url", default="https://api.openai.com/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--rate_limit_per_min", type=int, default=60, help="Max requests per minute")
    ap.add_argument("--human_rows", default="1-10,101-110", help="1-based inclusive row ranges for gold rows")
    ap.add_argument("--id_cols", nargs="*", default=None, help="Optional ID columns (e.g., 'Question ID', 'Task')")
    args = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not set in the environment.")

    in_path = Path(args.input).expanduser().resolve()
    df = pd.read_excel(in_path)

  
    # there are 'Unnamed' headers and the first row contains expected names
    if any(str(c).startswith("Unnamed") for c in df.columns):
        first_row_vals = df.iloc[0].astype(str).tolist()
        # Check for known columns appearing in first row
        expected_markers = ["prompt_text", "deepseek-chat_response", "deepseek-reasoner_response", "deepseek_r1_7b_response"]
        if any(m in first_row_vals for m in expected_markers):
            df.columns = df.iloc[0].astype(str)
            df = df.iloc[1:].reset_index(drop=True)

    # Identify response columns
    response_cols = parse_list_arg(args.response_cols)
    model_map = parse_model_map(args.model_map)

    # Ensure columns exist
    missing = [c for c in response_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"These response columns were not found in the file: {missing}\n"
                         f"Available columns: {list(df.columns)}")

    # Identify human rows
    human_rows = parse_human_rows_spec(args.human_rows)

    # Choose ID columns if provided; else try common ones that exist
    if args.id_cols:
        id_cols = args.id_cols
    else:
        id_cols = [c for c in ["Question ID", "Task", "source"] if c in df.columns]

    rpm = max(1, int(args.rate_limit_per_min))
    delay = 60.0 / rpm

    # Accumulate long-form records
    out_rows = []

    for col in response_cols:
        model_name = model_map.get(col, col)

        # Iterate each row for this response column
        for idx, response_text in tqdm(list(df[col].items()), desc=f"Annotating {col} -> {model_name}"):
            response_text = "" if pd.isna(response_text) else str(response_text)
            user_prompt = USER_TEMPLATE.format(response=response_text)

            # Call API
            try:
                content = call_chat_api(args.base_url, api_key, args.chat_model, SYSTEM_PROMPT, user_prompt, temperature=0.0)
                data = json.loads(content)
            except Exception:
                data = {}

            # Build output record
            rec = {}
            # IDs / metadata
            for idc in id_cols:
                rec[idc] = df.at[idx, idc] if idc in df.columns else None
            #rec["RowIndex"] = idx + 1  # 1-based index 
            rec["Model"] = model_name
            #rec["ResponseColumn"] = col
            rec["Response"] = response_text
            rec["source"] = "human" if idx in human_rows else "auto"

            # Confidence (if produced)
            rec["confidence"] = data.get("confidence", np.nan)

            # Metrics (map both plain and zero-width variants)
            for k in FEATURE_COLS:
                plain_k = k.replace("\u200b", "")
                val = data.get(plain_k, data.get(k, None))
                try:
                    rec[k] = int(val) if val is not None else np.nan
                except Exception:
                    rec[k] = np.nan

            out_rows.append(rec)
            time.sleep(delay)

    out_df = pd.DataFrame(out_rows)

    # Ensure metric columns exist even if empty 
    for k in FEATURE_COLS:
        if k not in out_df.columns:
            out_df[k] = np.nan

    out_path = Path(args.output).expanduser().resolve()
    out_df.to_excel(out_path, index=False)
    print(f"Saved LONG-FORM combined metrics: {out_path}")
    print(f"Total rows: {len(out_df)}")

if __name__ == "__main__":
    main()
