import pandas as pd
import os
from openai import OpenAI
import google.generativai as genai # Correct import for Google API
from tqdm import tqdm
from time import sleep

INPUT_FILE = '/home/smayilli/Prompt Scripting/master_thesis_dataset.csv'
OUTPUT_FILE = '/home/smayilli/Prompt Scripting/all_model_inference_results.csv'

# Define the models and their specific API setup and parameters
MODELS_TO_RUN = [
    {
        "model_name": "deepseek-r1:7b", 
        "vendor": "ollama",
        "api_key_env": None, # Not needed for local Ollama
        "base_url": "http://localhost:11434/v1", # Local Ollama API endpoint
        "system_prompt": "You are a highly analytical assistant. Please provide a detailed, step-by-step Chain-of-Thought reasoning for the question. Conclude your response by stating the final option letter in a separate line, preceded by 'Final Answer: ' (e.g., 'Final Answer: A').",
        "max_tokens": 2048
    },
    {
        "model_name": "deepseek-reasoner", #DeepSeek-R1
        "vendor": "deepseek",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com/v1",
        "system_prompt": "You are a highly analytical assistant. Please provide a detailed, step-by-step Chain-of-Thought reasoning for the question. Conclude your response by stating the final option letter in a separate line, preceded by 'Final Answer: ' (e.g., 'Final Answer: A').",
        "max_tokens": 2048
    },
    {
        "model_name": "deepseek-chat", # DeepSeek-V3
        "vendor": "deepseek",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com/v1",
        "system_prompt": "You are a highly analytical assistant. Please provide a detailed, step-by-step Chain-of-Thought reasoning for the question. Conclude your response by stating the final option letter in a separate line, preceded by 'Final Answer: ' (e.g., 'Final Answer: A').",
        "max_tokens": 2048 
    }
]

# 1. Load Data
try:
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded dataset with {len(df)} questions.")
except FileNotFoundError:
    print(f"Error: Input file not found at {INPUT_FILE}")
    exit()

# 2. Main Inference Function
def run_inference_for_model(df, model_config):
    """Runs batch inference for a single model using the vendor-specific API client."""
    model_name = model_config['model_name']
    vendor = model_config.get("vendor", "openai")
    # API Key check and client initialization
    api_key = os.environ.get(model_config['api_key_env']) if model_config['api_key_env'] else "ollama"
    if not api_key:
        print(f"Skipping {model_name}: {model_config['api_key_env']} not set.")
        return df

    print(f"\n--- Starting inference for {model_name} ---")
    # Initialize the vendor-specific client
    if vendor == "google":
        # Google uses its own dedicated client
        client = genai.Client(api_key=api_key)
    else: # This handles both OpenAI and Ollama (OpenAI-compatible)
        client = OpenAI(
            api_key=api_key,
            base_url=model_config['base_url']
        )
    response_col = f'{model_name.replace(":", "_")}_response'
    responses = []
    system_prompt = model_config["system_prompt"]
    max_tokens = model_config["max_tokens"]
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Querying {model_name}"):
        prompt = row['prompt_text']
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            llm_response_text = completion.choices[0].message.content.strip()
            # Rate limiting sleep
            sleep(0.5)

        except Exception as e:
            llm_response_text = f"API_ERROR: {e.__class__.__name__} - {e}"
            # Sleep longer on error to avoid being rate-limited
            sleep(5)

        responses.append(llm_response_text)
    # Assign the collected responses to the DataFrame
    df[response_col] = responses
    return df

# 3. Execute for all models
current_df = df.copy()

for model_cfg in MODELS_TO_RUN:
    current_df = run_inference_for_model(current_df, model_cfg)

# 4. Save Final Results
current_df.to_csv(OUTPUT_FILE, index=False)

print(f"\n All inference complete!")
print(f"Final results consolidated into: {OUTPUT_FILE}")