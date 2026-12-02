import pandas as pd
import yaml
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

with open(REPO_ROOT / "config.yaml", "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

with open(REPO_ROOT / "prompts.yaml", "r", encoding="utf-8") as file:
    PROMPTS = yaml.safe_load(file)


def repo_path(path_text):
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


llm_notes_path = repo_path(CONFIG["outputs"]["preprocessing"]) / "llm_notes.csv"
outcomeval_result_df = pd.read_csv(llm_notes_path)


from dotenv import load_dotenv, find_dotenv
from openai import AzureOpenAI
import os


load_dotenv(repo_path(CONFIG["environment"]["dotenv"])) 

API_KEY = os.environ.get('API_KEY')  
API_VERSION = os.environ.get('API_VERSION')
RESOURCE_ENDPOINT = os.environ.get('RESOURCE_ENDPOINT')
MODEL_DEPLOYMENT = os.environ.get('MODEL_DEPLOYMENT')

client = AzureOpenAI(
    api_key=API_KEY,
    api_version=API_VERSION,
    azure_endpoint=RESOURCE_ENDPOINT,
)

deployment = MODEL_DEPLOYMENT


cpsp_prompt = PROMPTS["llm_processing"]["system_prompt"]


import json
import tiktoken
import pandas as pd
import os

# Function to count tokens in text
def count_tokens(text: str) -> int:
    encoding = tiktoken.get_encoding('o200k_base')  # Adjust encoding if needed for the model
    return len(encoding.encode(text))

# Function to calculate the cost of tokens
def get_token_cost(token_count: int, input_cost_per_1k: float, output_cost_per_1k: float, is_prompt: bool) -> float:
    if is_prompt:
        return (token_count / 1000) * input_cost_per_1k
    else:
        return (token_count / 1000) * output_cost_per_1k

# Prices for input and output tokens per 1,000 tokens
input_cost_per_1k = 0.00175  # Example cost per 1k tokens for input
output_cost_per_1k = 0.014   # Example cost per 1k tokens for output

# Core CPSP adjudication function
def ask_openai_cpsp(patient_info, concatenated_text, deployment, client, cpsp_prompt):
    # System message with CPSP definition and rules
    system_message = {"role": "system", "content": cpsp_prompt}

    # User message with patient info + notes
    user_message = {
        "role": "user",
        "content": PROMPTS["llm_processing"]["user_prompt"].format(
            patient_surgery_id=patient_info["patient_surgery_id"],
            primary_procedure=patient_info["primary_procedure"],
            surgery_date=patient_info["surgery_date"],
            concatenated_text=concatenated_text,
        ),
    }

    messages = [system_message, user_message]

    # Schema: no more "question", only single decision per patient
    response_schema = {
        "type": "object",
        "properties": {
            "explanation": {"type": "string"},
            "answer": {"type": "string"},
            "evidence": {
                "type": "array",
                "items": {"type": "string"}
            }
        },
        "required": ["explanation", "answer", "evidence"],
        "additionalProperties": False
    }

    # Count tokens for the prompt
    prompt_token_count = count_tokens(user_message["content"])

    # Call OpenAI
    response = client.chat.completions.create(
        model=deployment,
        messages=messages,
        n=1,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "cpsp_adjudication",
                "schema": response_schema,
                "strict": True
            }
        }
    )

    response_content = response.choices[0].message.content
    response_json = json.loads(response_content)

    # Wrap into DataFrame
    df_response = pd.DataFrame([{
        "patient_surgery_id": patient_info.get("patient_surgery_id", ""),
        "language_model_explanation": response_json.get("explanation", ""),
        "language_model_answer": response_json.get("answer", ""),
        "language_model_evidence": response_json.get("evidence", [])
    }])

    # Token + cost tracking
    response_token_count = count_tokens(json.dumps(response_json))
    prompt_cost = get_token_cost(prompt_token_count, input_cost_per_1k, output_cost_per_1k, True)
    response_cost = get_token_cost(response_token_count, input_cost_per_1k, output_cost_per_1k, False)
    total_cost = prompt_cost + response_cost

    df_token_counts = pd.DataFrame([{
        "patient_surgery_id": patient_info['patient_surgery_id'],
        "prompt_tokens": prompt_token_count,
        "response_tokens": response_token_count,
        "prompt_cost": prompt_cost,
        "response_cost": response_cost,
        "total_cost": total_cost
    }])

    return df_response, df_token_counts


def save_progress(token_data, response_data, error_ids, save_path, filename_prefix):
    token_df = pd.concat(token_data, ignore_index=True)
    response_df = pd.concat(response_data, ignore_index=True)

    token_df.to_csv(os.path.join(save_path, f'{filename_prefix}_tokens.csv'), index=False)
    response_df.to_csv(os.path.join(save_path, f'{filename_prefix}_responses.csv'), index=False)

    with open(os.path.join(save_path, f'{filename_prefix}_error_ids.txt'), 'w') as f:
        for error_id in error_ids:
            f.write(f"{error_id}\n")


import os, time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

def process_patient_cpsp(row, deployment, client, text_col, cpsp_prompt):
    """Process a single patient for CPSP evaluation."""
    try:
        patient_data = {
            'patient_surgery_id': row['patient_surgery_id'],
            'primary_procedure': row['primary_procedure'],
            'surgery_date': row['surgery_date']
        }
        concatenated_text = row[text_col]

        if pd.isna(concatenated_text) or concatenated_text is None:
            return row['patient_surgery_id'], None, None, None  # Skip if no text

        df_response, df_token = ask_openai_cpsp(patient_data, concatenated_text, deployment, client, cpsp_prompt)
        return row['patient_surgery_id'], df_token, df_response, None

    except Exception as e:
        if "Rate limit" in str(e):
            return row['patient_surgery_id'], None, None, "RateLimitError"
        return row['patient_surgery_id'], None, None, str(e)


def process_dataframe_for_patients(
    df, deployment, client, text_col, cpsp_prompt,
    save_interval=100, initial_max_workers=10,
    save_path=repo_path(CONFIG["outputs"]["language_model"]),
    filename_prefix="output", reprocess_all=False
):
    all_token_data, all_response_data, error_ids = [], [], []

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    processed_ids = set()
    if not reprocess_all:
        try:
            saved_df_tokens = pd.read_csv(os.path.join(save_path, f'{filename_prefix}_tokens.csv'))
            saved_df_responses = pd.read_csv(os.path.join(save_path, f'{filename_prefix}_responses.csv'))
            all_token_data, all_response_data = [saved_df_tokens], [saved_df_responses]
            processed_ids = set(saved_df_tokens['patient_surgery_id'].unique())
            print(f"Loaded previous progress. {len(processed_ids)} rows already processed.")
        except FileNotFoundError:
            print("No previous progress found. Starting fresh.")

    df_to_process = df[~df['patient_surgery_id'].isin(processed_ids)]
    total_rows = len(df_to_process)
    print(f"Total new rows to process: {total_rows}")

    max_workers = initial_max_workers
    start_time = time.time()
    completed_rows = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_patient_cpsp, row, deployment, client, text_col, cpsp_prompt): row['patient_surgery_id']
            for _, row in df_to_process.iterrows()
        }

        for future in as_completed(futures):
            patient_surgery_id = futures[future]
            try:
                pid, df_token, df_response, error = future.result()

                if error:
                    if error == "RateLimitError":
                        print(f"Rate limit hit. Backing off...")
                        time.sleep(120)
                        max_workers = max(1, max_workers - 5)
                        executor._max_workers = max_workers
                        print(f"Reduced max_workers to {max_workers}")
                        continue
                    else:
                        print(f"Error processing patient ID {pid}: {error}")
                        error_ids.append(pid)
                else:
                    if df_token is not None:
                        all_token_data.append(df_token)
                    if df_response is not None:
                        all_response_data.append(df_response)
                    processed_ids.add(pid)

                completed_rows += 1

                # Save progress
                if completed_rows % save_interval == 0 or completed_rows == total_rows:
                    save_progress(all_token_data, all_response_data, error_ids, save_path, filename_prefix)
                    elapsed = time.time() - start_time
                    avg_time = elapsed / completed_rows
                    remaining = total_rows - completed_rows
                    eta = remaining * avg_time
                    print(f"[{datetime.now()}] Progress saved after {completed_rows} rows. "
                          f"Remaining: {remaining}, Avg/row: {avg_time:.2f}s, "
                          f"ETA: {eta/60:.2f}m.")

            except Exception as e:
                print(f"Error with future for patient ID {patient_surgery_id}: {e}")
                error_ids.append(patient_surgery_id)

    save_progress(all_token_data, all_response_data, error_ids, save_path, filename_prefix)
    print("Final progress saved.")

    final_token_df = pd.concat(all_token_data, ignore_index=True)
    final_response_df = pd.concat(all_response_data, ignore_index=True)

    return final_token_df, final_response_df, error_ids


pain_final_token_df, pain_final_response_df, pain_error_ids = process_dataframe_for_patients(
df=outcomeval_result_df,
deployment=deployment,          # your model/deployment name
client=client,                  # your OpenAI client
text_col='concatenated_pain_text',  # column with your notes
cpsp_prompt=cpsp_prompt,        # the CPSP prompt string
filename_prefix='approach1',
reprocess_all=True
)

