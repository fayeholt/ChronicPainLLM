import pandas as pd
import yaml
import nltk
import string
import re
from pathlib import Path
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[1]

with open(REPO_ROOT / "config.yaml", "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


def repo_path(path_text):
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def load_source_csv(key):
    df = pd.read_csv(repo_path(CONFIG["source_data"][key]))
    if "patient_id" in df.columns:
        df["patient_id"] = df["patient_id"].astype(str)
    if "surgery_case_id" in df.columns:
        df["surgery_case_id"] = df["surgery_case_id"].astype(str)
    return df


# Load source data.
goldstandard_neuro_spine_cases = load_source_csv("gold_standard")
df1 = load_source_csv("validation_notes")
fullnotes_preopeval = load_source_csv("preoperative_notes")
fullnotes_postop_eval = load_source_csv("postoperative_notes")



notes = df1.copy()
notes = notes[notes['patient_id'].isin(goldstandard_neuro_spine_cases['patient_id'])]


# --- 1. Use notes columns directly ---
target_cols = notes.columns

# --- 2. Simple align function ---
def align_to_notes(df):
    df = df.copy()
    return df.reindex(columns=target_cols)

# --- 3. Align both datasets ---
preop_aligned = align_to_notes(fullnotes_preopeval)
postop_aligned = align_to_notes(fullnotes_postop_eval)

# --- 4. Combine new datasets ---
new_notes = pd.concat([preop_aligned, postop_aligned], ignore_index=True)

# --- 5. Remove duplicates based on note_text ---
existing_text = set(notes['note_text'].dropna())
new_notes = new_notes[~new_notes['note_text'].isin(existing_text)]


# --- 6. Remove duplicates within new data ---
new_notes = new_notes.drop_duplicates(subset=['note_text'])


# --- 7. Append to notes ---
notes = pd.concat([notes, new_notes], ignore_index=True)


valid_note_types = ['Progress Notes', 'Brief Op Note', 'Operative Report', 'Interval H&P Note', 
                    'Consults', 'Telephone Encounter', 'Assessment & Plan Note', 'Discharge Summary', 
                    'RN Note', 'ED Provider Notes', 'H&P', 'H&P (View-Only)', 'Result Encounter Note', 'Interdisciplinary',
                    'Procedures', 'Significant Event', 'Significant Event', 'ED Notes', 'Student Note', 'Group Note', 'Interim Summary',
                   'replaced' ] # add to this as needed for a specific institution or use case

notes = notes[notes['note_type'].isin(valid_note_types)].copy()
notes['note_text'] = notes['note_text'].fillna('')


# Example usage - again add to and adjust as needed:
meaningless_sentences_list = [
    "Please see Chart Review for additional result details.",
]


def remove_meaningless_sentences_from_text(text, sentences_to_remove):
    # Function to normalize a sentence by removing numbers and excess spaces
    def normalize_sentence(sentence):
        sentence = re.sub(r'\d+', '', sentence)  # Remove numbers
        sentence = re.sub(r'\s+', ' ', sentence).strip()  # Remove excess spaces
        return sentence.lower()

    # Normalize the sentences to remove
    normalized_sentences_to_remove = {normalize_sentence(sentence) for sentence in sentences_to_remove}
    
    # Split the text into sentences
    sentences = sent_tokenize(text)
    
    # Filter out sentences that match any of the normalized sentences to remove
    remaining_sentences = [sentence for sentence in sentences if normalize_sentence(sentence) not in normalized_sentences_to_remove]
    
    # Join the remaining sentences back into a single string
    cleaned_text = ' '.join(remaining_sentences)
    
    return cleaned_text

# Exclusion: drop rows where service is "Pharmacy"
cond_not_pharmacy = notes['note_author_service'] != 'Pharmacy'

# Filter: keep rows where (specialty OR service allowed) AND not Pharmacy
notes = notes[cond_not_pharmacy]

notes['cleaned_note_text'] = notes['note_text'].apply(lambda text: remove_meaningless_sentences_from_text(text, meaningless_sentences_list))


import re

# Function to split text into sentences
def split_sentences(text):
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|•|\?|#|:|-)\s', text)
    return sentences

# Function to exclude sentences with more than 50 words
# and sentences containing "#tablet", "tablets", or "tabs"
def is_valid_sentence(sentence):
    word_count = len(sentence.split())
    excluded_terms = ["tablet", "tablets", "tabs", "take"]
    if word_count > 50:
        return False
    if any(term in sentence for term in excluded_terms):
        return False
    return True

# Function to extract and handle pain-related sentences
def extract_pain_sentences(text):
#    if not pain_in_first_100_words(text): #Removed because low cost to process more words
#        return ""
    
    sentences = split_sentences(text)
    pain_sentences = []
    pain_indices = []
    
    # Identify sentences containing "pain" and exclude those with invalid word counts
    for i, sentence in enumerate(sentences):
        if re.search(r'\bpain\b', sentence, flags=re.IGNORECASE) and is_valid_sentence(sentence):
            pain_indices.append(i)
    
    # If no valid "pain" sentences are found, return an empty string
    if not pain_indices:
        return ""
    
    # Group consecutive pain sentences into blocks, including surrounding context
    pain_blocks = []
    current_block = [pain_indices[0]]
    
    for i in range(1, len(pain_indices)):
        if pain_indices[i] - pain_indices[i - 1] <= 3:
            current_block.append(pain_indices[i])
        else:
            pain_blocks.append(current_block)
            current_block = [pain_indices[i]]
    
    pain_blocks.append(current_block)  # Add the last block

    # Collect sentences around each block, ensuring no duplicates
    extracted_sentences = []
    for block in pain_blocks:
        start_idx = max(0, block[0] - 3)  # Collect context before the pain sentence
        end_idx = min(len(sentences), block[-1] + 4)  # Collect context after the pain sentence
        extracted_sentences.extend(sentences[start_idx:end_idx])

    # Combine the extracted sentences into a single string
    pain_text = ' '.join(extracted_sentences)

    # If the resulting text exceeds 500 words, remove context sentences from the end
    if len(pain_text.split()) > 500:
        # Identify sentences that do not contain "pain" (context sentences)
        context_sentences = [s for s in extracted_sentences if not re.search(r'\bpain\b', s, flags=re.IGNORECASE)]
        word_count = len(pain_text.split())
        
        # Remove context sentences from the end until the word count is 500 or fewer
        for sentence in reversed(context_sentences):
            sentence_word_count = len(sentence.split())
            if word_count - sentence_word_count > 500:
                extracted_sentences.remove(sentence)
                word_count -= sentence_word_count
            else:
                break  # Stop when we are close to 500 words

        # Recreate the final text after removing excess context
        pain_text = ' '.join(extracted_sentences)

    return pain_text

# Apply the function to extract pain-related notes
notes['pain_text'] = notes['note_text'].apply(extract_pain_sentences)


import pandas as pd

def safe_parse_datetime(series, colname=""):
    # First attempt: general parser
    parsed = pd.to_datetime(series, errors="coerce")

    # Identify which rows failed
    needs_fix = parsed.isna() & series.notna()

    if needs_fix.any():
        print(f"⚠️ {needs_fix.sum()} rows in '{colname}' failed initial parse. Retrying with fractional seconds format...")
        # Show the actual rows that failed
        #print(series.loc[needs_fix].to_string())

        # Retry parse for those rows with explicit microseconds format
        parsed.loc[needs_fix] = pd.to_datetime(
            series.loc[needs_fix], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce"
        )
    return parsed

# Keep notes within 1 year before booking date
def filter_prebooking(df):
    return df[
        (df['note_datetime'] < df['surgery_date']) &
        (df['note_datetime'] >= df['surgery_date'] - pd.Timedelta(days=365))
    ]


# Keep notes from 1 year before and after surgery
def filter_outcomevalidation(df):
    return df[
        (df['note_datetime'] >= df['surgery_date'] - pd.Timedelta(days=365)) &
        (df['note_datetime'] <= df['surgery_date'] + pd.Timedelta(days=365))
    ]
    
def concatenate_pain_notes(cases_df, notes_df, filter_func, word_limit=20000, separate_sections=False):
    merged_df = pd.merge(
        cases_df[["patient_id", "patient_surgery_id", "surgery_date"]],
        notes_df, on="patient_id", how="left"
    )
    for col in ["note_datetime", "surgery_date"]:
        merged_df[col] = safe_parse_datetime(merged_df[col], colname=col)
        
    filtered_notes = filter_func(merged_df).assign(
        pain_text_wordcount=lambda df: df["pain_text"].fillna("").str.split().str.len()
    )

    # Trim to word limit
    word_counts = filtered_notes.groupby("patient_surgery_id")["pain_text_wordcount"].sum().reset_index()
    for idx in word_counts.loc[word_counts["pain_text_wordcount"] > word_limit, "patient_surgery_id"]:
        while filtered_notes.loc[filtered_notes["patient_surgery_id"]==idx,"pain_text_wordcount"].sum() > word_limit:
            filtered_notes = filtered_notes.drop(
                filtered_notes[filtered_notes["patient_surgery_id"]==idx].sort_values("pain_text_wordcount", ascending=False).index[0]
            )


    def concatenate_column_text(group, col, section=None):
        texts, out = set(), []
        for _, r in group.iterrows():
            if pd.notna(r[col]) and (txt := r[col].strip()) and txt not in texts:
                meta = (f"Note Entry Time: {r['note_datetime']}\nNote Type: {r['note_type']}\n"
                        f"Signer Service: {r['note_author_service']}\nSigner Name and NPI: {r['note_author_name_and_identifier']}\n"
                        f"Signer Type List: {r['note_author_role']}\nSigner Specialty List: {r['note_author_specialty']}")
                out.append(f"{meta}\nPain Text: {txt}"); texts.add(txt)
        headers = {
            "after_3mo": "These are the pain excerpts after 3 months post–surgery to determine whether patient has post-surgical pain:\n\n",
            "surgery_to_3mo": "These are the pain excerpts between surgery and 3 months post–surgery for context:\n\n",
            "before_surgery": "These are the pain excerpts within one year before admission to determine pre-surgical pain if patient's post-surgical pain worsened or improved:\n\n"
        }
        return headers.get(section,"") + ("\n\n".join(out) if out else f"No pain excerpts found for {section}.\n")
    
    pain_text_concat = (
        filtered_notes.groupby("patient_surgery_id").apply(
            lambda g: (
                (
                    (concatenate_column_text(
                        g[g["note_datetime"] > g["surgery_date"].iloc[0] + pd.Timedelta(days=90)],
                        "pain_text", "after_3mo"
                    ) or "")
                    + "\n\n" +
                    (concatenate_column_text(
                        g[(g["note_datetime"] >= g["surgery_date"].iloc[0]) &
                          (g["note_datetime"] <= g["surgery_date"].iloc[0] + pd.Timedelta(days=90))],
                        "pain_text", "surgery_to_3mo"
                    ) or "")
                    + "\n\n" +
                    (concatenate_column_text(
                        g[g["note_datetime"] < g["surgery_date"].iloc[0]],
                        "pain_text", "before_surgery"
                    ) or "")
                ).strip()
                if separate_sections else concatenate_column_text(g,"pain_text")
            )
        ).reset_index(name="concatenated_pain_text")
    )


    return pain_text_concat, pd.merge(cases_df, pain_text_concat, on="patient_surgery_id", how="left")


# Run the function
cases_df = goldstandard_neuro_spine_cases.copy()
cases_df['patient_surgery_id'] = (cases_df['patient_id'].astype(str) + '_' + pd.to_datetime(cases_df['surgery_date'], format='mixed', errors='coerce').dt.strftime('%Y-%m-%d'))


outcomeval_pain_text_concat, outcomeval_result_df = concatenate_pain_notes(cases_df, notes, filter_func=filter_outcomevalidation, separate_sections=True)

# Save the LLM-ready notes for the next pipeline stage.
preprocessing_output_dir = repo_path(CONFIG["outputs"]["preprocessing"])
preprocessing_output_dir.mkdir(parents=True, exist_ok=True)
outcomeval_result_df.to_csv(preprocessing_output_dir / "llm_notes.csv", index=False)
