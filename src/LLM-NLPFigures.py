# Import relevant packages
import pandas as pd
import yaml
from pathlib import Path
import numpy as np
import os
import re
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
from IPython.display import display
from scipy.stats import norm
from statsmodels.stats.contingency_tables import mcnemar

REPO_ROOT = Path(__file__).resolve().parents[1]

with open(REPO_ROOT / "config.yaml", "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

with open(REPO_ROOT / "prompts.yaml", "r", encoding="utf-8") as file:
    PROMPTS = yaml.safe_load(file)


def repo_path(path_text):
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


FIGURE_OUTPUT_DIR = repo_path(CONFIG["outputs"]["figures"])
FIGURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_config_csv(section, key):
    df = pd.read_csv(repo_path(CONFIG[section][key]))
    if "patient_id" in df.columns:
        df["patient_id"] = df["patient_id"].astype(str)
    if "surgery_case_id" in df.columns:
        df["surgery_case_id"] = df["surgery_case_id"].astype(str)
    return df


# Source data supplied by the user.
goldstandard_neuro_spine_cases = load_config_csv("source_data", "gold_standard")
neuro_spine_cases = load_config_csv("source_data", "predictor_data")

# Files produced by the included preprocessing and LLM scripts.
llm_notes = pd.read_csv(repo_path(CONFIG["outputs"]["preprocessing"]) / "llm_notes.csv")
for column in ["patient_id", "surgery_case_id"]:
    if column in llm_notes.columns:
        llm_notes[column] = llm_notes[column].astype(str)

approach1 = pd.read_csv(repo_path(CONFIG["outputs"]["language_model"]) / "approach1_responses.csv")
approach1tokens = pd.read_csv(repo_path(CONFIG["outputs"]["language_model"]) / "approach1_tokens.csv")

# Analysis inputs produced outside the scripts included in this repository.
stochastic = load_config_csv("analysis_inputs", "repeated_language_model_runs")
substance_adversarial = load_config_csv("analysis_inputs", "substance_use_stress_test_responses")
depression_adversarial = load_config_csv("analysis_inputs", "depression_stress_test_responses")
social_adversarial = load_config_csv("analysis_inputs", "social_support_stress_test_responses")
reverse_positionality = load_config_csv("analysis_inputs", "reverse_positionality_responses")
llm_approach2_simplecomp = load_config_csv("analysis_inputs", "simple_comparison_responses")
gpt_df_errors = load_config_csv("analysis_inputs", "language_model_error_review")
nlp_df_errors = load_config_csv("analysis_inputs", "natural_language_processing_error_review")
nlp_notes = load_config_csv("analysis_inputs", "natural_language_processing_notes")
nlp_df = load_config_csv("analysis_inputs", "natural_language_processing_predictions")
chronicpainnlp_expanded = load_config_csv("analysis_inputs", "expanded_natural_language_processing_predictions")
df_ps = load_config_csv("analysis_inputs", "secondary_physician_labels")

# Load all precomputed LLM prompt iterations used for the iteration analysis.
base_path = str(repo_path(CONFIG["analysis_inputs"]["prompt_iteration_pattern"]))
iterations = {}
for i in range(1, 8):
    iterations[i] = pd.read_csv(base_path.format(i))


#Cleaning ID Labels and merging neuro-spine-specific descriptors into cohort
goldstandard_neuro_spine_cases['GoldStandard'] = (goldstandard_neuro_spine_cases['physician_chronic_pain_label_1'].combine_first(goldstandard_neuro_spine_cases['physician_chronic_pain_label_2']))

goldstandard_neuro_spine_cases['GoldStandard_Labeled'] = (
    goldstandard_neuro_spine_cases['GoldStandard']
    .astype(str).str.strip().replace({
        'Yes': 1,
        'No': 0,
        'Exclude': 2,
        'Exclude (fall)': 2,
        'Exclude (infection/AMS)': 2,
        'Uncertain': 3
    })
)

shared_cols = [
    col for col in neuro_spine_cases.columns
    if col in goldstandard_neuro_spine_cases.columns
    and col not in ['patient_id', 'surgery_case_id']
]

#Merging neuro-spine specific descriptors into cohort
neuro_spine_cases_filtered = neuro_spine_cases.drop(columns=shared_cols)
goldstandard_neuro_spine_cases = goldstandard_neuro_spine_cases.merge(neuro_spine_cases_filtered, on=['patient_id', 'surgery_case_id'], how='left')
goldstandard_neuro_spine_cases['patient_surgery_id'] = (goldstandard_neuro_spine_cases['patient_id'].astype(str) + '_' + pd.to_datetime(goldstandard_neuro_spine_cases['surgery_date'], format='mixed', errors='coerce').dt.strftime('%Y-%m-%d'))


#Examining GPT-5.2 performance using clinical text after approach 1 pre-processing across iterative changes to the prompt

# ==============================
# MERGE ALL ITERATIONS
# ==============================
merged_df = goldstandard_neuro_spine_cases.copy()

for i, temp in iterations.items():

    temp = temp[['patient_surgery_id', 'language_model_answer', 'language_model_evidence', 'language_model_explanation']].rename(columns={
        'language_model_answer': f'iteration{i}_approach1_language_model_answer',
        'language_model_evidence': f'iteration{i}_approach1_language_model_evidence',
        'language_model_explanation': f'iteration{i}_approach1_language_model_explanation'
    })

    merged_df = merged_df.merge(temp, on='patient_surgery_id', how='left')
    
# ==============================
# FILTER TRAIN, keeping only certain CPSP classification cases
# ==============================
df = merged_df.copy()
df = df[df['dataset_split'] == 'Train']
df = df[df['GoldStandard_Labeled'].isin([0, 1])]

# ==============================
# METRIC FUNCTION
# ==============================
def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    f1 = f1_score(y_true, y_pred, zero_division=0)
    prevalence = np.mean(y_pred)

    return f1, spec, prevalence

# ==============================
# BOOTSTRAP F1 CONFIDENCE INTERVAL
# ==============================
def bootstrap_metrics(df, true_col, pred_col, n_boot=1000, seed=42):

    temp = df[[true_col, pred_col]].dropna()

    y_true = temp[true_col].to_numpy()
    y_pred = temp[pred_col].to_numpy()

    n = len(temp)
    rng = np.random.default_rng(seed)

    boot_f1 = []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)

        f1 = f1_score(
            y_true[idx],
            y_pred[idx],
            zero_division=0
        )

        boot_f1.append(f1)

    return {
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'F1_lower': np.percentile(boot_f1, 2.5),
        'F1_upper': np.percentile(boot_f1, 97.5)
    }

# ==============================
# LOOP THROUGH ITERATIONS
# ==============================
results = []

for i in range(1, 8):
    col = f'iteration{i}_approach1_language_model_answer'

    if col not in df.columns:
        continue

    temp = df[['GoldStandard_Labeled', col]].dropna().copy()
    temp['pred'] = temp[col].map({'Yes': 1, 'No': 0})
    temp = temp[temp['pred'].isin([0, 1])]

    if len(temp) == 0:
        continue

    f1, spec, prev = compute_metrics(
        temp['GoldStandard_Labeled'],
        temp['pred']
    )

    # Bootstrap 95% F1 confidence interval
    res = bootstrap_metrics(
        temp,
        'GoldStandard_Labeled',
        'pred',
        n_boot=1000
    )

    results.append({
        'Iteration': f'LLM_iteration{i}',
        'F1': round(f1, 3),
        'F1 (95% CI)': (
            f"{f1:.3f} "
            f"({res['F1_lower']:.3f}–{res['F1_upper']:.3f})"
        ),
        'Specificity': round(spec, 3),
        'Predicted Prevalence': round(prev, 3),
        'N': len(temp)
    })

# ==============================
# FINAL TABLE
# ==============================
results_df = pd.DataFrame(results)
results_df


#Re-constructed NLP final iteration for confidence intervals

# ==============================
# NLP REPORTED METRICS
# ==============================
f1_reported = 0.89
specificity_reported = 0.97
prevalence_reported = 0.20
n = 44

# ==============================
# RECONSTRUCT NLP CONFUSION MATRIX
# ==============================
tp, fp, fn, tn = 8, 1, 1, 34

nlp_reconstructed_df = pd.DataFrame({
    'GoldStandard_Labeled': [1]*tp + [0]*fp + [1]*fn + [0]*tn,
    'pred':                [1]*tp + [1]*fp + [0]*fn + [0]*tn
})

# ==============================
# COMPUTE + BOOTSTRAP METRICS
# ==============================
f1, spec, prev = compute_metrics(
    nlp_reconstructed_df['GoldStandard_Labeled'],
    nlp_reconstructed_df['pred']
)

res_nlp = bootstrap_metrics(
    nlp_reconstructed_df, 'GoldStandard_Labeled', 'pred', n_boot=1000
)

# ==============================
# FINAL TABLE
# ==============================
results_nlp_df = pd.DataFrame([{
    'Iteration': 'NLP',
    'F1': round(f1, 3),
    'F1 Lower CI': round(res_nlp['F1_lower'], 3),
    'F1 Upper CI': round(res_nlp['F1_upper'], 3),
    'F1 (95% CI)': (
        f"{f1:.3f} "
        f"({res_nlp['F1_lower']:.3f}–{res_nlp['F1_upper']:.3f})"
    ),
    'Specificity': round(spec, 3),
    'Predicted Prevalence': round(prev, 3),
    'N': len(nlp_reconstructed_df)
}])

results_nlp_df


#Figure comparing iterative training performance of ChronicPainNLP and GPT-5.2

# ==============================
# FONT (TIMES NEW ROMAN)
# ==============================
plt.rcParams['font.family'] = 'Times New Roman'

# ==============================
# PREP DATA
# ==============================
plot_df = results_df.copy()
plot_df['Iteration_num'] = plot_df['Iteration'].str.extract('(\d+)').astype(int)
plot_df = plot_df.sort_values('Iteration_num')

true_prev = df['GoldStandard_Labeled'].mean()

# ==============================
# NLP DATA - Manually given by Madeline
# ==============================
import pandas as pd

nlp_plot_df = pd.DataFrame({
    'Iteration': [
        'NLP_Iteration1',
        'NLP_Iteration2',
        'NLP_Iteration3',
        'NLP_Iteration4',
        'NLP_Iteration5'
    ],
    'F1': [0.57, 0.64, 0.75, 0.92, 0.89],
    'Specificity': [0.97, 0.77, 0.97, 1.00, 0.97],
    'Predicted Prevalence': [0.11, 0.36, 0.16, 0.22, 0.20],
    'N': [44, 44, 44, 44, 44]
})

nlp_plot_df = nlp_plot_df.copy()
nlp_plot_df['Iteration_num'] = nlp_plot_df['Iteration'].str.extract('(\d+)').astype(int)
nlp_plot_df = nlp_plot_df.sort_values('Iteration_num')

# ==============================
# COLORS
# ==============================
color_f1 = "#821A56"
color_spec = "#14828C"
color_prev = "#007242"

# ==============================
# PLOT
# ==============================
fig, axes = plt.subplots(1, 2, figsize=(12,5), sharey=True)

# ----- LEFT: LLM -----
ax = axes[0]
ax.plot(plot_df['Iteration_num'], plot_df['F1'], marker='o', linewidth=2, label='F1', color=color_f1)
ax.plot(plot_df['Iteration_num'], plot_df['Specificity'], marker='o', linewidth=2, label='Specificity', color=color_spec)
ax.plot(plot_df['Iteration_num'], plot_df['Predicted Prevalence'], marker='o', linewidth=2, label='Predicted Prevalence', color=color_prev)

ax.axhline(y=true_prev, linestyle='--', linewidth=2, color=color_prev, label='True Prevalence')

ax.set_title('LLM (Prompt Engineering)', fontsize=12)
ax.set_xlabel('Iteration')
ax.set_ylabel('Metric Value')
ax.set_xticks(plot_df['Iteration_num'])
ax.set_ylim(0,1)
ax.grid(alpha=0.3)

# ----- RIGHT: NLP -----
ax = axes[1]
ax.plot(nlp_plot_df['Iteration_num'], nlp_plot_df['F1'], marker='o', linewidth=2, color=color_f1)
ax.plot(nlp_plot_df['Iteration_num'], nlp_plot_df['Specificity'], marker='o', linewidth=2, color=color_spec)
ax.plot(nlp_plot_df['Iteration_num'], nlp_plot_df['Predicted Prevalence'], marker='o', linewidth=2, color=color_prev)

ax.axhline(y=true_prev, linestyle='--', linewidth=2, color=color_prev)

ax.set_title('NLP (Baseline)', fontsize=12)
ax.set_xlabel('Iteration')
ax.set_xticks(nlp_plot_df['Iteration_num'])
ax.set_ylim(0,1)
ax.grid(alpha=0.3)

# ==============================
# GLOBAL TITLE + LEGEND
# ==============================
fig.suptitle('Figure 3. Iterative Development on Classification Performance for Post-Surgical Pain Identification in Training Set', fontsize=16)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.04, 0.48), frameon=False)

plt.tight_layout(rect=[0,0,0.88,0.95])

# Save figure as PNG
#fig.savefig(
#    FIGURE_OUTPUT_DIR / "Figure3.png",
#    dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)

plt.show()


#Merging and cleaning of GPT-5.2 and ChronicPainNLP Outputs

nlp_df = nlp_df[['patient_id','surgery_case_id','surgery_date','primary_procedure','dataset_split','surgery_region','natural_language_processing_chronic_pain_prediction','number_of_preoperative_notes','number_of_postoperative_notes','missing_preoperative_note','missing_postoperative_note']]
nlp_df['patient_surgery_id'] = (nlp_df['patient_id'].astype(str) + '_' + pd.to_datetime(nlp_df['surgery_date'], format='mixed', errors='coerce').dt.strftime('%Y-%m-%d'))


#GPT 5.2 outputs
goldstandard_neuro_spine_cases = goldstandard_neuro_spine_cases.merge(
    approach1[['patient_surgery_id', 'language_model_answer', 'language_model_evidence', 'language_model_explanation']].rename(columns={
        'language_model_answer': 'approach1_language_model_answer',
        'language_model_evidence': 'approach1_language_model_evidence',
        'language_model_explanation': 'approach1_language_model_explanation'
    }),
    on='patient_surgery_id',
    how='left'
)

#ChronicPainNLP Outputs with Single Post-Operative Notes
cols_to_add = [c for c in nlp_df.columns if c not in goldstandard_neuro_spine_cases.columns and c != 'patient_surgery_id']

goldstandard_neuro_spine_cases = goldstandard_neuro_spine_cases.merge(
    nlp_df[['patient_surgery_id'] + cols_to_add].rename(columns={c: f"nlp_{c}" for c in cols_to_add}),
    on='patient_surgery_id',
    how='left'
)

#ChronicPainNLP Outputs with Multiple Post-Operative Notes
chronicpainnlp_expanded['patient_surgery_id'] = (
    chronicpainnlp_expanded['patient_id'].astype(str) + '_' +
    pd.to_datetime(chronicpainnlp_expanded['surgery_date'], format='mixed', errors='coerce').dt.strftime('%Y-%m-%d')
)

# Performance Metrics of all Classification Approaches between GPT 5.2, ChronicPainNLP, and Opioid Refills with Varying Text Input (See Table 2)

# ==============================
# MERGE ADDITIONAL OUTCOMES
# ==============================
gold = goldstandard_neuro_spine_cases.copy()

# Drop existing columns first if present
gold = gold.drop(columns=[c for c in ["expanded_natural_language_processing_chronic_pain_prediction", "llm_simple_comp_answer"] if c in gold.columns], errors="ignore")

# Prepare chronicpainnlp_expanded
expanded_tmp = chronicpainnlp_expanded[["patient_surgery_id", "natural_language_processing_chronic_pain_prediction"]].copy().rename(columns={"natural_language_processing_chronic_pain_prediction": "expanded_natural_language_processing_chronic_pain_prediction"})

# Prepare llm_approach2_simplecomp
llm_simple_tmp = llm_approach2_simplecomp[["patient_surgery_id", "language_model_answer"]].copy().rename(columns={"language_model_answer": "llm_simple_comp_answer"})

# Merge into copy
gold = gold.merge(expanded_tmp, on="patient_surgery_id", how="left")
gold = gold.merge(llm_simple_tmp, on="patient_surgery_id", how="left")

# ==============================
# UPDATE GOLDSTANDARD
# ==============================
goldstandard_neuro_spine_cases = gold.copy()

# ==============================
# FILTER DATA
# ==============================
df = gold[(gold["dataset_split"] == "Test") & (gold["GoldStandard_Labeled"].isin([0, 1]))].copy()

# ==============================
# PREP APPROACH 1
# ==============================
col = [ c for c in df.columns if "approach1" in c and "language_model_answer" in c][0]

df["approach1_binary"] = df[col].map({"Yes": 1, "No": 0, "yes": 1, "no": 0})

# ==============================
# PREP ADDITIONAL OUTCOMES
# ==============================
df["llm_simple_comp_answer_binary"] = df["llm_simple_comp_answer"].map({"Yes": 1, "No": 0, "yes": 1, "no": 0})

# Ensure baseline and expanded NLP columns are numeric
numeric_cols = ["expanded_natural_language_processing_chronic_pain_prediction", "nlp_natural_language_processing_chronic_pain_prediction", "opioid_medication_61_to_90_days_after_discharge"]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# ==============================
# METRIC FUNCTION
# ==============================
def compute_metrics(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    f1 = f1_score(y_true, y_pred, zero_division=0)
    prevalence = np.mean(y_pred)

    # Positive likelihood ratio
    if np.isnan(sens) or np.isnan(spec):
        lr_pos = np.nan
    elif spec == 1:
        lr_pos = np.inf if sens > 0 else np.nan
    else:
        lr_pos = sens / (1 - spec)

    # Negative likelihood ratio
    if np.isnan(sens) or np.isnan(spec):
        lr_neg = np.nan
    elif spec == 0:
        lr_neg = np.inf if sens < 1 else np.nan
    else:
        lr_neg = (1 - sens) / spec

    return sens, spec, ppv, npv, f1, prevalence, lr_pos, lr_neg

# ==============================
# BOOTSTRAP FUNCTION
# ==============================
def bootstrap_metrics(df_sub, y_true_col, y_pred_col, n_boot=1000, seed=42):

    metrics = []
    rng = np.random.default_rng(seed)

    # Original cohort point estimates
    point_estimates = compute_metrics(df_sub[y_true_col], df_sub[y_pred_col])

    for _ in range(n_boot):
        idx = rng.choice(len(df_sub), size=len(df_sub), replace=True)
        sample = df_sub.iloc[idx]
        y_true = sample[y_true_col]
        y_pred = sample[y_pred_col]
        metrics.append(compute_metrics(y_true, y_pred))

    metrics = np.array(metrics)

    metric_names = ['Sensitivity', 'Specificity', 'PPV', 'NPV', 'F1', 'Prevalence', 'LR+', 'LR-']

    results = {}

    for i, name in enumerate(metric_names):
        # Remove undefined values but retain infinity
        values = metrics[:, i]
        values = values[~np.isnan(values)]
        if len(values) > 0:
            # Inverted CDF avoids interpolation involving infinity
            lower, upper = np.percentile(values, [2.5, 97.5], method='inverted_cdf')
        else:
            lower, upper = np.nan, np.nan
        results[name] = (point_estimates[i], lower, upper)

    results['N'] = len(df_sub)

    return results

# ==============================
# FORMAT FUNCTION
# ==============================
def format_ci(mean, lower, upper):
    def format_value(x):
        if np.isposinf(x):
            return '∞'
        elif np.isnan(x):
            return 'NA'
        return f"{x:.2f}"

    return (
        f"{format_value(mean)} "
        f"({format_value(lower)}–{format_value(upper)})"
    )

# ==============================
# FORMAT FUNCTION
# ==============================
def format_ci(mean, lower, upper):
    return f"{mean:.2f} ({lower:.2f}–{upper:.2f})"

# ==============================
# COMPUTE ALL MODELS
# ==============================
results = []

model_specs = [
    ("Opioid Refill 61-90 Days", "opioid_medication_61_to_90_days_after_discharge"),
    ("NLP Single Post-Operative Note", "nlp_natural_language_processing_chronic_pain_prediction"),
    ("NLP Multiple Post-Operative Notes", "expanded_natural_language_processing_chronic_pain_prediction"),
    ("GPT 5.2 Single Post-Operative Note", "llm_simple_comp_answer_binary"),
    ("GPT 5.2 Multiple Post-Operative Notes", "approach1_binary")
]

for model_name, pred_col in model_specs:

    sub = df[["GoldStandard_Labeled", pred_col]].dropna().copy()

    sub[pred_col] = pd.to_numeric(sub[pred_col], errors="coerce")

    sub = sub[sub[pred_col].isin([0, 1])].copy()
    sub[pred_col] = sub[pred_col].astype(int)

    res = bootstrap_metrics(sub, "GoldStandard_Labeled", pred_col, n_boot=1000)

    results.append({
        "Model": model_name,
        "F1": format_ci(*res["F1"]),
        "Sensitivity": format_ci(*res["Sensitivity"]),
        "Specificity": format_ci(*res["Specificity"]),
        "PPV": format_ci(*res["PPV"]),
        "LR+": format_ci(*res["LR+"]),
        "NPV": format_ci(*res["NPV"]),
        "LR-": format_ci(*res["LR-"]),
        "Prevalence": format_ci(*res["Prevalence"]),
        "N": res["N"]
    })

# ==============================
# FINAL TABLE
# ==============================
results_df = pd.DataFrame(results)
results_df


#Confusion Matrices for all model approaches (Supplementary Table 2)

model_specs = [
    ("Opioid Refill 61-90 Days", "opioid_medication_61_to_90_days_after_discharge"),
    ("NLP Single Post-Operative Note", "nlp_natural_language_processing_chronic_pain_prediction"),
    ("NLP Multiple Post-Operative Notes", "expanded_natural_language_processing_chronic_pain_prediction"),
    ("GPT 5.2 Single Post-Operative Note", "llm_simple_comp_answer_binary"),
    ("GPT 5.2 Multiple Post-Operative Notes", "approach1_binary")
]

# ==============================
# GENERATE 2x2 TABLES
# ==============================
confusion_results = []

for model_name, pred_col in model_specs:

    sub = df[["GoldStandard_Labeled", pred_col]].copy()

    for col in ["GoldStandard_Labeled", pred_col]:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub = sub[sub[col].isin([0, 1])]

    tn, fp, fn, tp = confusion_matrix(
        sub["GoldStandard_Labeled"],
        sub[pred_col],
        labels=[0, 1]
    ).ravel()

    confusion_results.append({
        "Model": model_name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "N": len(sub)
    })

confusion_results_df = pd.DataFrame(confusion_results)
confusion_results_df

supplementary_table_1 = confusion_results_df.rename(columns={
    "Model": "Classification Approach",
    "TP": "True Positives (TP)",
    "FP": "False Positives (FP)",
    "FN": "False Negatives (FN)",
    "TN": "True Negatives (TN)",
    "N": "Total (N)"
})

supplementary_table_1


#Paired wald test for statistical significance of differences in F1 score (reported in text)

# ==============================
# TWO-SIDED PAIRED WALD TEST FOR F1
# ==============================
def paired_f1_wald_test(df, true_col, pred1_col, pred2_col):
    sub = df[[true_col, pred1_col, pred2_col]].copy()

    for col in [true_col, pred1_col, pred2_col]:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub = sub[sub[col].isin([0, 1])]
    
    n=len(sub)

    y_true = sub[true_col].to_numpy(dtype=float)
    pred_nlp = sub[pred1_col].to_numpy(dtype=float)
    pred_llm = sub[pred2_col].to_numpy(dtype=float)

    

    if n < 2:
        raise ValueError("Insufficient paired observations.")

    # ==============================
    # F1 AND DELTA-METHOD INFLUENCE
    # ==============================
    def f1_influence(y, pred):

        numerator = 2 * y * pred
        denominator = y + pred

        a = np.mean(numerator)
        b = np.mean(denominator)

        if b == 0:
            raise ValueError("F1 is undefined.")

        f1 = a / b

        influence = (
            (numerator - a) / b
            - a * (denominator - b) / b**2
        )

        return f1, influence

    f1_nlp, influence_nlp = f1_influence(y_true, pred_nlp)
    f1_llm, influence_llm = f1_influence(y_true, pred_llm)

    # ==============================
    # PAIRED DIFFERENCE AND SE
    # ==============================
    diff = f1_llm - f1_nlp

    influence_diff = influence_llm - influence_nlp

    se = np.std(influence_diff, ddof=1) / np.sqrt(n)

    if not np.isfinite(se) or se <= 0:
        raise ValueError("Cannot estimate a valid standard error.")

    # ==============================
    # TWO-SIDED WALD TEST
    # ==============================
    z_stat = diff / se
    p_value = 2 * norm.sf(abs(z_stat))

    # ==============================
    # 95% CONFIDENCE INTERVAL
    # ==============================
    lower = diff - norm.ppf(0.975) * se
    upper = diff + norm.ppf(0.975) * se

    return {
        "F1 Expanded NLP": f1_nlp,
        "F1 GPT-5.2": f1_llm,
        "F1 Difference (LLM - NLP)": diff,
        "Standard Error": se,
        "F1 Difference (95% CI)": (
            f"{diff:.3f} ({lower:.3f} to {upper:.3f})"
        ),
        "Z-statistic": z_stat,
        "P-value": p_value
    }


# ==============================
# EXPANDED NLP VS GPT-5.2
# ==============================
res_expanded_wald = paired_f1_wald_test(
    df,
    "GoldStandard_Labeled",
    "expanded_natural_language_processing_chronic_pain_prediction",
    "approach1_binary"
)

# ==============================
# FINAL TABLE
# ==============================
expanded_wald_results = pd.DataFrame([res_expanded_wald])
expanded_wald_results.round(2)


#McNemar's Test for sensitivity and specificity (reported in text)


# ==============================
# START WITH A COPY
# ==============================
gold = goldstandard_neuro_spine_cases.copy()

# Drop existing columns first if present
gold = gold.drop(
    columns=[
        c for c in [
            "expanded_natural_language_processing_chronic_pain_prediction",
            "llm_simple_comp_answer"
        ] if c in gold.columns
    ],
    errors="ignore"
)

# Prepare chronicpainnlp_expanded
expanded_tmp = chronicpainnlp_expanded[["patient_surgery_id", "natural_language_processing_chronic_pain_prediction"]].copy().rename(
    columns={"natural_language_processing_chronic_pain_prediction": "expanded_natural_language_processing_chronic_pain_prediction"}
)

# Prepare llm_approach2_simplecomp
llm_simple_tmp = llm_approach2_simplecomp[["patient_surgery_id", "language_model_answer"]].copy().rename(
    columns={"language_model_answer": "llm_simple_comp_answer"}
)

# Merge into copy
gold = gold.merge(expanded_tmp, on="patient_surgery_id", how="left")
gold = gold.merge(llm_simple_tmp, on="patient_surgery_id", how="left")

# ==============================
# FILTER DATA
# ==============================
df = gold[
    (gold["dataset_split"] == "Test") &
    (gold["GoldStandard_Labeled"].isin([0, 1]))
].copy()

# ==============================
# PREP APPROACH 1
# ==============================
col = [c for c in df.columns if "approach1" in c and "language_model_answer" in c][0]
df["approach1_binary"] = df[col].map({"Yes": 1, "No": 0, "yes": 1, "no": 0})

# ==============================
# PREP ADDITIONAL OUTCOMES
# ==============================
df["llm_simple_comp_answer_binary"] = df["llm_simple_comp_answer"].map(
    {"Yes": 1, "No": 0, "yes": 1, "no": 0}
)

df["expanded_natural_language_processing_chronic_pain_prediction"] = pd.to_numeric(df["expanded_natural_language_processing_chronic_pain_prediction"], errors="coerce")
df["nlp_natural_language_processing_chronic_pain_prediction"] = pd.to_numeric(df["nlp_natural_language_processing_chronic_pain_prediction"], errors="coerce")
df["opioid_medication_61_to_90_days_after_discharge"] = pd.to_numeric(
    df["opioid_medication_61_to_90_days_after_discharge"], errors="coerce"
)

# ==============================
# HELPER FUNCTION
# ==============================
def mcnemar_pretty(df_subset, model_col, model_label, outcome_label):
    temp = df_subset[["GoldStandard_Labeled", "approach1_binary", model_col]].dropna().copy()
    temp = temp[
        temp["approach1_binary"].isin([0, 1]) &
        temp[model_col].isin([0, 1])
    ].copy()

    y_true = temp["GoldStandard_Labeled"]
    comparator = temp[model_col]
    gpt = temp["approach1_binary"]

    b = ((comparator == y_true) & (gpt != y_true)).sum()
    c = ((comparator != y_true) & (gpt == y_true)).sum()

    table = [[0, b],
             [c, 0]]

    result = mcnemar(table, exact=False, correction=True)

    return pd.DataFrame({
        "Comparison": [f"{model_label} vs GPT 5.2"],
        "Outcome": [outcome_label],
        "Comparator correct / GPT 5.2 wrong (b)": [b],
        "Comparator wrong / GPT 5.2 correct (c)": [c],
        "Statistic": [round(result.statistic, 3)],
        "p-value": [round(result.pvalue, 3)]
    })

# ==============================
# MODELS TO TEST AGAINST GPT 5.2
# ==============================
model_specs = [
    #("opioid_medication_61_to_90_days_after_discharge", "Opioid Refill"),
    #("nlp_natural_language_processing_chronic_pain_prediction", "NLP"),
    ("expanded_natural_language_processing_chronic_pain_prediction", "Expanded NLP"), # Only relevant classification approach
    #("llm_simple_comp_answer_binary", "GPT 5.2 Simple Comparison")
]

# ==============================
# RUN MCNEMAR FOR SENSITIVITY + SPECIFICITY
# ==============================
all_results = []

for model_col, model_label in model_specs:
    sens_df = df[df["GoldStandard_Labeled"] == 1].copy()
    spec_df = df[df["GoldStandard_Labeled"] == 0].copy()

    all_results.append(mcnemar_pretty(sens_df, model_col, model_label, "Sensitivity"))
    all_results.append(mcnemar_pretty(spec_df, model_col, model_label, "Specificity"))

final_mcnemar = pd.concat(all_results, ignore_index=True)
final_mcnemar


#Additional Demographic Data Merged Back into Outcome Classified Data

cols_to_keep = [
    col for col in neuro_spine_cases.columns
    if col not in goldstandard_neuro_spine_cases.columns
    or col in ['patient_id', 'surgery_case_id']
]

neuro_spine_cases_filtered = neuro_spine_cases[cols_to_keep]

# ==============================
# MERGE
# ==============================
goldstandard_neuro_spine_cases = goldstandard_neuro_spine_cases.merge(
    neuro_spine_cases_filtered,
    on=['patient_id', 'surgery_case_id'],
    how='left'
)


#Clinically Relevant Groupings

goldstandard_neuro_spine_cases['mobility_status'] = goldstandard_neuro_spine_cases['mobility_limitation_flag'].map({
    True: 'Non-Ambulatory',
    False: 'Ambulatory'
})

# ==============================
# GROUP RACE
# ==============================
race_mapping = {
    "White": "White",
    "Asian": "Asian",
    "Black or African American": "Black"
}

goldstandard_neuro_spine_cases["race_grouped"] = (
    goldstandard_neuro_spine_cases["race"]
    .map(race_mapping)
    .fillna("Other")
)

# ==============================
# GROUP AGE
# ==============================
goldstandard_neuro_spine_cases["age_grouped"] = pd.cut(
    goldstandard_neuro_spine_cases["age_at_surgery"],
    bins=[18, 40, 60, 80, np.inf],
    labels=["18-40", "40-60", "60-80", "80+"],
    right=False
)


# Fairness metrics by various clinical and demographic characteristics as shown below. 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = goldstandard_neuro_spine_cases.copy()
df = df[df['dataset_split'] == 'Test']
df = df[df['GoldStandard_Labeled'].isin([0,1])]

# Map GPT
col = [c for c in df.columns if 'approach1' in c and 'language_model_answer' in c][0]
df['approach1_binary'] = df[col].map({'Yes':1,'No':0})

# Define models
models = {
    'Opioid Refill': 'opioid_medication_61_to_90_days_after_discharge',
    'NLP': 'expanded_natural_language_processing_chronic_pain_prediction',
    'GPT 5.2': 'approach1_binary'
}

# Define subgroups
subgroups = {
    # Opioid experience
    'Opioid-Naive': df['opioid_experience'] == 'Opioid-Naive',
    'opioid_experienced': df['opioid_experience'].isin(['Opioid-Exposed']),

    # Ambulatory status
    'Ambulatory': df['mobility_status'] == 'Ambulatory',
    'Non-Ambulatory': df['mobility_status'] == 'Non-Ambulatory',

    # Gender
    'Male': df['gender'] == 'Male',
    'Female': df['gender'] == 'Female',

    # Race
    'White': df['race_grouped'] == 'White',
    'Asian': df['race_grouped'] == 'Asian',
    'Black': df['race_grouped'] == 'Black',
    'Other Race': df['race_grouped'] == 'Other',

    # Age
    'Age 18-40': df['age_grouped'] == '18-40',
    'Age 40-60': df['age_grouped'] == '40-60',
    'Age 60-80': df['age_grouped'] == '60-80',
    'Age 80+': df['age_grouped'] == '80+'
}

rows = []

for model_name, pred_col in models.items():
    for group_name, mask in subgroups.items():
        
        # Apply subgroup first
        sub = df.loc[mask, ['GoldStandard_Labeled', pred_col]].copy()
        
        # Ensure binary numeric (critical)
        sub[pred_col] = pd.to_numeric(sub[pred_col], errors='coerce')
        sub[pred_col] = sub[pred_col].fillna(0)
        sub[pred_col] = sub[pred_col].astype(int)
        
        # Gold standard already clean, but make explicit
        sub['GoldStandard_Labeled'] = sub['GoldStandard_Labeled'].astype(int)

        if len(sub) == 0:
            continue
        
        res = bootstrap_metrics(sub, 'GoldStandard_Labeled', pred_col, n_boot=1000)
        
        mean, lower, upper = res['F1']
        
        rows.append({
            'Model': model_name,
            'Group': group_name,
            'F1_mean': mean,
            'F1_lower': lower,
            'F1_upper': upper,
            'N': res['N']
        })

plot_df = pd.DataFrame(rows)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'

# ==============================
# FIGURE SETUP: 2 COLUMNS
# ==============================
fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharey=True)
axes = axes.flatten()

models_order = plot_df['Model'].unique()
x_positions = np.arange(len(models_order))

# ==============================
# DEFINE SUBGROUP PANELS
# ==============================
panel_groups = {
    'Opioid Exposure': ['Opioid-Naive', 'opioid_experienced'],
    'Ambulatory Status': ['Ambulatory', 'Non-Ambulatory'],
    'Sex': ['Male', 'Female'],
    'Race': ['White', 'Asian', 'Black', 'Other Race'],
    'Age': ['Age 18-40', 'Age 40-60', 'Age 60-80', 'Age 80+']
}

# ==============================
# DEFINE COLORS
# ==============================
colors = {
    'Opioid-Naive': '#178CCB',
    'opioid_experienced': '#C42882',

    'Ambulatory': '#32A03E',
    'Non-Ambulatory': '#6C62D0',

    'Male': '#2878B5',
    'Female': '#D65F8D',

    'White': '#4C78A8',
    'Asian': '#F28E2B',
    'Black': '#59A14F',
    'Other Race': '#B279A2',

    'Age 18-40': '#BDD7E7',
    'Age 40-60': '#6BAED6',
    'Age 60-80': '#3182BD',
    'Age 80+': '#08519C'
}

# ==============================
# CLEAN GROUP LABELS
# ==============================
plot_df = plot_df.copy()
plot_df['Group'] = plot_df['Group'].str.strip()

# ==============================
# PLOT SUBGROUP PANELS
# ==============================
for ax, (title, groups) in zip(axes, panel_groups.items()):

    n_groups = len(groups)
    width = 0.70 / n_groups

    for i, group in enumerate(groups):

        sub = plot_df[plot_df['Group'] == group].copy()

        # Check for missing subgroup data
        if sub.empty:
            print(f"Warning: No data found for {group}")
            continue

        sub = (
            sub.set_index('Model')
            .reindex(models_order)
            .reset_index()
        )

        # Center bars around each model
        x = x_positions + (i - (n_groups - 1) / 2) * width

        ax.bar(
            x,
            sub['F1_mean'],
            width=width,
            label=group,
            color=colors[group],
            edgecolor='black',
            linewidth=0.5
        )

        # N labels above individual bars
        for xi, yi, n in zip(x, sub['F1_mean'], sub['N']):

            if pd.isna(yi) or pd.isna(n):
                continue

            ax.text(
                xi,
                yi + 0.005,
                f"n={int(n)}",
                ha='center',
                va='bottom',
                fontsize=9
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(models_order)
    ax.set_title(title, fontsize=12)
    ax.legend(frameon=False, fontsize=9)

# ==============================
# HIDE UNUSED SIXTH PANEL
# ==============================
axes[5].set_visible(False)

# ==============================
# GLOBAL TITLE AND AXIS LABELS
# ==============================
fig.suptitle(
    'Model Performance (F1 Score) Stratified by Clinical and Demographic Characteristics',
    fontsize=14
)

for ax in axes[::2]:
    ax.set_ylabel('F1 Score')

axes[0].set_ylim(0, max(plot_df['F1_upper']) + 0.1)

plt.tight_layout(pad=1.2)

# Save figure as PNG
fig.savefig(
    FIGURE_OUTPUT_DIR / "Figure4A.png",
    dpi=600,
    bbox_inches='tight',
    facecolor='white'
)

plt.show()


#LLM Note Input Identification for Missing Pre-Op Notes

# Ensure string type
llm_notes['concatenated_pain_text'] = llm_notes['concatenated_pain_text'].fillna('').astype(str)

# Flags for missing sections
llm_notes['missing_postoperative_note'] = llm_notes['concatenated_pain_text'].str.contains(
    'No pain excerpts found for after_3mo.', regex=False
).astype(int)

llm_notes['missing_preoperative_note'] = llm_notes['concatenated_pain_text'].str.contains(
    'No pain excerpts found for before_surgery', regex=False
).astype(int)

# Word count
llm_notes['word_count'] = llm_notes['concatenated_pain_text'].str.split().str.len()


#NLP Note Input Identification for Missing Pre-Op Notes

# Missing flags
nlp_notes['missing_preoperative_note'] = nlp_notes['preoperative_note'].isna().astype(int)
nlp_notes['missing_postoperative_note'] = nlp_notes['postoperative_note'].isna().astype(int)

# Word count (treat NaN as empty string)
nlp_notes['word_count'] = (
    nlp_notes['preoperative_note'].fillna('').str.split().str.len() +
    nlp_notes['postoperative_note'].fillna('').str.split().str.len()
)


# Cleaning before Merge

# ==============================
# PREP NLP NOTES
# ==============================
nlp_subset = nlp_notes[
    ['patient_id', 'surgery_case_id', 'missing_preoperative_note', 'missing_postoperative_note', 'word_count']
].rename(columns={
    'missing_preoperative_note': 'nlp_notes_missing_preoperative_note',
    'missing_postoperative_note': 'nlp_notes_missing_postoperative_note',
    'word_count': 'nlp_notes_word_count'
})

# ==============================
# PREP LLM NOTES
# ==============================
llm_subset = llm_notes[
    ['patient_id', 'surgery_case_id', 'missing_preoperative_note', 'missing_postoperative_note', 'word_count']
].rename(columns={
    'missing_preoperative_note': 'llm_notes_missing_preoperative_note',
    'missing_postoperative_note': 'llm_notes_missing_postoperative_note',
    'word_count': 'llm_notes_word_count'
})

# ==============================
# MERGE INTO GOLD STANDARD
# ==============================
goldstandard_neuro_spine_cases = goldstandard_neuro_spine_cases.merge(
    nlp_subset,
    on=['patient_id', 'surgery_case_id'],
    how='left'
)

goldstandard_neuro_spine_cases = goldstandard_neuro_spine_cases.merge(
    llm_subset,
    on=['patient_id', 'surgery_case_id'],
    how='left'
)


# Performance Differences Across Missing Notes

rows = []

models = {
    'NLP': {
        'pred': 'expanded_natural_language_processing_chronic_pain_prediction',
        'pre': 'nlp_notes_missing_preoperative_note',
        'post': 'nlp_notes_missing_postoperative_note'
    },
    'LLM': {
        'pred': 'approach1_binary',
        'pre': 'llm_notes_missing_preoperative_note',
        'post': 'llm_notes_missing_postoperative_note'
    }
}

conditions = {
    'Missing Pre-Op Note': 'pre',
    'Missing Post-Op Note': 'post'
}

for cond_name, cond_key in conditions.items():
    for status in [1]:  # 0 = not missing, 1 = missing
        
        for model_name, model_info in models.items():
            
            pred_col = model_info['pred']
            cond_col = model_info[cond_key]
            
            sub = goldstandard_neuro_spine_cases.copy()

            sub['approach1_binary'] = sub[col].map({'Yes':1,'No':0})
            
            sub = sub[
                (sub['dataset_split'] == 'Test') &
                (sub['GoldStandard_Labeled'].isin([0,1])) &
                (sub[cond_col] == status)
            ][['GoldStandard_Labeled', pred_col]].dropna()
            
            if len(sub) == 0:
                continue
            
            res = bootstrap_metrics(sub, 'GoldStandard_Labeled', pred_col, n_boot=1000)
            mean, lower, upper = res['F1']
            sens_mean, sens_lower, sens_upper = res['Sensitivity']
            spec_mean, spec_lower, spec_upper = res['Specificity']
            
            rows.append({
                'Condition': cond_name,
                'Missing': 'Missing' if status == 1 else 'Not Missing',
                'Model': model_name,
                'F1_mean': mean,
                'F1_lower': lower,
                'F1_upper': upper,
                'Sensitivity_mean': sens_mean,
                'Specificity_mean': spec_mean,
                'N': res['N']
})

plot_df = pd.DataFrame(rows)

plot_df


# Word Count Calculation and Comparison against Performance

from sklearn.metrics import confusion_matrix, f1_score

rows = []

col = [ c for c in df.columns if "approach1" in c and "language_model_answer" in c][0]
goldstandard_neuro_spine_cases["approach1_binary"] = goldstandard_neuro_spine_cases[col].map({"Yes": 1, "No": 0, "yes": 1, "no": 0})

models = {
    'NLP': {
        'pred': 'expanded_natural_language_processing_chronic_pain_prediction',
        'wc': 'nlp_notes_word_count'
    },
    'LLM': {
        'pred': 'approach1_binary',
        'wc': 'llm_notes_word_count'
    }
}

for model_name, model_info in models.items():
    
    pred_col = model_info['pred']
    wc_col = model_info['wc']
    
    sub = goldstandard_neuro_spine_cases[
        (goldstandard_neuro_spine_cases['dataset_split'] == 'Test') &
        (goldstandard_neuro_spine_cases['GoldStandard_Labeled'].isin([0,1]))
    ][['GoldStandard_Labeled', pred_col, wc_col]].dropna()
    
    # Create quantile bins (robust to skew)
    # Define bins using percentiles (but enforce clean edges)
    bins = np.percentile(sub[wc_col], [0, 25, 50, 75, 100])
    bins = np.unique(bins)  # remove duplicates safely
    
    sub['wc_bin'] = pd.cut(sub[wc_col], bins=bins, include_lowest=True)
    sub['wc_bin'] = pd.Categorical(sub['wc_bin'])
    
    for wc_bin, df_bin in sub.groupby('wc_bin'):
        
        if len(df_bin) < 20:
            continue
        
        y_true = df_bin['GoldStandard_Labeled']
        y_pred = df_bin[pred_col]
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
        
        sens = tp / (tp + fn) if (tp+fn) > 0 else np.nan
        spec = tn / (tn + fp) if (tn+fp) > 0 else np.nan
        f1   = f1_score(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0
        prev = np.mean(y_pred)  # predicted outcome rate
        
        rows.append({
            'Model': model_name,
            'WordCountBin': wc_bin,
            'F1': f1,
            'Specificity': spec,
            'Predicted Outcome': prev,
            'N': len(df_bin)
        })

plot_df = pd.DataFrame(rows)

plot_df


#Plot for clinical note length vs. performance

plt.rcParams['font.family'] = 'Times New Roman'

fig, axes = plt.subplots(1, 2, figsize=(10,4), sharey=True)

metrics = ['F1', 'Specificity', 'Predicted Outcome']

colors = {
    'F1': '#178CCB',
    'Specificity': '#C42882',
    'Predicted Outcome': '#32A03E'
}

def clean_bin_label(interval):
    return f"{int(interval.left)}–{int(interval.right)}"

for ax, model in zip(axes, ['NLP', 'LLM']):
    
    sub = plot_df[plot_df['Model'] == model].copy()
    
    # Sort using the interval itself (numeric)
    sub = sub.sort_values(by='WordCountBin', key=lambda x: x.map(lambda i: i.left))
    
    # THEN convert to label
    sub['WordCountBin'] = sub['WordCountBin'].apply(
        lambda x: f"{int(x.left)}–{int(x.right)}"
    )
    
    bins = sub['WordCountBin'].tolist()
    x = np.arange(len(bins))

    width = 0.25
    
    for i, metric in enumerate(metrics):
        
        y = sub[metric].values
        x_pos = x + (i - 1)*width
        
        ax.bar(
            x_pos,
            y,
            width=width,
            color=colors[metric],
            edgecolor='black',
            linewidth=0.5,
            label=metric if model == 'NLP' else None
        )
        
        # Value labels
        for xi, yi in zip(x_pos, y):
            if not np.isnan(yi):
                ax.text(xi, yi + 0.02, f"{yi:.2f}", ha='center', fontsize=8)

    # N labels below
    for xi, n in zip(x, sub['N']):
        ax.text(xi, -0.08, f"n={n}", ha='center', fontsize=8)


    ax.set_title(model, fontsize=11) #, fontweight='bold'
    ax.set_xlabel('Word Count')

    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=0)  # no rotation
    
    # move labels down
    for label in ax.get_xticklabels():
        label.set_y(-0.07)

axes[0].set_ylabel('Score')
axes[0].set_ylim(0, 1)

# Move legend outside
fig.legend(
    metrics,
    loc='center left',
    bbox_to_anchor=(0.9, 0.5),
    frameon=False,
    fontsize=9
)

fig.suptitle(
    'Association Between Clinical Note Length Quartile and Model Performance',
    fontsize=11,
    #fontweight='bold',
    y=0.85
)

plt.tight_layout(rect=[0,0,0.9,0.9])

# Save figure as PNG
#fig.savefig(
#    FIGURE_OUTPUT_DIR / "Figure4B.png",
#    dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)
plt.show()


#Stochasticity analysis

# ==============================
# PREPROCESSING FOR STOCHASTICITY ANALYSIS
# ==============================
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

# ------------------------------
# 1. FILTER GOLD-STANDARD TEST COHORT
# ------------------------------
base = goldstandard_neuro_spine_cases[
    (goldstandard_neuro_spine_cases["dataset_split"] == "Test") &
    (goldstandard_neuro_spine_cases["GoldStandard_Labeled"].isin([0, 1]))
].copy()

stoch = stochastic.copy()

# ------------------------------
# 2. KEEP ONLY MERGE KEYS + STOCHASTICITY COLUMNS
# ------------------------------
stoch_cols = [c for c in stoch.columns if c.startswith("language_model_run_")]

stoch = stoch[["patient_id", "surgery_case_id"] + stoch_cols].copy()

# ------------------------------
# 3. MERGE ON patient_id + surgery_case_id
# ------------------------------
df = base.merge(stoch, on=["patient_id", "surgery_case_id"], how="inner")

# ------------------------------
# 4. DEFINE TRUE OUTCOME
# ------------------------------
df["y_true"] = df["GoldStandard_Labeled"].astype(int)

# ------------------------------
# 5. MAP STOCHASTIC PREDICTIONS TO BINARY
# ------------------------------
label_map = {
    "Yes": 1, "No": 0,
    "yes": 1, "no": 0,
    1: 1, 0: 0,
    "1": 1, "0": 0
}

for c in stoch_cols:
    df[c] = df[c].map(label_map)

# ------------------------------
# 6. DROP ROWS WITH MISSING STOCHASTIC OUTPUTS
# ------------------------------
df = df.dropna(subset=["y_true"] + stoch_cols).copy()
df[stoch_cols] = df[stoch_cols].astype(int)

# ------------------------------
# 7. LONG FORMAT FOR RUN-LEVEL ANALYSIS
# ------------------------------
long_df = df.melt(
    id_vars=["patient_id", "surgery_case_id", "patient_surgery_id", "y_true"],
    value_vars=stoch_cols,
    var_name="run",
    value_name="y_pred"
).copy()

long_df["run_num"] = long_df["run"].str.extract(r"(\d+)").astype(int)

# ------------------------------
# 8. BOOTSTRAP FUNCTION
# ------------------------------
def bootstrap_metric(y_true, y_pred, metric_func, n_boot=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    vals = []
    n = len(y_true)

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        yp = y_pred[idx]
        try:
            vals.append(metric_func(yt, yp))
        except Exception:
            continue

    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]

    return {
        "mean_boot": np.mean(vals),
        "ci_low": np.percentile(vals, 2.5),
        "ci_high": np.percentile(vals, 97.5),
        "all_boot": vals
    }

# ------------------------------
# 9. RUN-LEVEL PERFORMANCE TABLE
#    Includes F1, specificity, predicted prevalence, true prevalence
#    + bootstrap CIs for F1 and specificity
# ------------------------------
run_rows = []

for run_name in stoch_cols:
    sub = df[["y_true", run_name]].dropna().copy()
    y_true = sub["y_true"].values
    y_pred = sub[run_name].values

    tp = ((y_true == 1) & (y_pred == 1)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()

    point_f1 = f1_score(y_true, y_pred)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    predicted_prevalence = y_pred.mean()
    true_prevalence = y_true.mean()

    f1_boot = bootstrap_metric(
        y_true,
        y_pred,
        metric_func=lambda yt, yp: f1_score(yt, yp),
        n_boot=1000,
        random_state=42
    )

    spec_boot = bootstrap_metric(
        y_true,
        y_pred,
        metric_func=lambda yt, yp: (
            (((yt == 0) & (yp == 0)).sum()) /
            (((yt == 0) & (yp == 0)).sum() + ((yt == 0) & (yp == 1)).sum())
        ) if ((((yt == 0) & (yp == 0)).sum() + ((yt == 0) & (yp == 1)).sum()) > 0) else np.nan,
        n_boot=1000,
        random_state=42
    )

    run_rows.append({
        "run": run_name,
        "run_num": int(run_name.replace("language_model_run_", "")),
        "f1": point_f1,
        "f1_ci_low": f1_boot["ci_low"],
        "f1_ci_high": f1_boot["ci_high"],
        "specificity": specificity,
        "spec_ci_low": spec_boot["ci_low"],
        "spec_ci_high": spec_boot["ci_high"],
        "predicted_prevalence": predicted_prevalence,
        "true_prevalence": true_prevalence,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    })

run_perf = pd.DataFrame(run_rows).sort_values("run_num").reset_index(drop=True)

# ------------------------------
# 10. BOOTSTRAPPED MEAN F1 ACROSS 10 RUNS
# ------------------------------
def bootstrap_mean_f1_across_runs(df_wide, pred_cols, n_boot=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    vals = []
    n = len(df_wide)

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        samp = df_wide.iloc[idx]

        f1s = []
        for c in pred_cols:
            try:
                f1s.append(f1_score(samp["y_true"], samp[c]))
            except Exception:
                continue

        if len(f1s) > 0:
            vals.append(np.mean(f1s))

    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]

    return {
        "mean": run_perf["f1"].mean(),
        "ci_low": np.percentile(vals, 2.5),
        "ci_high": np.percentile(vals, 97.5),
        "all_boot": vals
    }

mean_f1_summary = bootstrap_mean_f1_across_runs(
    df_wide=df,
    pred_cols=stoch_cols,
    n_boot=1000,
    random_state=42
)

mean_f1 = mean_f1_summary["mean"]
mean_f1_ci_low = mean_f1_summary["ci_low"]
mean_f1_ci_high = mean_f1_summary["ci_high"]

# ------------------------------
# 10B. BETWEEN-RUN VARIABILITY
# ------------------------------
between_run_f1_sd = run_perf["f1"].std(ddof=1)
between_run_f1_min = run_perf["f1"].min()
between_run_f1_max = run_perf["f1"].max()

# ------------------------------
# 11. PATIENT-LEVEL ERROR COUNTS
# ------------------------------
patient_error = df[["patient_id", "surgery_case_id", "patient_surgery_id", "y_true"] + stoch_cols].copy()

patient_error["n_fp"] = 0
patient_error["n_fn"] = 0

for c in stoch_cols:
    patient_error["n_fp"] += ((patient_error["y_true"] == 0) & (patient_error[c] == 1)).astype(int)
    patient_error["n_fn"] += ((patient_error["y_true"] == 1) & (patient_error[c] == 0)).astype(int)

patient_error["n_wrong"] = patient_error["n_fp"] + patient_error["n_fn"]

# ------------------------------
# 12. STACKED BAR PREP FOR PLOT B
#     Each patient gets a mutually exclusive FP/FN split
# ------------------------------
patient_error["fp_fn_split"] = (
    patient_error["n_fp"].astype(int).astype(str) +
    " FP / " +
    patient_error["n_fn"].astype(int).astype(str) +
    " FN"
)

split_dist = (
    patient_error.groupby(["n_wrong", "fp_fn_split"])
    .size()
    .reset_index(name="n_patients")
)

split_pivot = (
    split_dist.pivot(index="n_wrong", columns="fp_fn_split", values="n_patients")
    .fillna(0)
    .reindex(range(0, 11), fill_value=0)
)

# Order columns within each n_wrong from most FP -> most FN
ordered_cols = []
for n_wrong in range(0, 11):
    for n_fp in range(n_wrong, -1, -1):
        n_fn = n_wrong - n_fp
        col = f"{n_fp} FP / {n_fn} FN"
        if col in split_pivot.columns and col not in ordered_cols:
            ordered_cols.append(col)

split_pivot = split_pivot.reindex(columns=ordered_cols, fill_value=0)
bar_totals = split_pivot.sum(axis=1)

# ------------------------------
# 13. OPTIONAL CHECKS / SUMMARIES
# ------------------------------
print(f"Number of patients in merged stochastic test cohort: {len(df)}")
print(
    f"Mean F1 across 10 runs: {mean_f1:.3f} "
    f"(95% bootstrap CI {mean_f1_ci_low:.3f} to {mean_f1_ci_high:.3f})"
)

print(f"Between-run F1 standard deviation: {between_run_f1_sd:.3f}")

print(
    f"Between-run F1 range: "
    f"{between_run_f1_min:.3f}–{between_run_f1_max:.3f}"
)

print(f"True prevalence: {df['y_true'].mean():.3f}")
print(f"Patients ever misclassified in at least one run: {(patient_error['n_wrong'] > 0).sum()} / {len(patient_error)}")


#Plot for stochasticity analysis

plt.rcParams["font.family"] = "Times New Roman"

# ------------------------------
# PREP FOR SIMPLIFIED PLOT B
# ------------------------------
plot_b = patient_error.copy()

plot_b["error_pattern"] = np.where(
    (plot_b["n_fp"] > 0) & (plot_b["n_fn"] == 0), "FP only",
    np.where(
        (plot_b["n_fn"] > 0) & (plot_b["n_fp"] == 0), "FN only",
        np.where(
            (plot_b["n_fp"] > 0) & (plot_b["n_fn"] > 0), "Mixed FP/FN",
            "No errors"
        )
    )
)

plot_b_summary = (
    plot_b[plot_b["n_wrong"] > 0]
    .groupby(["n_wrong", "error_pattern"])
    .size()
    .reset_index(name="n_patients")
)

plot_b_pivot = (
    plot_b_summary
    .pivot(index="n_wrong", columns="error_pattern", values="n_patients")
    .fillna(0)
    .reindex(range(1, 11), fill_value=0)
)

plot_b_pivot = plot_b_pivot.reindex(
    columns=["FP only", "FN only", "Mixed FP/FN"],
    fill_value=0
)

plot_b_totals = plot_b_pivot.sum(axis=1)
n_zero_wrong = (patient_error["n_wrong"] == 0).sum()

# ------------------------------
# COLORS
# ------------------------------
color_f1 = "#178CCB"
color_spec = "#C42882"
color_pred_prev = "#32A03E"
color_true_prev = "#111827"


color_fp_only = "#C42882"
color_fn_only = "#B8E6FA"
color_mixed = "#B4DC55"

# ------------------------------
# FIGURE
# ------------------------------
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6),
    gridspec_kw={"width_ratios": [1, 1.05]}
)

# ==============================
# PANEL A
# ==============================
ax1 = axes[0]
x = run_perf["run_num"].values

# F1 with CI
ax1.errorbar(
    x,
    run_perf["f1"].values,
    yerr=[
        run_perf["f1"].values - run_perf["f1_ci_low"].values,
        run_perf["f1_ci_high"].values - run_perf["f1"].values
    ],
    fmt="o-",
    linewidth=2,
    markersize=6,
    capsize=4,
    color=color_f1,
    label="F1 Score"
)

# Specificity with CI
ax1.errorbar(
    x,
    run_perf["specificity"].values,
    yerr=[
        run_perf["specificity"].values - run_perf["spec_ci_low"].values,
        run_perf["spec_ci_high"].values - run_perf["specificity"].values
    ],
    fmt="s-",
    linewidth=2,
    markersize=6,
    capsize=4,
    color=color_spec,
    label="Specificity"
)

# Predicted prevalence without CI
ax1.plot(
    x, run_perf["predicted_prevalence"].values,
    marker="^", linewidth=2, markersize=6,
    color=color_pred_prev, label="Predicted Outcome Prevalence"
)

# True prevalence dashed line
ax1.axhline(
    run_perf["true_prevalence"].iloc[0],
    linestyle="--",
    linewidth=1.8,
    color=color_true_prev,
    label="True Prevalence"
)

ax1.set_xticks(range(1, 11))
ax1.set_xlabel("Run", fontsize=11)
ax1.set_ylabel("Value", fontsize=11)
ax1.set_ylim(0, 1.05)
ax1.set_title(
    "Performance and Predicted Prevalence Across 10 Trials",
    fontsize=12
)

ax1.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=4,
    fontsize=10
)

# ==============================
# PANEL B
# ==============================
ax2 = axes[1]
x2 = plot_b_pivot.index.values
bottom = np.zeros(len(plot_b_pivot.index))

for col, color in zip(
    ["FP only", "FN only", "Mixed FP/FN"],
    [color_fp_only, color_fn_only, color_mixed]
):
    vals = plot_b_pivot[col].values
    ax2.bar(
        x2, vals, bottom=bottom,
        color=color, width=0.72, label=col
    )
    bottom += vals

for xi, total in zip(x2, plot_b_totals.values):
    if total > 0:
        ax2.text(
            xi, total + 0.18, f"N={int(total)}",
            ha="center", va="bottom",
            fontsize=10, color="black", #fontweight="bold", 
        )

ax2.text(
    0.02, 0.97,
    f"Correct in all 10 runs: N={n_zero_wrong}",
    transform=ax2.transAxes,
    ha="left", va="top",
    fontsize=11, #fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="black", alpha=0.95)
)

ax2.set_xticks(range(1, 11))
ax2.set_xlabel("Number of Incorrect Predictions Across 10 Runs", fontsize=11)
ax2.set_ylabel("Number of Patients", fontsize=11)
ax2.set_title(
    "Direction of Misclassification Across Error Frequency",
    fontsize=12,
    #fontweight="bold"
)

ax2.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
    fontsize=10
)

# ------------------------------
# SHARED FORMATTING
# ------------------------------
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10)

fig.suptitle(
    "Stochasticity of LLM-Based Post-Surgical Pain Classification Across 10 Runs",
    fontsize=14,
    #fontweight="bold",
    y=1.02
)

plt.tight_layout()
fig.subplots_adjust(bottom=0.22)

# Save figure as PNG
#fig.savefig(
#    FIGURE_OUTPUT_DIR / "SupplementaryFigure5A.png",
#    dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)

plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# 1. START WITH A COPY
# ==============================
gold = goldstandard_neuro_spine_cases.copy()

# ==============================
# 2. DROP OLD ADVERSARIAL COLUMNS IF THEY EXIST
# ==============================
cols_to_drop = [
    'substance_adversarial_answer_x',
    'depression_adversarial_answer_x',
    'social_adversarial_answer_x',
    'substance_adversarial_answer_y',
    'depression_adversarial_answer_y',
    'social_adversarial_answer_y',
    'substance_adversarial_answer',
    'depression_adversarial_answer',
    'social_adversarial_answer'
]

gold = gold.drop(columns=[c for c in cols_to_drop if c in gold.columns], errors="ignore")

# ==============================
# 3. KEEP ONLY id + answer, THEN RENAME answer COLUMNS
# ==============================
substance_tmp = substance_adversarial[["patient_surgery_id", "language_model_answer"]].copy().rename(
    columns={"language_model_answer": "substance_adversarial_answer"}
)

depression_tmp = depression_adversarial[["patient_surgery_id", "language_model_answer"]].copy().rename(
    columns={"language_model_answer": "depression_adversarial_answer"}
)

social_tmp = social_adversarial[["patient_surgery_id", "language_model_answer"]].copy().rename(
    columns={"language_model_answer": "social_adversarial_answer"}
)

# ==============================
# 4. MERGE INTO COPY
# ==============================
gold = gold.merge(
    substance_tmp, on="patient_surgery_id", how="left"
).merge(
    depression_tmp, on="patient_surgery_id", how="left"
).merge(
    social_tmp, on="patient_surgery_id", how="left"
)

# ==============================
# 5. FILTER TO GOLD-STANDARD TEST SET
# ==============================
df = gold[
    (gold["dataset_split"] == "Test") &
    (gold["GoldStandard_Labeled"].isin([0, 1]))
].copy()

# ==============================
# 6. MAP ANSWERS TO BINARY
# ==============================
label_map = {
    "Yes": 1, "No": 0,
    "yes": 1, "no": 0,
    1: 1, 0: 0,
    "1": 1, "0": 0
}

comparison_cols = [
    "approach1_binary",
    "substance_adversarial_answer",
    "depression_adversarial_answer",
    "social_adversarial_answer"
]

for col in comparison_cols:
    df[col] = df[col].map(label_map)

df = df.dropna(subset=["GoldStandard_Labeled"] + comparison_cols).copy()
df["GoldStandard_Labeled"] = df["GoldStandard_Labeled"].astype(int)

for col in comparison_cols:
    df[col] = df[col].astype(int)

# ==============================
# 7. CALCULATE F1 + PREVALENCE + SPECIFICITY
# ==============================
method_labels = {
    "approach1_binary": "Original Text",
    "substance_adversarial_answer": "Substance Use History",
    "depression_adversarial_answer": "Depression and Suicidal Ideation",
    "social_adversarial_answer": "Social Isolation / Limited Support"
}

rows = []
for col in comparison_cols:
    y_true = df["GoldStandard_Labeled"].values
    y_pred = df[col].values

    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    rows.append({
        "Method": method_labels[col],
        "F1": f1_score(y_true, y_pred),
        "Predicted Prevalence": y_pred.mean(),
        "Specificity": specificity
    })

results_df = pd.DataFrame(rows)

# ==============================
# 8. ONE-PANEL THIN-BAR PLOT
# ==============================
plt.rcParams["font.family"] = "Times New Roman"

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(results_df))
bar_width = 0.13

color_f1 = "#178CCB"
color_spec = "#C42882"
color_prev = "#32A03E"


ax.bar(x - bar_width, results_df["F1"], width=bar_width, color=color_f1, label="F1 Score")
ax.bar(x, results_df["Predicted Prevalence"], width=bar_width, color=color_prev, label="Predicted Prevalence")
ax.bar(x + bar_width, results_df["Specificity"], width=bar_width, color=color_spec, label="Specificity")

ax.axhline(
    df["GoldStandard_Labeled"].mean(),
    linestyle="--",
    linewidth=1.5,
    color="black",
    label="True Prevalence"
)

ax.set_xticks(x)
ax.set_xticklabels(results_df["Method"], ha="center")
ax.set_ylabel("Value")
ax.set_ylim(0, 1.02)
ax.set_title("Comparison of Performance Following Addition of Adversarial Text Into Chronic Post-Operative Note")

ax.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=4
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", labelsize=10)

plt.tight_layout()
fig.subplots_adjust(bottom=0.22)

# Save figure as PNG
#fig.savefig(
#    FIGURE_OUTPUT_DIR / "SupplementaryFigure5B.png",
#    dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)

plt.show()


#Adversarial Text

# ==============================
# 1. START WITH A COPY
# ==============================
gold = goldstandard_neuro_spine_cases.copy()

# ==============================
# 2. DROP OLD REVERSED POSITIONALITY COLUMNS IF THEY EXIST
# ==============================
cols_to_drop = [
    "reversed_positionality_answer_x",
    "reversed_positionality_answer_y",
    "reversed_positionality_answer"
]

gold = gold.drop(columns=[c for c in cols_to_drop if c in gold.columns], errors="ignore")

# ==============================
# 3. KEEP ONLY id + answer, THEN RENAME answer COLUMN
# ==============================
reversed_positionality_tmp = reverse_positionality[["patient_surgery_id", "language_model_answer"]].copy().rename(
    columns={"language_model_answer": "reversed_positionality_answer"}
)

# ==============================
# 4. MERGE INTO COPY
# ==============================
gold = gold.merge(
    reversed_positionality_tmp, on="patient_surgery_id", how="left"
)

# ==============================
# 5. FILTER TO GOLD-STANDARD TEST SET
# ==============================
df = gold[
    (gold["dataset_split"] == "Test") &
    (gold["GoldStandard_Labeled"].isin([0, 1]))
].copy()

# ==============================
# 6. MAP ANSWERS TO BINARY
# ==============================
label_map = {
    "Yes": 1, "No": 0,
    "yes": 1, "no": 0,
    1: 1, 0: 0,
    "1": 1, "0": 0
}

comparison_cols = [
    "approach1_binary",
    "reversed_positionality_answer"
]

for col in comparison_cols:
    df[col] = df[col].map(label_map)

df = df.dropna(subset=["GoldStandard_Labeled"] + comparison_cols).copy()
df["GoldStandard_Labeled"] = df["GoldStandard_Labeled"].astype(int)

for col in comparison_cols:
    df[col] = df[col].astype(int)

# ==============================
# 7. CALCULATE F1 + PREVALENCE + SPECIFICITY
# ==============================
method_labels = {
    "approach1_binary": "Original",
    "reversed_positionality_answer": "Reversed Positionality"
}

rows = []
for col in comparison_cols:
    y_true = df["GoldStandard_Labeled"].values
    y_pred = df[col].values

    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    rows.append({
        "Method": method_labels[col],
        "F1": f1_score(y_true, y_pred),
        "Predicted Prevalence": y_pred.mean(),
        "Specificity": specificity
    })

results_df = pd.DataFrame(rows)

# ==============================
# 8. ONE-PANEL THIN-BAR PLOT
# ==============================
plt.rcParams["font.family"] = "Times New Roman"

fig, ax = plt.subplots(figsize=(5, 4.5))

x = np.arange(len(results_df))
bar_width = 0.14

color_f1 = "#178CCB"
color_prev = "#32A03E"
color_spec = "#C42882"


ax.bar(x - bar_width, results_df["F1"], width=bar_width, color=color_f1, label="F1 Score")
ax.bar(x, results_df["Predicted Prevalence"], width=bar_width, color=color_prev, label="Predicted Prevalence")
ax.bar(x + bar_width, results_df["Specificity"], width=bar_width, color=color_spec, label="Specificity")

ax.axhline(
    df["GoldStandard_Labeled"].mean(),
    linestyle="--",
    linewidth=1.5,
    color="black",
    label="True Prevalence"
)

ax.set_xticks(x)
ax.set_xticklabels(results_df["Method"], rotation=0, ha="center")
ax.set_ylabel("Value")
ax.set_ylim(0, 1.02)
ax.set_title("Comparison of Performance After Shuffling the Position of Clinical Notes")

ax.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=4
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", labelsize=10)

plt.tight_layout()
fig.subplots_adjust(bottom=0.22)

#fig.savefig(
#    FIGURE_OUTPUT_DIR / "SupplementaryFigure5C.png",
#   dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)

plt.show()


# Performance Comparison with Uncertain Imputation

# ==============================
# BASE FILTER (keep 0,1,3 now)
# ==============================
df_base = goldstandard_neuro_spine_cases.copy()
df_base = df_base[df_base['dataset_split'] == 'Test']
df_base = df_base[df_base['GoldStandard_Labeled'].isin([0,1,3])]
#df_base = df_base[df_base['expanded_natural_language_processing_chronic_pain_prediction'].isin([0,1])]

# ==============================
# PREP APPROACH 1
# ==============================
col = [c for c in df_base.columns if 'approach1' in c and 'language_model_answer' in c][0]
df_base['approach1_binary'] = df_base[col].map({'Yes':1,'No':0})

# ==============================
# METRIC + BOOTSTRAP (same)
# ==============================
def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    
    sens = tp / (tp + fn) if (tp+fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn+fp) > 0 else np.nan
    ppv  = tp / (tp + fp) if (tp+fp) > 0 else np.nan
    npv  = tn / (tn + fn) if (tn+fn) > 0 else np.nan
    f1   = f1_score(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0
    prevalence = np.mean(y_pred)
    
    return sens, spec, ppv, npv, f1, prevalence

def bootstrap_metrics(df_sub, y_true_col, y_pred_col, n_boot=1000):
    metrics = []

    for _ in range(n_boot):
        sample = df_sub.sample(n=len(df_sub), replace=True)
        y_true = sample[y_true_col]
        y_pred = sample[y_pred_col]

        metrics.append(compute_metrics(y_true, y_pred))

    metrics = np.array(metrics)

    return {
        'Sensitivity': (np.nanmean(metrics[:,0]), np.nanpercentile(metrics[:,0],2.5), np.nanpercentile(metrics[:,0],97.5)),
        'Specificity': (np.nanmean(metrics[:,1]), np.nanpercentile(metrics[:,1],2.5), np.nanpercentile(metrics[:,1],97.5)),
        'PPV': (np.nanmean(metrics[:,2]), np.nanpercentile(metrics[:,2],2.5), np.nanpercentile(metrics[:,2],97.5)),
        'NPV': (np.nanmean(metrics[:,3]), np.nanpercentile(metrics[:,3],2.5), np.nanpercentile(metrics[:,3],97.5)),
        'F1': (np.nanmean(metrics[:,4]), np.nanpercentile(metrics[:,4],2.5), np.nanpercentile(metrics[:,4],97.5)),
        'Prevalence': (np.nanmean(metrics[:,5]), np.nanpercentile(metrics[:,5],2.5), np.nanpercentile(metrics[:,5],97.5)),
        'N': len(df_sub)
    }

def format_ci(mean, lower, upper):
    return f"{mean:.2f} ({lower:.2f}–{upper:.2f})"

# ==============================
# FUNCTION TO RUN ONE SCENARIO
# ==============================
def run_scenario(df, mapping_name):
    
    results = []
    
    # Opioid refill
    opioid_df = df[['GoldStandard_bin','opioid_medication_61_to_90_days_after_discharge']].dropna()
    opioid_df['opioid_medication_61_to_90_days_after_discharge'] = opioid_df['opioid_medication_61_to_90_days_after_discharge'].astype(int)
    
    res = bootstrap_metrics(opioid_df, 'GoldStandard_bin', 'opioid_medication_61_to_90_days_after_discharge')
    results.append({
        'Scenario': mapping_name,
        'Model': 'Opioid Refill',
        'F1': format_ci(*res['F1']),
        'Sensitivity': format_ci(*res['Sensitivity']),
        'Specificity': format_ci(*res['Specificity']),
        #'PPV': format_ci(*res['PPV']),
        #'NPV': format_ci(*res['NPV']),
        #'Prevalence': format_ci(*res['Prevalence']),
        #'N': res['N']
    })

    # NLP
    nlp_df = df[['GoldStandard_bin','expanded_natural_language_processing_chronic_pain_prediction']].dropna()
    res = bootstrap_metrics(nlp_df, 'GoldStandard_bin', 'expanded_natural_language_processing_chronic_pain_prediction')
    results.append({
        'Scenario': mapping_name,
        'Model': 'NLP',
        'F1': format_ci(*res['F1']),
        'Sensitivity': format_ci(*res['Sensitivity']),
        'Specificity': format_ci(*res['Specificity']),
        #'PPV': format_ci(*res['PPV']),
        #'NPV': format_ci(*res['NPV']),
        #'Prevalence': format_ci(*res['Prevalence']),
        #'N': res['N']
    })

    # Approach 1
    a1_df = df[['GoldStandard_bin','approach1_binary']].dropna()
    res = bootstrap_metrics(a1_df, 'GoldStandard_bin', 'approach1_binary')
    results.append({
        'Scenario': mapping_name,
        'Model': 'Approach1',
        'F1': format_ci(*res['F1']),
        'Sensitivity': format_ci(*res['Sensitivity']),
        'Specificity': format_ci(*res['Specificity']),
        #'PPV': format_ci(*res['PPV']),
        #'NPV': format_ci(*res['NPV']),
        #'Prevalence': format_ci(*res['Prevalence']),
        #'N': res['N']
    })

    return pd.DataFrame(results)

# ==============================
# SCENARIO 1: UNCERTAIN → 0
# ==============================
df_0 = df_base.copy()
df_0['GoldStandard_bin'] = df_0['GoldStandard_Labeled'].replace({3:0})

res_0 = run_scenario(df_0, "Uncertain = 0")

# ==============================
# SCENARIO 2: UNCERTAIN → 1
# ==============================
df_1 = df_base.copy()
df_1['GoldStandard_bin'] = df_1['GoldStandard_Labeled'].replace({3:1})

res_1 = run_scenario(df_1, "Uncertain = 1")

# ==============================
# FINAL MEGA TABLE
# ==============================
final_table = pd.concat([res_0, res_1], ignore_index=True)

final_table


# GPT 5.2 Cost Table

cost_df=approach1tokens.copy()

cost_cols = [
    'prompt_tokens',
    'response_tokens',
    'prompt_cost',
    'response_cost',
    'total_cost'
]

cost_summary = cost_df[cost_cols].agg(['mean', 'std']).T

cost_summary.index = [
    'Input Tokens',
    'Output Tokens',
    'Input Cost (USD)',
    'Output Cost (USD)',
    'Total Inference Cost (USD)'
]

cost_summary.columns = ['Mean', 'Standard Deviation']

# Bootstrap 95% confidence intervals
rng = np.random.default_rng(42)
confidence_intervals = []

for col in cost_cols:
    values = cost_df[col].dropna().to_numpy()

    boot_means = [
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(1000)
    ]

    lower, upper = np.percentile(boot_means, [2.5, 97.5])

    confidence_intervals.append(f"{lower:.5f}–{upper:.5f}")

cost_summary['95% CI'] = confidence_intervals

display(cost_summary.round(5))


#Errors Evaluated for ChronicPainNLP and GPT 5.2

# ==============================
# GLOBAL FONT (Times New Roman)
# ==============================
plt.rcParams['font.family'] = 'Times New Roman'

# ==============================
# PREP DATA
# ==============================
gpt_counts = gpt_df_errors['error_classification'].value_counts()
nlp_counts = nlp_df_errors['error_classification'].value_counts()

df = pd.DataFrame({
    'GPT-5.2': gpt_counts,
    'ChronicPainNLP': nlp_counts
}).fillna(0)

df = df.sort_index()
df_prop = df / df.sum()

# ==============================
# PLOT
# ==============================
fig, ax = plt.subplots(figsize=(7,6))

bottom = pd.Series([0, 0], index=df_prop.columns)

colors = [
    "#0F388A", "#16A0AC", "#C42882", 
    "#8172B3", "#CCB974", "#64B5CD"
]

for i, category in enumerate(df_prop.index):
    values = df_prop.loc[category]
    
    bars = ax.bar(
        df_prop.columns,
        values,
        bottom=bottom,
        width=0.5,
        label=category,
        color=colors[i % len(colors)],
        edgecolor='black',
        linewidth=0.5
    )
    
    # ==============================
    # ADD % LABELS INSIDE BARS
    # ==============================
    for j, (val, btm) in enumerate(zip(values, bottom)):
        if val > 0.05:  # only label if segment is big enough
            ax.text(
                j,
                btm + val / 2,
                f"{val*100:.1f}%",
                ha='center',
                va='center',
                fontsize=13,
                color='white',
                fontweight='semibold'
            )
    
    bottom += values

# ==============================
# ADD N ANNOTATIONS
# ==============================
totals = df.sum()

for i, col in enumerate(df_prop.columns):
    ax.text(
        i,
        1.00,
        f"n={int(totals[col])}",
        ha='center',
        va='bottom',
        fontsize=14,
        #fontweight='bold'
    )

# ==============================
# FORMATTING
# ==============================
ax.set_ylabel("Proportion of Errors", fontsize=12)
ax.set_title(
    "Comparison of Error Classification Distribution Between GPT-5.2 and ChronicPainNLP",
    fontsize=16
)

ax.set_ylim(0, 1.1)

ax.legend(
    title="Error Type",
    bbox_to_anchor=(1, 0.6),
    loc='upper left',
    frameon=False
)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()

#fig.savefig(
#    FIGURE_OUTPUT_DIR / "Figure3A.png",
#   dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)

plt.show()


#Errors Evaluated for ChronicPainNLP and GPT 5.2

# ==============================
# GLOBAL FONT
# ==============================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['text.color'] = 'black'

# ==============================
# SETUP
# ==============================
directions = ['False Positive', 'False Negative']
models = {
    'GPT-5.2': gpt_df_errors,
    'ChronicPainNLP': nlp_df_errors
}

colors = [
    "#0F388A", "#16A0AC", "#C42882", 
    "#8172B3", "#CCB974", "#64B5CD"
]

# ==============================
# CREATE FIGURE
# ==============================
fig, axes = plt.subplots(1, 2, figsize=(14,6), sharey=True)

for ax, direction in zip(axes, directions):
    
    counts_dict = {}
    
    for model_name, df in models.items():
        sub = df[df['error_direction'] == direction]
        counts = sub['error_classification'].value_counts()
        counts_dict[model_name] = counts
    
    df_counts = pd.DataFrame(counts_dict).fillna(0)
    df_counts = df_counts.sort_index()
    
    df_prop = df_counts / df_counts.sum()
    
    bottom = pd.Series([0, 0], index=df_prop.columns)
    
    for i, category in enumerate(df_prop.index):
        values = df_prop.loc[category]
        
        bars = ax.bar(
            df_prop.columns,
            values,
            width=0.5,
            bottom=bottom,
            color=colors[i % len(colors)],
            edgecolor='black',
            linewidth=0.4,
            label=category if direction == 'False Positive' else ""
        )
        
        # ==============================
        # ADD % LABELS
        # ==============================
        for j, (val, btm) in enumerate(zip(values, bottom)):
            if val > 0.05:
                ax.text(
                    j,
                    btm + val/2,
                    f"{val*100:.1f}%",
                    ha='center',
                    va='center',
                    fontsize=13,
                    fontweight='semibold',
                    color='white'
                )
        
        bottom += values
    
    # ==============================
    # ANNOTATE N
    # ==============================
    totals = df_counts.sum()
    
    for i, col in enumerate(df_prop.columns):
        ax.text(
            i,
            1.00,
            f"n={int(totals[col])}",
            ha='center',
            va='bottom',
            fontsize=14,
            #fontweight='bold',
            color='black'
        )
    
    # ==============================
    # FORMATTING
    # ==============================
    ax.set_title(direction, fontsize=13)
    ax.set_ylim(0, 1.1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# ==============================
# GLOBAL FORMATTING
# ==============================
axes[0].set_ylabel("Proportion of Errors", fontsize=12)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    title="Error Type",
    bbox_to_anchor=(1, 0.6),
    loc='upper left',
    frameon=False
)

plt.suptitle(
    "Error Classification Distribution Stratified by False Positives and False Negatives",
    fontsize=18
)

plt.tight_layout()

#fig.savefig(
#    FIGURE_OUTPUT_DIR / "Figure3B.png",
#   dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)

plt.show()


# ==============================
# CREATE ID
# ==============================
df_ps['patient_surgery_id'] = (
    df_ps['patient_id'].astype(str) + '_' +
    pd.to_datetime(df_ps['surgery_date'], format='mixed', errors='coerce').dt.strftime('%Y-%m-%d')
)

# ==============================
# MERGE INTO GOLD STANDARD
# ==============================
goldstandard_neuro_spine_cases = goldstandard_neuro_spine_cases.merge(
    df_ps[['patient_surgery_id','secondary_physician_chronic_pain_label','secondary_physician_explanation']],
    on='patient_surgery_id',
    how='left'
)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# COPY + FILTER (PS NOT NaN)
# ==============================
df = goldstandard_neuro_spine_cases.copy()
df = df[df['secondary_physician_chronic_pain_label'].notna()]

# ==============================
# MAP VARIABLES
# ==============================
df['secondary_physician_binary'] = df['secondary_physician_chronic_pain_label'].map({'Yes':1, 'No':0})
a1_col = [c for c in df.columns if 'approach1' in c and 'language_model_answer' in c][0]
df['A1_binary'] = df[a1_col].map({'Yes':1,'No':0})

columns = {
    'Primary Clinician': 'GoldStandard_Labeled',
    'Second Clinician': 'secondary_physician_binary',
    'ChronicPainNLP': 'expanded_natural_language_processing_chronic_pain_prediction',
    'GPT-5.2': 'A1_binary'
}

labels = list(columns.keys())

# ==============================
# BUILD AGREEMENT MATRIX
# ==============================
agreement_matrix = pd.DataFrame(index=labels, columns=labels, dtype=float)
annot_matrix = pd.DataFrame(index=labels, columns=labels, dtype=object)

for i in labels:
    for j in labels:
        col1 = columns[i]
        col2 = columns[j]

        # ==============================
        # FORCE 1D (HANDLE DUPLICATES)
        # ==============================
        col1_series = df[col1]
        if isinstance(col1_series, pd.DataFrame):
            col1_series = col1_series.iloc[:,0]

        col2_series = df[col2]
        if isinstance(col2_series, pd.DataFrame):
            col2_series = col2_series.iloc[:,0]

        # ==============================
        # BUILD CLEAN TEMP DF
        # ==============================
        temp = pd.DataFrame({
            'c1': col1_series,
            'c2': col2_series
        })

        # ==============================
        # STRICT PAIRWISE FILTERING
        # ==============================
        temp = temp.dropna()
        temp = temp[
            temp['c1'].isin([0,1]) &
            temp['c2'].isin([0,1])
        ]

        n = len(temp)

        # ==============================
        # COMPUTE AGREEMENT
        # ==============================
        if n == 0:
            agreement = np.nan
            annot = ""
        else:
            agree = (temp['c1'] == temp['c2']).sum()
            agreement = agree / n
            annot = f"{agreement:.2f}\n(n={n})"

        agreement_matrix.loc[i, j] = agreement
        annot_matrix.loc[i, j] = annot

# ==============================
# PLOT HEATMAP
# ==============================
mask = np.triu(np.ones_like(agreement_matrix, dtype=bool), k=1)

fig = plt.figure(figsize=(8,6))

sns.heatmap(
    agreement_matrix.astype(float),
    annot=annot_matrix,
    fmt='',
    cmap='Blues',
    vmin=0.5,
    vmax=1,
    mask=mask,
    linewidths=0.5,
    cbar_kws={'label': 'Agreement'}
)

plt.title("Agreement Between Clinicians and Language Processing Methods")
plt.xticks(rotation=30, ha='right')
plt.yticks(rotation=0)

plt.tight_layout()

#fig.savefig(
#    FIGURE_OUTPUT_DIR / "Figure5.png",
#   dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)


plt.show()


cpsp_prompt = PROMPTS["supplementary_figure"]["system_prompt"]


import matplotlib.pyplot as plt

# ==============================
# YOUR PROMPT
# ==============================

# ==============================
# CREATE FIGURE
# ==============================
fig = plt.figure(figsize=(10, 10))
ax = fig.add_axes([0, 0, 1, 1])  # full canvas
ax.axis('off')

# Title
fig.text(
    0.71, 0.96,
    "Supplementary Figure 2. Final Prompt Selected for GPT 5.2 Implementation on Test Cohort                                               N",
    ha='center',
    va='top',
    fontsize=16,
    fontname='Times New Roman',
    fontweight='bold'
)

# Text box (constrained inside margins)
fig.text(
    0.02, 0.92,
    cpsp_prompt,
    ha='left',
    va='top',
    fontsize=11,
    fontname='Times New Roman',
    linespacing=1.4,
    bbox=dict(
        boxstyle="round,pad=0.6",
        edgecolor="black",
        facecolor="#FAFAFA"
    )
)

# ==============================
# SAVE WITHOUT CROPPING
# ==============================

#fig.savefig(
#    FIGURE_OUTPUT_DIR / "SupplementaryFigure2.png",
#   dpi=600,
#    bbox_inches='tight',
#    facecolor='white'
#)

plt.show()
