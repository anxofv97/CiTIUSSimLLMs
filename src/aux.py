#!/usr/bin/env python3
import logging
import pandas as pd
import numpy as np
import string
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from collections import defaultdict

logger = logging.getLogger(__name__)
# Stop words & punctuation
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
stop_words = set(stopwords.words('english'))

def next_poisson(lam=7.75):
    """Generate a random number from a Poisson distribution with given lambda."""
    return np.random.poisson(lam)

def remove_stopwords(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = text.replace('\\n', ' ').replace('\n', ' ').replace('\r', ' ')
    # Remove special characters and punctuation
    text = re.sub(r'\W', ' ', text)
    words = nltk.word_tokenize(text)
    
    # Remove stop words and punctuation
    words = [word for word in words if word not in string.punctuation and word not in stop_words]

    return " ".join(words)

def remove_duplicates(text):
    if pd.isna(text):
        return ""
    words = text.split()
    seen = set()
    unique_words = []
    for word in words:
        if word not in seen:
            unique_words.append(word)
            seen.add(word)
    return " ".join(unique_words)

def calculate_metrics(selection_dict, ref_dict):
    """
    Calculate BLEU for selections vs references.
    """
    bleu_scores = {}
    smoothie = SmoothingFunction().method1
    for mode in selection_dict:
        hypotheses = []
        references = []
        for url, selections in selection_dict[mode].items():
            if url in ref_dict:
                refs = ref_dict[url]
                for sel in selections:  # Compare each generated selection with all references for that URL
                    if sel:
                        hypotheses.append(sel)
                        references.append(refs) 
        if hypotheses and references:
            bleu = corpus_bleu(references, hypotheses, weights=(1,0,0,0), smoothing_function=smoothie)
            bleu_scores[mode] = bleu
        else:
            bleu_scores[mode] = 0.0

    logger.info("BLEU scores:")
    for mode, score in bleu_scores.items():
        logger.info(f" - {mode}: {score:.4f}")

    return bleu_scores

def calculate_bertscore(selection_dict, ref_dict, lang="en"):
    """
    Calculate BERTScore (F1) for selections vs references.

    selection_dict / ref_dict have the same structure as in calculate_metrics
    (tokenized hypotheses/references), so tokens are joined back into strings
    before scoring.
    """
    from bert_score import score as bert_score_fn

    bertscore_scores = {}
    for mode in selection_dict:
        hypotheses = []
        references = []
        for url, selections in selection_dict[mode].items():
            if url in ref_dict:
                refs = ref_dict[url]
                ref_texts = [" ".join(ref) for ref in refs]
                for sel in selections:  # Compare each generated selection with all references for that URL
                    if sel:
                        hypotheses.append(" ".join(sel))
                        references.append(ref_texts)
        if hypotheses and references:
            try:
                _, _, f1 = bert_score_fn(hypotheses, references, lang=lang, verbose=False)
                bertscore_scores[mode] = f1.mean().item()
            except Exception:
                logger.exception(f"BERTScore calculation failed for mode \"{mode}\"")
                bertscore_scores[mode] = 0.0
        else:
            bertscore_scores[mode] = 0.0

    logger.info("BERTScore (F1) scores:")
    for mode, score in bertscore_scores.items():
        logger.info(f" - {mode}: {score:.4f}")

    return bertscore_scores

def add_means(metrics_dict: dict):
    """
    Add to metrics_dict a "mean" mode that contains the average of all metrics.
    """
    suma = defaultdict(float)
    count = 0

    # Iterate over all modes except "mean"
    for mode, data in metrics_dict.items():
        if mode == "mean":
            continue
        for metric_name, metric_values in data.items():  # for example "BLEU"
            for key, value in metric_values.items():
                suma[(metric_name, key)] += value
        count += 1

    # Calculate the mean
    media = defaultdict(dict)
    for (metric_name, key), total in suma.items():
        media[metric_name][key] = total / count

    # Add the "mean" mode
    metrics_dict["mean"] = dict(media)

    return metrics_dict

def save_results_csv(data, output_dir="./data_out"):
    """
    Saves results in CSV files, one for each timestamp.
    Each file contains metrics for each condition and mode.
    """
    # Dump metrics_train into a separate CSV per timestamp if present
    os.makedirs(output_dir, exist_ok=True)
    for timestamp, content in data.items():
        metrics_train = content.get("metrics_train", {})
        if not metrics_train:
            continue
        rows = []
        for condition, modes in metrics_train.items():
            for mode, values in modes.items():
                if isinstance(values, dict):
                    row = {"timestamp": timestamp, "condition": condition, "mode": mode}
                    row.update(values)
                    rows.append(row)
        if rows:
            df = pd.DataFrame(rows)
            safe_timestamp = timestamp.replace(":", "-").replace(" ", "_")
            csv_path = os.path.join(output_dir, f"results_{safe_timestamp}_train.csv")
            df.to_csv(csv_path, index=False)
    os.makedirs(output_dir, exist_ok=True)
    for timestamp, content in data.items():
        metrics = content.get("metrics", {})
        rows = []
        for condition, modes in metrics.items():
            for mode, values in modes.items():
                if isinstance(values, dict):
                    row = {"timestamp": timestamp, "condition": condition, "mode": mode}
                    row.update(values)
                    rows.append(row)
        if rows:
            df = pd.DataFrame(rows)
            # Clean the timestamp to use it in the file name
            safe_timestamp = timestamp.replace(":", "-").replace(" ", "_")
            csv_path = os.path.join(output_dir, f"results_{safe_timestamp}.csv")
            df.to_csv(csv_path, index=False)

def last_click_position(vec):
    if not vec:
        return 0
    for i in range(len(vec) - 1, -1, -1):
        try:
            if int(vec[i]) == 1:
                return i + 1
        except Exception:
            continue
    return 0

# Compute click distributions from preds (y_true and y_pred)
def compute_click_distributions(preds_dict):
    dist = {}
    for mode, data in preds_dict.items():
        y_trues = data.get("y_true", []) or []
        y_preds = data.get("y_pred", []) or []
        # determine max length across all sessions for this mode
        max_len = 0
        for lst in (y_trues + y_preds):
            if isinstance(lst, list):
                max_len = max(max_len, len(lst))
        if max_len == 0:
            dist[mode] = {"true_counts": [], "true_total_sessions": 0, "true_prob": [], "pred_counts": [], "pred_total_sessions": 0, "pred_prob": []}
            continue
        true_counts = [0] * max_len
        pred_counts = [0] * max_len
        true_sessions = 0
        pred_sessions = 0
        for lst in y_trues:
            if not isinstance(lst, list) or len(lst) == 0:
                continue
            true_sessions += 1
            for idx, v in enumerate(lst):
                if idx < max_len:
                    true_counts[idx] += int(v)
        for lst in y_preds:
            if not isinstance(lst, list) or len(lst) == 0:
                continue
            pred_sessions += 1
            for idx, v in enumerate(lst):
                if idx < max_len:
                    pred_counts[idx] += int(v)
        true_prob = [ (c / true_sessions) if true_sessions>0 else 0 for c in true_counts ]
        pred_prob = [ (c / pred_sessions) if pred_sessions>0 else 0 for c in pred_counts ]
        dist[mode] = {
            "true_counts": true_counts,
            "true_total_sessions": true_sessions,
            "true_prob": true_prob,
            "pred_counts": pred_counts,
            "pred_total_sessions": pred_sessions,
            "pred_prob": pred_prob
        }
    return dist