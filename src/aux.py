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
    # Calcula BLEU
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

def add_means(metrics_dict: dict):
    """
    Add to metrics_dict a "mean" mode that contains the average of all metrics.
    """
    suma = defaultdict(float)
    count = 0

    # Recorremos todos los modos excepto "mean"
    for mode, data in metrics_dict.items():
        if mode == "mean":
            continue
        for metric_name, metric_values in data.items():  # por ejemplo "BLEU"
            for key, value in metric_values.items():
                suma[(metric_name, key)] += value
        count += 1

    # Calculamos la media
    media = defaultdict(dict)
    for (metric_name, key), total in suma.items():
        media[metric_name][key] = total / count

    # Añadimos el modo "mean"
    metrics_dict["mean"] = dict(media)

    return metrics_dict

def save_results_csv(data, output_dir="./data_out"):
    """
    Saves results in CSV files, one for each timestamp.
    Each file contains metrics for each condition and mode.
    """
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
            # Limpia el timestamp para usarlo en el nombre del archivo
            safe_timestamp = timestamp.replace(":", "-").replace(" ", "_")
            csv_path = os.path.join(output_dir, f"results_{safe_timestamp}.csv")
            df.to_csv(csv_path, index=False)