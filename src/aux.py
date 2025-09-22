#!/usr/bin/env python3
import logging
import pandas as pd
import numpy as np
import string
import re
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

def query_length_mean():
    """
    Calculate the mean length of queries in the dataset, excluding duplicates. RESULT: 7.75 (7.79 including duplicates)
    """
    _, df, _ = load_dataset()

    # Drop duplicate queries
    print(df.shape)
    df = df.drop_duplicates(subset=["query"])
    print(df.shape)
    # Word count in query col
    df["word_count"] = df["query"].str.split().str.len()

    # Calc mean of word count
    mean_word_count = df["word_count"].mean()

    print("Word count mean in 'query' (dropping duplicates):", mean_word_count)

def calculate_metrics(selection_dict, ref_dict):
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

def add_means(section: dict):
    modes = [k for k in section if k != "mean"]
    mean_block = {}

    for sub in ["baseline", "llm"]:
        acc = defaultdict(lambda: defaultdict(list))
        for mode in modes:
            metrics = section[mode].get(sub, {}).get("metrics", {})
            for metric, vals in metrics.items():
                for k, v in vals.items():
                    acc[metric][k].append(v)

        # calcular medias si existen valores
        mean_metrics = {
            metric: {k: sum(vs)/len(vs) for k, vs in vals.items()}
            for metric, vals in acc.items()
        }
        mean_block[sub] = {"metrics": mean_metrics} if mean_metrics else {}

    section["mean"] = mean_block
    return section

def save_results_csv(results, output_file):
    conditions = ["no_boost", "read_1st", "read_all", "own_words", "multiple_queries", "mean"]

    def build_table(results_part, section):
        """
        results_part = results["results"]["initial_query"] o ["reformulation"]
        section = "baseline" o "llm"
        """
        rows = {}
        for cond in conditions:
            if cond not in results_part:
                continue
            metrics = results_part[cond].get(section, {}).get("metrics", {}).get("BLEU", {})
            for metric_name, value in metrics.items():
                if metric_name not in rows:
                    rows[metric_name] = {}
                rows[metric_name][cond] = value
        # Convertir a DataFrame ordenando columnas
        df = pd.DataFrame(rows).T  # filas = métricas, columnas = condiciones
        df = df[conditions]  # asegurar orden
        return df
    # Initial Query - Baseline
    try:
        iq_baseline = build_table(results["results"]["initial_query"], "baseline")
        iq_baseline.to_csv(output_file.replace(".json", "_initial_query_baseline.csv"), index_label="Modo/condition")
    except Exception:
        logger.warning("Couldn't save Initial Query Baseline data to CSV")
    # Initial Query - LLM
    try:
        iq_llm = build_table(results["results"]["initial_query"], "llm")
        iq_llm.to_csv(output_file.replace(".json", "_initial_query_llm.csv"), index_label="Modo/condition")
    except Exception:
        logger.warning("Couldn't save Initial Query LLM data to CSV")
    # Reformulation - Baseline
    try:
        ref_baseline = build_table(results["results"]["reformulation"], "baseline")
        ref_baseline.to_csv(output_file.replace(".json", "_reformulation_baseline.csv"), index_label="Modo/condition")
    except Exception:
        logger.warning("Couldn't save Reformulation Baseline data to CSV")
    # Reformulation - LLM
    try:
        ref_llm = build_table(results["results"]["reformulation"], "llm")
        ref_llm.to_csv(output_file.replace(".json", "_reformulation_llm.csv"), index_label="Modo/condition")
    except Exception:
        logger.warning("Couldn't save Reformulation LLM data to CSV")
    logger.info("Results saved to CSVs")