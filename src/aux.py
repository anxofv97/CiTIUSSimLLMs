#!/usr/bin/env python3
import logging
import pandas as pd
import numpy as np
import string
import re
import nltk
from nltk.corpus import stopwords
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from bert_score import score as bert_score

logger = logging.getLogger(__name__)
# Stop words & punctuation
#nltk.download('stopwords')
#nltk.download('punkt')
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

    # Calcula BERTScore
    bert_scores = {}
    for mode in selection_dict:
        preds = []
        refs = []
        for url, selections in selection_dict[mode].items():
            if url in ref_dict:
                references = [" ".join(ref) for ref in ref_dict[url]]
                for sel in selections:
                    if sel:
                        pred = " ".join(sel)
                        for ref in references:  # Compare each generated selection with all references for that URL
                            preds.append(pred)
                            refs.append(ref)
        if preds and refs:
            P, R, F1 = bert_score(preds, refs, lang="en", verbose=False)
            bert_scores[mode] = float(F1.mean())
        else:
            bert_scores[mode] = 0.0
    
    logger.info("BERTScore F1:")
    for mode, score in bert_scores.items():
        logger.info(f" - {mode}: {score:.4f}")
    return bleu_scores, bert_scores