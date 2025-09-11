#!/usr/bin/env python3
import logging
import pandas as pd
import numpy as np
import string
import re
import nltk
from nltk.corpus import stopwords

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
    # Eliminar caracteres especiales y puntuación
    text = re.sub(r'\W', ' ', text)
    # Tokenizar
    words = nltk.word_tokenize(text)
    
    # Filtrar puntuación y stopwords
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