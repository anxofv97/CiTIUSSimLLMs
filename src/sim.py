#!/usr/bin/env python3
import re
import pandas as pd
import logging
import logging.config
import json
import random
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from bert_score import score as bert_score

from .aux import remove_stopwords, remove_duplicates, next_poisson
from .llm import run_prompt

logger = logging.getLogger(__name__)


def load_dataset(DATA_DIR="./user_study_data/"):
    """Loads all CSVs and merges them into a single DataFrame."""
    # Load CSVs
    users = pd.read_csv(DATA_DIR+"User.csv")
    source_articles = pd.read_csv(DATA_DIR+"source-articles.csv")
    search_results = pd.read_csv(DATA_DIR+"SearchResults.csv")
    page_visit = pd.read_csv(DATA_DIR+"PageVisit.csv")

    #demographic = pd.read_csv(DATA_DIR+"Demographic.csv")
    #post_eval = pd.read_csv(DATA_DIR+"PostEvaluate.csv")

    # Merge users with search_results on user_id
    search_results = search_results.merge(users, left_on="user_id", right_on="_id", suffixes=("_search", "_user"))

    # Get first search of each user in no_boost condition
    first_search_results = search_results.copy()
    first_search_results = first_search_results[first_search_results["condition"] == "no_boost"]
    first_search_results = first_search_results[first_search_results["position"] == 1]
    first_search_results["created_at_search"] = pd.to_datetime(first_search_results["created_at_search"])
    first_search_results = first_search_results.sort_values("created_at_search").drop_duplicates(subset="user_id", keep="first")

    first_search_results.to_csv("./data_out/search_results_users.csv", index=False)
    # Here we need to join search_results and page_visit. The search_result will have an extra column for visited or not
    return source_articles, search_results, page_visit, first_search_results


def initial_query_baseline_selection(source_articles, REPEAT_GEN=1):
    """
    Run a baseline simulation with random and popular query selection strategies.

    REPEAT_GEN: Number of times to repeat the random query generation for averaging results.
    """
    logger.info("Running initial query baseline selection...")
    logger.info("Cleaning Data...")
    # Include headline for both first_para and full_text
    source_articles["first_para"] = source_articles["headline"] + ' ' + source_articles["first_para"]
    source_articles["full_text"] = source_articles["headline"] + ' ' + source_articles["full_text"]
    # Clean source_articles
    for col in ["headline", "first_para", "full_text"]:
        if col in source_articles.columns:
            source_articles[col] = source_articles[col].apply(remove_stopwords)
            # Create col without duplicates
            source_articles[col + "_nodup"] = source_articles[col].apply(remove_duplicates)
    # Save cleaned data
    source_articles.to_csv("./data_out/source-articles_clean.csv", index=False)
    # Initial Query
    urls = source_articles["url"]
    selection_dict = {
        "random_headline": {url: [] for url in urls},
        "random_first_para": {url: [] for url in urls},
        "random_full_text": {url: [] for url in urls},
        "popular_headline": {url: [] for url in urls},
        "popular_first_para": {url: [] for url in urls},
        "popular_full_text": {url: [] for url in urls}
    }
    # Mapping mode to column name to avoid repetition
    mode_column_map = {
        "random_headline": "headline_nodup",
        "random_first_para": "first_para_nodup",
        "random_full_text": "full_text_nodup",
        "popular_headline": "headline",
        "popular_first_para": "first_para",
        "popular_full_text": "full_text"
    }

    # Make selection for 6 modes using the mapping
    for _ in range(REPEAT_GEN):
        for mode, col in mode_column_map.items():
            for idx, line in enumerate(source_articles[col]):
                words = line.split()
                url = source_articles.iloc[idx]["url"]
                if words:
                    selection_list = [random.choice(words) for _ in range(next_poisson())]
                else:
                    selection_list = []
                selection_dict[mode][url].append(selection_list)
    return selection_dict

def calculate_metrics_queries(selection_dict, first_search_results):
    """
    Calculate BLEU and BERTScore for the selection_dict against the first_search_results.

    selection_dict: dict with structure {mode: {url: [list of tokenized queries]}}
    first_search_results: DataFrame with columns 'article' (url) and 'query' (reference query)
    """
    print("--------------------------------")
    print(selection_dict)
    print("--------------------------------")
    # Prepare references dictionary: url -> list of tokenized queries
    ref_dict = {}
    for _, row in first_search_results.iterrows():
        url = row["article"]
        query = row["query"]
        # Remove special characters and extra spaces from reference queries
        query = re.sub(r'\W', ' ', query)
        query = re.sub(r'\s+', ' ', query)
        if pd.notna(query):
            tokens = nltk.word_tokenize(str(query).lower())
            if url not in ref_dict:
                ref_dict[url] = []
            ref_dict[url].append(tokens)
    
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

def initial_query_llm(source_articles, prompt, instructions=None):
    """
    Run a baseline simulation with random and popular query selection strategies.

    REPEAT_GEN: Number of times to repeat the random query generation for averaging results.
    """
    logger.info("Running LLM initial query...")
    logger.info("Cleaning Data...")
    # Include headline for both first_para and full_text
    source_articles["first_para"] = source_articles["headline"] + ' ' + source_articles["first_para"]
    source_articles["full_text"] = source_articles["headline"] + ' ' + source_articles["full_text"]

    # Initial Query
    urls = source_articles["url"]
    query_dict = {
        "headline_llm": {url: [] for url in urls},
        "first_para_llm": {url: [] for url in urls},
        "full_text_llm": {url: [] for url in urls}
    }
    # Mapping mode to column name to avoid repetition
    mode_column_map = {
        "headline_llm": "headline",
        "first_para_llm": "first_para",
        "full_text_llm": "full_text"
    }

    for mode, col in mode_column_map.items():
        for idx, line in enumerate(source_articles[col]):
            url = source_articles.iloc[idx]["url"]
            if line:
                full_prompt = prompt.replace("<DATA>", line)
                logger.info(f"Running prompt: {full_prompt}")
                logger.info(f"Instructions: {instructions}")
                query = run_prompt(prompt=full_prompt, instructions=instructions)[1]
                logger.info(f"Generated query: {query}")
            else:
                query = None
            query_dict[mode][url].append(nltk.word_tokenize(str(query).lower()))    # Query tokenized
    return query_dict

def run_simulation(baseline_repetitions=0, initial_query_prompt=None, initial_query_instructions=None, 
                   reformulation_query=None, reformulation_instructions=None, output_file="./data_out/results.json"):
    # Results dict to be saved to disk
    results = {
        "config": {
            "baseline_repetitions": baseline_repetitions,
            "initial_query_prompt": initial_query_prompt,
            "initial_query_instructions": initial_query_instructions,
            "reformulation_query": reformulation_query,
            "reformulation_instructions": reformulation_instructions
        },
        "baseline": {},
        "llm": {}
    }
    logger.info("Loading Data...")
    source_articles, search_results, page_visit, first_search_results = load_dataset()
    logger.info(source_articles.head())
    # Run selection strategies for initial query
    if baseline_repetitions:
        selection_dict = initial_query_baseline_selection(source_articles, baseline_repetitions)
        results["baseline"]["selection_dict"] = selection_dict
        logger.info(selection_dict)
        bleu_scores, bert_scores = calculate_metrics_queries(selection_dict, first_search_results)
        results["baseline"]["metrics"] = {
            "BLEU": bleu_scores,
            "BERTScore": bert_scores
        }
    # Run model-based strategies for initial query
    if initial_query_prompt is not None:
        query_dict = initial_query_llm(source_articles, prompt=initial_query_prompt, instructions=initial_query_instructions)
        results["llm"]["query_dict"] = query_dict
        bleu_scores, bert_scores = calculate_metrics_queries(query_dict, first_search_results)
        results["llm"]["metrics"] = {
            "BLEU": bleu_scores,
            "BERTScore": bert_scores
        }
    
    # Save all results to a single JSON file
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)