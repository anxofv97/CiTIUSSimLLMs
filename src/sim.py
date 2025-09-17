#!/usr/bin/env python3
import re
import pandas as pd
import logging
import logging.config
import json
import random
import nltk

from .aux import remove_stopwords, remove_duplicates, next_poisson, calculate_metrics
from .llm import run_prompt

logger = logging.getLogger(__name__)


def load_dataset(DATA_DIR="./user_study_data/", condition_filtering="no_boost"):
    """Loads all CSVs and merges them into a single DataFrame.
    
    """
    # Load CSVs
    users = pd.read_csv(DATA_DIR+"User.csv")
    source_articles = pd.read_csv(DATA_DIR+"source-articles.csv")
    source_articles.to_csv("./data_out/source_articles.csv", index=False)
    search_results = pd.read_csv(DATA_DIR+"SearchResults.csv")
    page_visit = pd.read_csv(DATA_DIR+"PageVisit.csv")

    #demographic = pd.read_csv(DATA_DIR+"Demographic.csv")
    #post_eval = pd.read_csv(DATA_DIR+"PostEvaluate.csv")

    # Merge users with search_results on user_id
    search_results = search_results.merge(users, left_on="user_id", right_on="_id", suffixes=("_search", "_user"))
    
    # Merge PageVisit.csv with SearchResults.csv
    page_visit = page_visit[["url", "user_id", "created_at"]].rename(columns={"created_at": "visited_at"})
    search_results = search_results.merge(page_visit, on=["url", "user_id"], how="left")

    # Create bool visited or not
    search_results["visited"] = search_results["visited_at"].notna()
    search_results.to_csv("./data_out/search_results.csv", index=False)

    return source_articles, search_results


def initial_query_baseline_selection(source_articles, initial_query_baseline_repetitions=1):
    """
    Run a baseline simulation with random and popular query selection strategies for initial query.

    initial_query_baseline_repetitions: Number of times to repeat the random query generation for averaging results.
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
    for _ in range(initial_query_baseline_repetitions):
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

def initial_query_llm(source_articles, prompt, instructions=None):
    """
    Run query generation using LLM for initial query.

    source_articles: DataFrame with source articles.
    prompt: Prompt template with <DATA> placeholder for article text.
    instructions: Optional instructions for the LLM.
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
                # Remove extra spaces and special characters
                line = re.sub(r'\W', ' ', line)
                line = re.sub(r'\s+', ' ', line)
                # Replace placeholder in prompt
                full_prompt = prompt.replace("<DATA>", line)
                logger.info(f"Running prompt: {full_prompt}")
                logger.info(f"Instructions: {instructions}")
                query = run_prompt(prompt=full_prompt, instructions=instructions)[1]
                logger.info(f"Generated query: {query}")
            else:
                query = None
            query_dict[mode][url].append(nltk.word_tokenize(str(query).lower()))    # Query tokenized
    return query_dict

def calculate_metrics_initial_query(selection_dict, first_search_results):
    """
    Calculate BLEU and BERTScore for the selection_dict against the first_search_results.

    selection_dict: dict with structure {mode: {url: [[token1, token2], [token1, token2, token3], ...]}}.
    first_search_results: DataFrame with columns 'article' (url) and 'query' (reference query)
    """
    logger.info("Calculating metrics for initial query...")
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
    
    bleu_scores, bert_scores = calculate_metrics(selection_dict, ref_dict)
    return bleu_scores, bert_scores

def reformulation_baseline_selection(first_search_results, reformulation_baseline_repetitions=1):
    """
    Run a baseline simulation with random and popular query selection strategies for query reformulation.

    first_search_results: DataFrame with first search results.
    reformulation_baseline_repetitions: Number of times to repeat the random query generation for averaging results.
    """
    logger.info("Running reformulation baseline selection...")
    logger.info("Cleaning Data...")
    # Also include name for snippet
    first_search_results["snippet"] = first_search_results["name"] + ' ' + first_search_results["snippet"]

    # Article URLs
    urls = first_search_results["article"]
    selection_dict = {
        "random_name": {url: [] for url in urls},
        "random_snippet": {url: [] for url in urls},
        "popular_name": {url: [] for url in urls},
        "popular_snippet": {url: [] for url in urls}
    }
    # Mapping mode to column name to avoid repetition
    mode_column_map = {
        "random_name": "name",
        "random_snippet": "snippet",
        "popular_name": "name",
        "popular_snippet": "snippet"
    }

    # Group by user and search (10 results)
    grouped = first_search_results.groupby(["user_id", "created_at_search"])

    for (user_id, search_time), group in grouped:
        url = group["article"].iloc[0]
        for mode, col in mode_column_map.items():
            # 1) juntar todos los textos de esa búsqueda
            corpus = " ".join(group[col].dropna().tolist())

            corpus_clean = remove_stopwords(corpus)
            corpus_nodup = remove_duplicates(corpus_clean)

            words = corpus_nodup.split()
            # Select with or without repetition
            if mode == "random_name" or mode == "random_snippet":
                words = corpus_nodup.split()
            elif mode == "popular_name" or mode == "popular_snippet":
                words = corpus_clean.split()

            # Generate selection
            selection_dict[mode][url] = []
            for _ in range(reformulation_baseline_repetitions):
                if words:
                    selection_list = [random.choice(words) for _ in range(next_poisson())]
                else:
                    selection_list = []
                selection_dict[mode][url].append(selection_list)

    return selection_dict

def reformulation_llm(first_search_results, prompt, instructions=None):
    """
    Run query generation using LLM for reformulation.

    first_search_results: DataFrame with first search results.
    prompt: Prompt template with <DATA> placeholder for article text.
    instructions: Optional instructions for the LLM.
    """
    logger.info("Running LLM reformulation query...")
    logger.info("Cleaning Data...")
    # Also include name for snippet
    first_search_results["snippet"] = first_search_results["name"] + ' ' + first_search_results["snippet"]

    # Initial Query
    urls = first_search_results["article"]
    query_dict = {
        "name_llm": {url: [] for url in urls},
        "snippet_llm": {url: [] for url in urls}
    }
    # Mapping mode to column name to avoid repetition
    mode_column_map = {
        "name_llm": "name",
        "snippet_llm": "snippet"
    }

    # Group by user and search (10 results)
    grouped = first_search_results.groupby(["user_id", "created_at_search"])

    for (user_id, search_time), group in grouped:
        url = group["article"].iloc[0]
        last_query = group["query"].iloc[0]
        for mode, col in mode_column_map.items():
            # 1) juntar todos los textos de esa búsqueda
            line = " ".join(group[col].dropna().astype(str).tolist())
            logger.info(line)
            if line:
                # Remove extra spaces and special characters
                line = re.sub(r'\W', ' ', line)
                line = re.sub(r'\s+', ' ', line)
                full_prompt = prompt.replace("<LAST_QUERY>", last_query).replace("<DATA>", line)
                logger.info(f"Running prompt: {full_prompt}")
                logger.info(f"Instructions: {instructions}")
                query = run_prompt(prompt=full_prompt, instructions=instructions)[1]
                logger.info(f"Generated query: {query}")
            else:
                query = None
            query_dict[mode][url].append(nltk.word_tokenize(str(query).lower()))    # Query tokenized
    return query_dict

def calculate_metrics_reformulation(selection_dict, remaining_search_results):
    """
    Calculate BLEU and BERTScore for the selection_dict against the remaining_search_results (all search minus first searches).

    selection_dict: dict with structure {mode: {url: [[token1, token2], [token1, token2, token3], ...]}}.
    remaining_search_results: DataFrame with columns 'article' (url) and 'query' (reference query)
    """
    logger.info("Calculating metrics for reformulation...")
    # Prepare references dictionary: url -> list of tokenized queries
    ref_dict = {}
    for _, row in remaining_search_results.iterrows():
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
    
    bleu_scores, bert_scores = calculate_metrics(selection_dict, ref_dict)
    return bleu_scores, bert_scores

def run_simulation(initial_query_baseline_repetitions=0, initial_query_prompt=None, initial_query_instructions=None, 
                   reformulation_baseline_repetitions=0, reformulation_prompt=None, reformulation_instructions=None, 
                   condition_filtering=None, output_file="./data_out/results.json"):
    # Results dict to be saved to disk
    results = {
        "config": {
            "initial_query_baseline_repetitions": initial_query_baseline_repetitions,
            "condition_filtering": condition_filtering,
            "initial_query_prompt": initial_query_prompt,
            "initial_query_instructions": initial_query_instructions,
            "reformulation_query": reformulation_prompt,
            "reformulation_instructions": reformulation_instructions
        },
        "initial_query": {"baseline": {}, "llm": {}},
        "reformulation": {"baseline": {}, "llm": {}}
    }
    logger.info("Loading Data...")
    source_articles, search_results = load_dataset(condition_filtering=condition_filtering)
    logger.info(source_articles.head())

    # Filter by condition
    if condition_filtering is not None:
        search_results = search_results[search_results["condition"] == condition_filtering]
    search_results["created_at_search"] = pd.to_datetime(search_results["created_at_search"])
    search_results.to_csv("./data_out/search_results_condition.csv", index=False)
    
    # Get only first search results and only first entry
    first_search_results_first = search_results.copy()
    first_search_results_first["created_at_search"] = pd.to_datetime(first_search_results_first["created_at_search"])
    first_search_results_first = first_search_results_first.sort_values("created_at_search").drop_duplicates(subset="user_id", keep="first")
    first_search_results_first.to_csv("./data_out/first_search_results_first.csv", index=False)

    # Obtain first search per user (using timestamp)
    first_search_per_user = (
        search_results.groupby("user_id")["created_at_search"]
        .min()
        .reset_index()
        .rename(columns={"created_at_search": "first_created_at_search"})
    )

    # Unir con el dataset original para quedarnos con TODA la primera búsqueda
    # Merge with original dataset to get ALL first search per user
    first_search_results_all = search_results.merge(
        first_search_per_user,
        left_on=["user_id", "created_at_search"],
        right_on=["user_id", "first_created_at_search"],
        how="inner"
    )
    first_search_results_all.to_csv("./data_out/first_search_results_all.csv", index=False)

    # Total - first
    remaining_search_results = search_results[~search_results["_id_search"].isin(first_search_results_all["_id_search"])]
    remaining_search_results.to_csv("./data_out/remaining_search_results.csv", index=False)

    ########################
    ##### INITIAL QUERY ####
    ########################
    # Run selection strategies for initial query
    if initial_query_baseline_repetitions:
        selection_dict = initial_query_baseline_selection(source_articles, initial_query_baseline_repetitions)
        results["initial_query"]["baseline"]["queries"] = selection_dict
        bleu_scores, bert_scores = calculate_metrics_initial_query(selection_dict, first_search_results_first)
        results["initial_query"]["baseline"]["metrics"] = {
            "BLEU": bleu_scores,
            "BERTScore": bert_scores
        }
    # Run model-based strategies for initial query
    if initial_query_prompt is not None:
        query_dict = initial_query_llm(source_articles, prompt=initial_query_prompt, instructions=initial_query_instructions)
        results["initial_query"]["llm"]["queries"] = query_dict
        bleu_scores, bert_scores = calculate_metrics_initial_query(query_dict, first_search_results_first)
        results["initial_query"]["llm"]["metrics"] = {
            "BLEU": bleu_scores,
            "BERTScore": bert_scores
        }
    ##############################
    ##### QUERY REFORMULATION ####
    ##############################
    # Run baseline strategies for reformulation
    if reformulation_baseline_repetitions:
        selection_dict = reformulation_baseline_selection(first_search_results_all, reformulation_baseline_repetitions)
        results["reformulation"]["baseline"]["queries"] = selection_dict
        bleu_scores, bert_scores = calculate_metrics_reformulation(selection_dict, remaining_search_results)
        results["reformulation"]["baseline"]["metrics"] = {
            "BLEU": bleu_scores,
            "BERTScore": bert_scores
        }
    # Run model-based strategies for reformulation
    if reformulation_prompt is not None:
        query_dict = reformulation_llm(first_search_results_all, prompt=reformulation_prompt, instructions=reformulation_instructions)
        results["reformulation"]["llm"]["queries"] = query_dict
        bleu_scores, bert_scores = calculate_metrics_reformulation(query_dict, remaining_search_results)
        results["reformulation"]["llm"]["metrics"] = {
            "BLEU": bleu_scores,
            "BERTScore": bert_scores
        }
    
    # Save all results to a single JSON file
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
