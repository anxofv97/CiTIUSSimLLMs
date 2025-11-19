#!/usr/bin/env python3
import re
import numpy as np
import pandas as pd
import logging
import logging.config
import json
import random
import nltk
from datetime import datetime

from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report
from pyclick.click_models.PBM import PBM
from pyclick.click_models.UBM import UBM
from pyclick.click_models.DBN import DBN
from pyclick.click_models.DCM import DCM
from pyclick.search_session import SearchResult, SearchSession

from .aux import remove_stopwords, remove_duplicates, next_poisson, calculate_metrics, add_means, save_results_csv, \
    last_click_position, compute_click_distributions
from .llm import LazyLLM
from .read_scraped import read_scraped_text_for_url
from .notify import notify_start_process, notify_end_process

logger = logging.getLogger(__name__)

def get_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

def load_dataset(DATA_DIR="./user_study_data/"):
    """Loads all CSVs and merges them into a single DataFrame.
    
    Args:
        DATA_DIR (str): Directory where the CSVs are.
    """
    # Load CSVs
    users = pd.read_csv(DATA_DIR+"User.csv")
    source_articles = pd.read_csv(DATA_DIR+"source-articles.csv")
    
    search_results = pd.read_csv(DATA_DIR+"SearchResults.csv")
    page_visit = pd.read_csv(DATA_DIR+"PageVisit.csv")

    # Merge users with search_results on user_id
    search_results = search_results.merge(users, left_on="user_id", right_on="_id", suffixes=("_search", "_user"))
    
    # Merge PageVisit.csv with SearchResults.csv
    page_visit = page_visit[["url", "user_id", "created_at"]].rename(columns={"created_at": "visited_at"})
    search_results = search_results.merge(page_visit, on=["url", "user_id"], how="left")

    # Create bool visited or not
    search_results["visited"] = search_results["visited_at"].notna()
    
    return source_articles, search_results

def _prepare_search_results(search_results):
    """
    Normalize search_results: ensure created_at_search datetime, visited as int and session_id exists.
    Returns a copy.
    """
    df = search_results.copy()
    # Ensure timestamp is parsed as datetime when possible
    if "created_at_search" in df.columns:
        df["created_at_search"] = pd.to_datetime(df["created_at_search"])
    df['visited'] = df['visited'].astype(int)
    df["session_id"] = df["user_id"].astype(str) + "_" + df["created_at_search"].astype(str)
    return df

def _augment_source_with_headline(source_articles):
    """
    Ensure source_articles has combined headline + first_para and headline + full_text fields used elsewhere.
    Returns a copy.
    """
    df = source_articles.copy()
    # Include headline for both first_para and full_text (used in many functions)
    if "headline" in df.columns:
        df["full_text"] = df["headline"] + '\n' + df["full_text"]
        df["first_para"] = df["headline"] + '\n' + df["first_para"]
    return df

def _augment_snippet_with_name(search_results):
    """
    Ensure search_results has combined name + snippet field used elsewhere.
    Returns a copy.
    """
    df = search_results.copy()
    if "name" in df.columns:
        df["snippet"] = df["name"] + '\n' + df["snippet"]
    return df


def _get_mode_column_map(mode="basic"):
    """
    Returns the common mapping used in several LLM/click/stopping functions:
      mode -> (col, n, article_mode)
    Where col is the SERP column (name/snippet), n is max results (None means all), article_mode is which article text to use.
    """
    if mode == "basic":
        return {
                "name_llm_headline": ("name", None, "headline"),
                "snippet_llm_headline": ("snippet", None, "headline"),
                "name_llm_first_para": ("name", None, "first_para"),
                "snippet_llm_first_para": ("snippet", None, "first_para"),
                "name_llm_full_text": ("name", None, "full_text"),
                "snippet_llm_full_text": ("snippet", None, "full_text"),
            }
    elif mode == "click_agent":
        return {
                "name_llm_full_text": ("name", None, "full_text"),
                "snippet_llm_full_text": ("snippet", None, "full_text")
            }
    else:
        raise ValueError(f"Unknown mode {mode} for mode_column_map")
    

def _entries_to_serp_line(entries):
    """
    Convert list of strings entries to the SERP line format:
      "[1] first\n[2] second\n..."
    Returns (line, n_results)
    """
    line = "\n".join([f"[{i+1}] {txt}" for i, txt in enumerate(entries)])
    return line, len(entries)

def _get_article_text_for_url(source_articles, url, article_mode):
    """
    Safe extraction of article text from source_articles for a given url and article_mode.
    Falls back to empty string if not found.
    """
    try:
        return source_articles.loc[source_articles["url"] == url, article_mode].iloc[0]
    except Exception:
        logger.exception("Article text not found for url %s and mode %s", url, article_mode)
        return ""

def _tokenize_lower(s):
    return nltk.word_tokenize(str(s).lower())

def _parse_response_list(response, n_results):
    """
    Parse a model response intended to be a list like "[1,0,1]" or "1,0,1" into a list of ints (0/1).
    If parsing fails or invalid values, returns a list of zeros length n_results.
    """
    try:
        # normalize brackets & spaces
        raw = response.strip().strip("[]")
        if raw == "":
            return [0] * n_results
        parts = [p for p in raw.replace(" ", "").split(",") if p != ""]
        parsed = [int(x) for x in parts]
        # Validate contents are 0 or 1
        if any(x not in [0,1] for x in parsed):
            raise ValueError("Response contains values other than 0 and 1")
        # Truncate or pad with zeros to match n_results
        parsed = parsed[:n_results] + [0] * max(0, n_results - len(parsed))
        return parsed
    except Exception:
        logger.exception("Error parsing response to list, returning zeros")
        return [0] * n_results

def _process_search_data(data, condition_filtering="no_boost"):
    """
    Processes search results to return first and second search results by user.
        
    Returns:
        search_results: DataFrame with all search results filtered by condition, with added 'search_number' column.
    """
    logger.info(f"Processing data using condition \"{condition_filtering}\"...")
    search_results = data.copy() # Make sure original DF is not modified
    # Filter by condition
    if condition_filtering is not None:
        search_results = search_results[search_results["condition"] == condition_filtering]
    # Ensure timestamp is parsed as datetime
    search_results["created_at_search"] = pd.to_datetime(search_results["created_at_search"])

    try:
        search_results = _augment_snippet_with_name(search_results)
    except Exception:
        logger.exception("Failed to augment snippet with name; continuing without augmentation.")

    # Order by user, timestamp and result position
    search_results = search_results.sort_values(['user_id', 'created_at_search', 'position'])
    # Give incremental number per user search
    search_results['search_number'] = (
        search_results.groupby('user_id')['created_at_search'].rank(method='dense').astype(int) - 1
    )

    # Move wider columns to the end (easier CSV inspection)
    cols_to_move_end = ['query', 'name', 'snippet', 'url', 'article']
    other_cols = [col for col in search_results.columns if col not in cols_to_move_end]
    search_results = search_results[other_cols + cols_to_move_end]
    # Drop unused (or duplicated) columns
    search_results = search_results.drop(columns=['_id_user', 'created_at_user', 'prolific_id', 'window_width'])

    return search_results

def _create_search_session_folds(search_results, number_folds=10):
    """
    Processes search results to create search sessions for click models. Each session corresponds to a user search (10 results).

    Returns:
        folds: dict with structure {fold_idx: {"train_idx": [], "test_idx": [], "train_sessions": [], "test_sessions": [], "train_session_ids": [], "test_session_ids": []}}
    """
    search_results = search_results.copy()
    search_results['visited'] = search_results['visited'].astype(int)
    search_results["session_id"] = search_results["user_id"].astype(str) + "_" + search_results["created_at_search"].astype(str)

    # Agrupar por sesión y ordenar por posición
    sessions = []
    session_ids = []
    for session_id, group in search_results.groupby("session_id"):
        group = group.sort_values("position")
        session = SearchSession(query="")
        max_results = 10
        for _, row in group.head(max_results).iterrows():
            sr = SearchResult(
                search_result_id=row.get("url", ""),
                click=int(row["visited"])
            )
            session.web_results.append(sr)
        sessions.append(session)
        session_ids.append(session_id)

    # Count sessions by number of clicks
    logger.info(f"Número total de sesiones: {len(sessions)}")
    click_counts = {}
    for session in sessions:
        n_clicks = sum(sr.click for sr in session.web_results)
        click_counts[n_clicks] = click_counts.get(n_clicks, 0) + 1
    for n_clicks in sorted(click_counts.keys()):
        logger.info(f"Sesiones con {n_clicks} clicks: {click_counts[n_clicks]}")

    # Create folds
    kf = KFold(n_splits=number_folds, shuffle=True, random_state=42)
    folds = {}
    for fold_idx, (train_index, test_index) in enumerate(kf.split(sessions)):
        folds[fold_idx] = {
            "train_idx": train_index.tolist(),
            "test_idx": test_index.tolist(),
            "train_sessions": [sessions[i] for i in train_index],
            "test_sessions": [sessions[i] for i in test_index],
            "train_session_ids": [session_ids[i] for i in train_index],
            "test_session_ids": [session_ids[i] for i in test_index],
        }
    logger.info(f"Created {number_folds} folds for click model training and testing.")
    # Log fold sizes
    for fold_idx, fold in folds.items():
        logger.info(f"Fold {fold_idx}: {len(fold['train_sessions'])} train sessions, {len(fold['test_sessions'])} test sessions.")
    return folds

###########################
###### Initial Query ######
###########################

def _initial_query_baseline_selection(source_articles, repetitions=1):
    """
    Run a baseline simulation with random and popular query selection strategies for initial query.

    repetitions: Number of times to repeat the random query generation for averaging results.
    """
    source_articles = source_articles.copy()
    logger.info("Running initial query baseline selection...")
    logger.info("Cleaning Data...")
    # Clean source_articles
    for col in ["headline", "first_para", "full_text"]:
        if col in source_articles.columns:
            source_articles[col] = source_articles[col].apply(remove_stopwords)
            # Create col without duplicates
            source_articles[col + "_nodup"] = source_articles[col].apply(remove_duplicates)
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
    for _ in range(repetitions):
        for mode, col in mode_column_map.items():
            for idx, line in enumerate(source_articles[col]):
                # Remove special characters and extra spaces
                line = re.sub(r'\W', ' ', line)
                line = re.sub(r'\s+', ' ', line)
                words = line.split()
                url = source_articles.iloc[idx]["url"]
                if words:
                    selection_list = [random.choice(words) for _ in range(next_poisson())]
                else:
                    selection_list = []
                selection_dict[mode][url].append(selection_list)
    return selection_dict

def _initial_query_llm(model, source_articles, prompt, instructions=None, repetitions=1):
    """
    Run query generation using LLM for initial query.

    model (LazyLLM()): class encapsulating LLM model
    source_articles: DataFrame with source articles.
    prompt: Prompt template with <DATA> placeholder for article text.
    instructions: Optional instructions for the LLM.
    """
    source_articles = source_articles.copy()
    logger.info("Running LLM initial query...")

    # Initial Query
    urls = source_articles["url"]
    # Mapping mode to column name to avoid repetition
    mode_column_map = {
        "headline_llm": "headline",
        "first_para_llm": "first_para",
        "full_text_llm": "full_text"
    }
    query_dict = {
        mode: {url: [] for url in urls} for mode in mode_column_map.keys()
    }
    for _ in range(repetitions):
        for mode, col in mode_column_map.items():
            logger.info(f"Running initial query LLM for mode \"{mode}\"")
            for idx, line in enumerate(source_articles[col]):
                url = source_articles.iloc[idx]["url"]
                if line:
                    # Replace placeholder in prompt
                    full_prompt = prompt.replace("<PLACEHOLDER_WEB_DATA>", line)
                    logger.info(f"Running prompt: {full_prompt}")
                    logger.debug(f"Instructions: {instructions}")
                    query = model.run_prompt(prompt=full_prompt, instructions=instructions)[1]
                    logger.info(f"Generated query: {query}")
                else:
                    query = None
                query_dict[mode][url].append(_tokenize_lower(query))    # Query tokenized
    return query_dict

def _calculate_metrics_initial_query(selection_dict, search_results):
    """
    Calculate BLEU for the selection_dict against the first_search_results.

    selection_dict: dict with structure {mode: {url: [[token1, token2], [token1, token2, token3], ...]}}.
    first_search_results: DataFrame with columns 'article' (url) and 'query' (reference query)
    """
    logger.info("Calculating metrics for initial query...")
    # Get only one row of the first search results (list of initial queries)
    first_search_results_first = search_results.copy()
    first_search_results_first["created_at_search"] = pd.to_datetime(first_search_results_first["created_at_search"])
    first_search_results_first = first_search_results_first.sort_values("created_at_search").drop_duplicates(subset="user_id", keep="first")
    # Prepare references dictionary: url -> list of tokenized queries
    ref_dict = {}
    for _, row in first_search_results_first.iterrows():
        url = row["article"]
        query = row["query"]
        if pd.notna(query):
            tokens = _tokenize_lower(query)
            if url not in ref_dict:
                ref_dict[url] = []
            ref_dict[url].append(tokens)
    
    bleu_scores= calculate_metrics(selection_dict, ref_dict)
    return bleu_scores

###########################
###### Reformulation ######
###########################

def _reformulation_baseline_selection(first_search_results, repetitions=1):
    """
    Run a baseline simulation with random and popular query selection strategies for query reformulation.

    first_search_results: DataFrame with first search results.
    reformulation_baseline_repetitions: Number of times to repeat the random query generation for averaging results.
    """
    first_search_results = first_search_results.copy()
    logger.info("Running reformulation baseline selection...")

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
            logger.info(f"Running reformulation baseline for mode \"{mode}\"")
            # Join all text from that search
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
            for _ in range(repetitions):
                if words:
                    selection_list = [random.choice(words) for _ in range(next_poisson())]
                else:
                    selection_list = []
                selection_dict[mode][url].append(selection_list)

    return selection_dict

def _reformulation_llm(model, source_articles, first_search_results, prompt, instructions=None, repetitions=1):
    """
    Run query generation using LLM for reformulation.

    model (LazyLLM()): class encapsulating LLM model
    first_search_results: DataFrame with first search results.
    prompt: Prompt template with <DATA> placeholder for article text.
    instructions: Optional instructions for the LLM.
    """
    source_articles = source_articles.copy()
    first_search_results = first_search_results.copy()
    logger.info("Running LLM reformulation query...")

    # Initial Query
    urls = first_search_results["article"]

    # Mode mapping (column, n_results, article_mode)
    mode_column_map = {
        "name_llm_headline": ("name", None, "headline"), # All results
        "snippet_llm_headline": ("snippet", None, "headline"),
        "name_llm_first_para": ("name", None, "first_para"),
        "snippet_llm_first_para": ("snippet", None, "first_para"),
        "name_llm_full_text": ("name", None, "full_text"),
        "snippet_llm_full_text": ("snippet", None, "full_text"),
        "name_llm_headline_1": ("name", 1, "headline"), # First results
        "snippet_llm_headline_1": ("snippet", 1, "headline"),
        "name_llm_first_para_1": ("name", 1, "first_para"),
        "snippet_llm_first_para_1": ("snippet", 1, "first_para"),
        "name_llm_full_text_1": ("name", 1, "full_text"),
        "snippet_llm_full_text_1": ("snippet", 1, "full_text")
    }
    query_dict = {
        mode: {url: [] for url in urls} for mode in mode_column_map.keys()
    }

    # Group by user and search (10 results)
    grouped = first_search_results.groupby(["user_id", "created_at_search"])

    for i in range(repetitions):
        logger.info(f"Reformulation repetition {i+1}/{repetitions}")
        for (user_id, search_time), group in grouped:
            url = group["article"].iloc[0]
            last_query = group["query"].iloc[0]
            
            for mode, (col, n, article_mode) in mode_column_map.items():
                logger.info(f"Running reformulation LLM for mode \"{mode}\"")
                logger.info(f"Using col \"{col}\" n \"{n}\" article mode \"{article_mode}\"")
                article_text = _get_article_text_for_url(source_articles, url, article_mode)  # Extract article text for url in group
                subset = group[col].dropna().astype(str)
                if n:   # All results or N results
                    subset = subset.head(n)
                entries = subset.tolist()
                line = "\n".join([f"[{i+1}] {txt}" for i, txt in enumerate(entries)]) # [1] 1st result\n [2] 2nd result\n...
                if line:
                    # Remove extra spaces and special characters
                    full_prompt = prompt.replace("<PLACEHOLDER_WEB_DATA>", article_text).replace("<PLACEHOLDER_LAST_QUERY>", last_query).replace("<PLACEHOLDER_SERP_DATA>", line)
                    logger.info(f"Running prompt: {full_prompt}")
                    logger.debug(f"Instructions: {instructions}")
                    query = model.run_prompt(prompt=full_prompt, instructions=instructions)[1]
                    logger.info(f"Generated query: {query}")
                else:
                    query = None
                query_dict[mode][url].append(_tokenize_lower(query))    # Query tokenized
    return query_dict

def _calculate_metrics_reformulation(selection_dict, remaining_search_results):
    """
    Calculate BLEU for the selection_dict against the remaining_search_results (all search minus first searches).

    selection_dict: dict with structure {mode: {url: [[token1, token2], [token1, token2, token3], ...]}}.
    remaining_search_results: DataFrame with columns 'article' (url) and 'query' (reference query)
    """
    logger.info("Calculating metrics for reformulation...")
    # Prepare references dictionary: url -> list of tokenized queries
    ref_dict = {}
    for _, row in remaining_search_results.iterrows():
        url = row["article"]
        query = row["query"]
        if pd.notna(query):
            tokens = _tokenize_lower(query)
            if url not in ref_dict:
                ref_dict[url] = []
            ref_dict[url].append(tokens)
    
    bleu_scores = calculate_metrics(selection_dict, ref_dict)
    return bleu_scores

############################
##### Click prediction #####
############################

def _click_baseline(folds, repetitions=1):
    """
    Run a baseline simulation.
    """
    click_models = {
        "PBM": PBM(),
        "UBM": UBM(),
        "DBN": DBN(),
        "DCM": DCM()
    }

    results = {name: {"accuracy": [], "precision": [], "recall": [], "f1": []} 
            for name in click_models.keys()}
    preds = {name: {"y_true": [], "y_pred": []} for name in click_models.keys()}

    for i, fold in enumerate(folds.values()):
        train_sessions = fold["train_sessions"]
        test_sessions = fold["test_sessions"]
        logger.info(f"Fold {i+1}/{len(folds)}: Train sessions: {len(train_sessions)}, Test sessions: {len(test_sessions)}")
        for name, model in click_models.items():
            model.train(train_sessions)

            acc_list, prec_list, rec_list, f1_list = [], [], [], []

            for session in test_sessions:
                probs = model.get_full_click_probs(session)
                y_true = [sr.click for sr in session.web_results]

                # Repeticiones de predicción aleatoria
                for _ in range(repetitions):
                    y_pred = [1 if random.random() < p else 0 for p in probs]
                    acc_list.append(accuracy_score(y_true, y_pred))
                    prec_list.append(precision_score(y_true, y_pred, zero_division=1))
                    rec_list.append(recall_score(y_true, y_pred, zero_division=1))
                    f1_list.append(f1_score(y_true, y_pred, zero_division=1))
                    # Save y_true and y_pred
                    preds[name]["y_true"].append(y_true)
                    preds[name]["y_pred"].append(y_pred)

            results[name]["accuracy"].append(np.mean(acc_list))
            results[name]["precision"].append(np.mean(prec_list))
            results[name]["recall"].append(np.mean(rec_list))
            results[name]["f1"].append(np.mean(f1_list))

    # Mean results and create DataFrame
    summary = []
    for name in click_models.keys():
        summary.append([
            name,
            np.mean(results[name]["accuracy"]),
            np.mean(results[name]["precision"]),
            np.mean(results[name]["recall"]),
            np.mean(results[name]["f1"])
        ])

    metrics_df = pd.DataFrame(summary, columns=["Metric", "Accuracy", "Precision", "Recall", "F1 Score"])
    return metrics_df, preds

def _click_llm(model, search_results, source_articles, folds, prompt, instructions, repetitions, temperature=0.7):
    """
    Run click prediction using LLM.

    Returns:
        metrics_df: DataFrame with averaged metrics for each mode.
        preds: Dictionary with true and predicted labels for each mode.
    """
    search_results = search_results.copy()
    search_results = _prepare_search_results(search_results)

    mode_column_map = _get_mode_column_map("click_agent")

    results = {name: {"accuracy": [], "precision": [], "recall": [], "f1": []} 
            for name in mode_column_map.keys()}

    # Save preds to be used later in stopping
    preds = {name: {"y_true": [], "y_pred": []} for name in mode_column_map.keys()}

    for i, fold in enumerate(folds.values()):
        logger.info(f"Fold {i+1}/{len(folds)}: Test sessions: {len(fold['test_sessions'])}")
        # Seleccionamos ids de los fold de test
        test_session_ids = fold["test_session_ids"]
        test_df = search_results[search_results["session_id"].isin(test_session_ids)]
        for i in range(repetitions):
            logger.info(f"Click prediction repetition {i+1}/{repetitions}")
            for session_id, group in test_df.groupby("session_id"):
                group = group.sort_values("position")
                url = group["article"].iloc[0]
                last_query = group["query"].iloc[0]
                
                for mode, (col, n, article_mode) in mode_column_map.items():
                    logger.info(f"Running click LLM for mode \"{mode}\"")
                    logger.info(f"Using col \"{col}\" n \"{n}\" article mode \"{article_mode}\"")
                    article_text = _get_article_text_for_url(source_articles, url, article_mode)  # Extract article text for url in group
                    subset = group[col].dropna().astype(str)
                    if n:   # All results or N results
                        subset = subset.head(n)
                    entries = subset.tolist()
                    line, n_results = _entries_to_serp_line(entries)
                    if line:
                        full_prompt = prompt.replace("<PLACEHOLDER_WEB_DATA>", article_text).replace("<PLACEHOLDER_LAST_QUERY>", last_query).replace("<PLACEHOLDER_SERP_DATA>", line)
                        logger.info(f"Running prompt: {full_prompt}")
                        logger.debug(f"Instructions: {instructions}")
                        response = model.run_prompt(prompt=full_prompt, instructions=instructions, temperature=temperature)[1]
                        logger.info(f"Response: {response}")
                        try:  # Parse response as list of int
                            y_pred = _parse_response_list(response, n_results)
                        except Exception as e:
                            logger.exception("Error parsing response, setting y_pred to all 0")
                            y_pred = [0]*n_results
                    else:
                        y_pred = [0]*n_results
                    # y_true: los valores reales de click para los n_results resultados
                    y_true = group.sort_values("position")["visited"].head(n_results).tolist()

                    logger.info(f"y_true: {y_true}")
                    logger.info(f"y_pred: {y_pred}")
                    results[mode]["accuracy"].append(accuracy_score(y_true, y_pred))
                    results[mode]["precision"].append(precision_score(y_true, y_pred, average='binary', zero_division=1))
                    results[mode]["recall"].append(recall_score(y_true, y_pred, average='binary', zero_division=1))
                    results[mode]["f1"].append(f1_score(y_true, y_pred, average='binary', zero_division=1))

                    # Save y_true and y_pred
                    preds[mode]["y_true"].append(y_true)
                    preds[mode]["y_pred"].append(y_pred)

    # Promediar resultados y crear DataFrame
    summary = []
    for mode in mode_column_map.keys():
        summary.append([
            mode,
            np.mean(results[mode]["accuracy"]),
            np.mean(results[mode]["precision"]),
            np.mean(results[mode]["recall"]),
            np.mean(results[mode]["f1"])
        ])

    metrics_df = pd.DataFrame(summary, columns=["Mode", "Accuracy", "Precision", "Recall", "F1 Score"])
    return metrics_df, preds

def _click_agent_llm(model, search_results, source_articles, folds, prompt_first, prompt_next=None, instructions=None,
                     stop_prompt=None, stop_instructions=None, repetitions=1, temperature=0.7):
    """
    Click-agent simulation with a full prompt for position 1 (prompt_first)
    and a shorter prompt for positions 2..N (prompt_next). If prompt_next is None
    a sensible short default is constructed.
    - click prompts only check 'CLICK' / 'NO CLICK'.
    - stop_prompt (follow-up) only checks 'STOP' / 'CONTINUE'.
    """
    search_results = search_results.copy()
    search_results = _prepare_search_results(search_results)

    mode_column_map = _get_mode_column_map("click_agent")

    results = {name: {"accuracy": [], "precision": [], "recall": [], "f1": []}
               for name in mode_column_map.keys()}
    preds = {name: {"y_true": [], "y_pred": []} for name in mode_column_map.keys()}

    # Helper to fill placeholders in templates
    def fill_template(template: str, article_text: str, last_query: str, serp_entry: str, clicked_text: str):
        t = (template or "")
        t = t.replace("<PLACEHOLDER_WEB_DATA>", article_text or "")
        t = t.replace("<PLACEHOLDER_LAST_QUERY>", str(last_query) or "")
        t = t.replace("<PLACEHOLDER_SERP_DATA>", serp_entry or "")
        t = t.replace("<PLACEHOLDER_CLICKED_PAGES>", clicked_text or "")
        return t

    for i, fold in enumerate(folds.values()):
        logger.info(f"Fold {i+1}/{len(folds)}: Test sessions: {len(fold['test_sessions'])}")
        test_session_ids = fold["test_session_ids"]
        test_df = search_results[search_results["session_id"].isin(test_session_ids)]

        # Repetitions loop: repetir el proceso N veces y promediar resultados (como en otras funciones)
        for rep in range(repetitions):
            logger.info(f"Click-agent repetition {rep+1}/{repetitions}")
            for session_id, group in test_df.groupby("session_id"):
                group = group.sort_values("position")
                url = group["article"].iloc[0]
                last_query = group["query"].iloc[0]

                for mode, (col, n, article_mode) in mode_column_map.items():
                    article_text = _get_article_text_for_url(source_articles, url, article_mode)
                    subset = group[col].dropna().astype(str)
                    if n:
                        subset = subset.head(n)
                    entries = subset.tolist()
                    n_results = len(entries)

                    y_true = group.sort_values("position")["visited"].head(n_results).tolist()
                    y_pred = [0] * n_results
                    if n_results == 0:
                        continue

                    # reset conversation once per session-mode if available
                    try:
                        model.reset_conversation(instructions=instructions)
                    except Exception:
                        logger.warning("Model.reset_conversation not available or failed; continuing without explicit reset.")

                    # accumulator of clicked pages (per session-mode)
                    clicked_pages_text = ""

                    stop_decision = False

                    # iterate positions 1..N (index 0..n_results-1)
                    for idx in range(n_results):
                        pos = idx + 1
                        serp_entry = f"[{pos}] {entries[idx]}"

                        # choose template: position 1 uses prompt_first, others use prompt_next/default
                        if idx == 0:
                            click_template = prompt_first
                        else:
                            click_template = prompt_next

                        click_prompt_filled = fill_template(click_template, article_text, last_query, serp_entry, clicked_pages_text)

                        logger.info(f"Click prompt (session={session_id} pos={pos} mode={mode}):\n{click_prompt_filled}")
                        try:
                            response = model.run_prompt(prompt=click_prompt_filled, instructions=instructions, temperature=temperature, keep_history=True)[1]
                        except Exception:
                            logger.exception("Model.run_prompt failed for click decision; treating as NO CLICK")
                            response = "NO CLICK"

                        resp = (response or "").strip().upper()
                        logger.info(f"Agent response (session={session_id} pos={pos} mode={mode}): {resp}")

                        # only check CLICK / NO CLICK here
                        click_decision = ("CLICK" in resp) and ("NO CLICK" not in resp)
                        y_pred[idx] = 1 if click_decision else 0

                        if click_decision:
                            # read the clicked page (inject clicked page text into clicked_pages_text)
                            try:
                                clicked_url = group.sort_values("position").iloc[idx]["article"]
                                clicked_text = read_scraped_text_for_url(clicked_url) or ""
                                # append clicked page entry (serp_entry) followed by the scraped text.
                                clicked_pages_text += f"\n{serp_entry}\n{clicked_text}"
                            except Exception:
                                logger.exception("Failed to read clicked page text for session %s pos %s", session_id, pos)

                        # if there's a stop_prompt defined, ask the model whether to STOP/CONTINUE
                        if stop_prompt:
                            stop_prompt_filled = fill_template(stop_prompt, article_text, last_query, serp_entry, clicked_pages_text)
                            logger.info(f"Stop prompt (session={session_id} pos={pos} mode={mode}):\n{stop_prompt_filled}")
                            try:
                                stop_resp = model.run_prompt(prompt=stop_prompt_filled, instructions=stop_instructions, temperature=temperature, keep_history=True)[1]
                            except Exception:
                                logger.exception("Model.run_prompt failed for stop decision; treating as CONTINUE")
                                stop_resp = "CONTINUE"
                            logger.info(f"Agent response (session={session_id} pos={pos} mode={mode}): {stop_resp}")
                            stop_resp_up = (stop_resp or "").strip().upper()
                            # Decide stop if "STOP" present and "CONTINUE" not present
                            if ("STOP" in stop_resp_up) and ("CONTINUE" not in stop_resp_up):
                                stop_decision = True

                        if stop_decision:
                            # If agent decided to stop, we don't consider further positions for this session
                            break

                    # end per-session-mode: compute metrics and append results
                    try:
                        results[mode]["accuracy"].append(accuracy_score(y_true, y_pred))
                        results[mode]["precision"].append(precision_score(y_true, y_pred, average='binary', zero_division=1))
                        results[mode]["recall"].append(recall_score(y_true, y_pred, average='binary', zero_division=1))
                        results[mode]["f1"].append(f1_score(y_true, y_pred, average='binary', zero_division=1))
                    except Exception:
                        logger.exception("Error computing metrics for session %s mode %s", session_id, mode)
                    # Loguear la pareja ground-truth / predicción al terminar la sesión para este mode
                    try:
                        logger.info("Session %s mode %s - y_true: %s - y_pred: %s", session_id, mode, y_true, y_pred)
                    except Exception:
                        logger.exception("Failed logging session preds for session %s mode %s", session_id, mode)
                    
                    preds[mode]["y_true"].append(y_true)
                    preds[mode]["y_pred"].append(y_pred)
    # build DataFrame
    summary = []
    for mode in mode_column_map.keys():
        summary.append([
            mode,
            np.mean(results[mode]["accuracy"]) if results[mode]["accuracy"] else 0,
            np.mean(results[mode]["precision"]) if results[mode]["precision"] else 0,
            np.mean(results[mode]["recall"]) if results[mode]["recall"] else 0,
            np.mean(results[mode]["f1"]) if results[mode]["f1"] else 0
        ])
    metrics_df = pd.DataFrame(summary, columns=["Mode", "Accuracy", "Precision", "Recall", "F1 Score"])
    return metrics_df, preds

def _click_agent_llm_free_choice(model, search_results, source_articles, folds, prompt_first=None, prompt_next=None, instructions=None, stop_prompt=None, stop_instructions=None, repetitions=1, temperature=0.7):
    """
    Free-choice click-agent simulation.

    Differences with `_click_agent_llm`:
      - In each iteration we present ALL remaining results (with their original numbering).
      - The model should respond "CLICK <number>" to indicate which result to click next.
      - After a click, the clicked result is removed from the remaining pool (so it cannot be clicked again).
      - After each click (or if model doesn't click) we ask stop_prompt (if provided) to decide whether to STOP or CONTINUE.
    """
    search_results = search_results.copy()
    search_results = _prepare_search_results(search_results)

    mode_column_map = _get_mode_column_map("click_agent")

    results = {name: {"accuracy": [], "precision": [], "recall": [], "f1": []}
               for name in mode_column_map.keys()}
    preds = {name: {"y_true": [], "y_pred": []} for name in mode_column_map.keys()}

    # Helper to fill placeholders in templates
    def fill_template(template: str, article_text: str, last_query: str, serp_data: str, clicked_text: str):
        t = (template or "")
        t = t.replace("<PLACEHOLDER_WEB_DATA>", article_text or "")
        t = t.replace("<PLACEHOLDER_LAST_QUERY>", str(last_query) or "")
        t = t.replace("<PLACEHOLDER_SERP_DATA>", serp_data or "")
        t = t.replace("<PLACEHOLDER_CLICKED_PAGES>", clicked_text or "")
        return t

    for i, fold in enumerate(folds.values()):
        logger.info(f"Fold {i+1}/{len(folds)}: Test sessions: {len(fold['test_sessions'])}")
        test_session_ids = fold["test_session_ids"]
        test_df = search_results[search_results["session_id"].isin(test_session_ids)]

        for rep in range(repetitions):
            logger.info(f"Free-choice click-agent repetition {rep+1}/{repetitions}")
            for session_id, group in test_df.groupby("session_id"):
                group = group.sort_values("position")
                url = group["article"].iloc[0]
                last_query = group["query"].iloc[0]

                for mode, (col, n, article_mode) in mode_column_map.items():
                    article_text = _get_article_text_for_url(source_articles, url, article_mode)
                    subset = group[col].dropna().astype(str)
                    if n:
                        subset = subset.head(n)
                    # entries: list of (original_pos, text)
                    entries = [(int(group.iloc[idx].position), txt) for idx, txt in enumerate(subset.tolist())]
                    # If positions in group are not sequential 1..N, ensure we map properly:
                    # Build entries from group's position column and text
                    # Above we attempted enumerating but safer to read positions directly:
                    entries = []
                    tmp = subset.tolist()
                    # Build mapping using group's sorted positions
                    sorted_group = group.sort_values("position").head(len(tmp))
                    for idx, (_, row) in enumerate(sorted_group.iterrows()):
                        try:
                            pos = int(row["position"])
                        except Exception:
                            pos = idx + 1
                        txt = str(row.get(col, "")) if col in row.index else tmp[idx]
                        entries.append((pos, txt))

                    # Number of results (original)
                    n_results = len(entries)
                    # y_true is the ground-truth visited vector aligned to original positions 1..n_results
                    # Build y_true as list ordered by original position ascending from the group's top-n results.
                    # Create a mapping from original position -> visited value
                    visited_map = {}
                    for _, row in sorted_group.iterrows():
                        try:
                            p = int(row["position"])
                        except Exception:
                            p = None
                        if p is not None:
                            visited_map[p] = int(row.get("visited", 0))
                    # Now create y_true list ordered by the sorted original positions within the head set
                    ordered_positions = [pos for pos, _ in entries]
                    y_true = [visited_map.get(pos, 0) for pos in ordered_positions]

                    # preds vector aligned to same order (original positions)
                    y_pred = [0] * len(ordered_positions)
                    if n_results == 0:
                        # nothing to do
                        continue

                    # reset conversation once per session-mode if available
                    try:
                        model.reset_conversation(instructions=instructions)
                    except Exception:
                        logger.warning("Model.reset_conversation not available or failed; continuing without explicit reset.")

                    clicked_pages_text = ""
                    stop_decision = False

                    # remaining_entries holds tuples (original_pos, text)
                    remaining_entries = entries.copy()

                    # Loop: repeatedly ask the model for a CLICK among remaining entries until stop_decision or no remaining entries
                    iteration = 0
                    while remaining_entries and not stop_decision:
                        iteration += 1
                        # Build SERP_DATA string presenting remaining entries with their original numbers
                        serp_lines = [f"[{pos}] {txt}" for pos, txt in remaining_entries]
                        serp_data = "\n".join(serp_lines)

                        # Choose which template to use: first iteration uses prompt_first, else prompt_next
                        if iteration == 1:
                            click_template = prompt_first
                        else:
                            click_template = prompt_next

                        click_prompt_filled = fill_template(click_template, article_text, last_query, serp_data, clicked_pages_text)
                        logger.info(f"Free-choice Click prompt (session={session_id} iter={iteration} mode={mode}):\n{click_prompt_filled}")

                        try:
                            response = model.run_prompt(prompt=click_prompt_filled, instructions=instructions, temperature=temperature, keep_history=True)[1]
                        except Exception:
                            logger.exception("Model.run_prompt failed for free-choice click decision; stopping iteration")
                            response = ""

                        resp_text = (response or "").strip().upper()
                        logger.info(f"Agent free-choice response (session={session_id} iter={iteration} mode={mode}): {resp_text}")

                        # parse a number from response; expected format: 'CLICK <number>'
                        clicked_pos = None
                        try:
                            # find all integers; take the first one
                            import re
                            nums = re.findall(r"\d+", resp_text)
                            if nums:
                                clicked_pos = int(nums[0])
                        except Exception:
                            logger.exception("Error parsing number from free-choice response")

                        if clicked_pos is None:
                            logger.info("No valid click position parsed from response; treat as no click this iteration.")
                            # Optionally break or ask stop; we'll query stop_prompt to decide whether to continue
                        else:
                            # find index in remaining_entries with that original pos
                            matched_idx = None
                            for idx, (pos, txt) in enumerate(remaining_entries):
                                if pos == clicked_pos:
                                    matched_idx = idx
                                    break
                            if matched_idx is None:
                                logger.warning("Agent clicked position %s which is not in remaining entries; ignoring this click.", clicked_pos)
                            else:
                                # set prediction for that original position (find its index in ordered_positions)
                                try:
                                    idx_in_order = ordered_positions.index(clicked_pos)
                                    y_pred[idx_in_order] = 1
                                except ValueError:
                                    logger.exception("Clicked position %s not found in ordered positions mapping", clicked_pos)
                                # read clicked page text and append to clicked_pages_text
                                try:
                                    # find url in group with that position
                                    row_clicked = group[group["position"] == clicked_pos]
                                    if row_clicked.shape[0] > 0:
                                        clicked_url = row_clicked.iloc[0]["article"]
                                        clicked_text = read_scraped_text_for_url(clicked_url) or ""
                                    else:
                                        # fallback: try to infer by index in the head subset
                                        # find original index in sorted_group
                                        match_row = sorted_group[sorted_group["position"] == clicked_pos]
                                        if match_row.shape[0] > 0:
                                            clicked_url = match_row.iloc[0]["article"]
                                            clicked_text = read_scraped_text_for_url(clicked_url) or ""
                                        else:
                                            clicked_text = ""
                                    # append clicked page context
                                    serp_entry_repr = f"[{clicked_pos}] {remaining_entries[matched_idx][1]}"
                                    clicked_pages_text += f"\n{serp_entry_repr}\n{clicked_text}"
                                except Exception:
                                    logger.exception("Failed to read clicked page text for session %s pos %s", session_id, clicked_pos)
                                # remove clicked entry from remaining_entries so it can't be clicked again
                                try:
                                    remaining_entries.pop(matched_idx)
                                except Exception:
                                    logger.exception("Failed removing clicked entry from remaining entries")

                        # After the click attempt, consult stop_prompt (if provided)
                        if stop_prompt:
                            # For stop prompt we show the current serp_entry (we can use the last clicked serp_entry or empty)
                            last_serp_entry = serp_lines[0] if serp_lines else ""
                            stop_prompt_filled = fill_template(stop_prompt, article_text, last_query, last_serp_entry, clicked_pages_text)
                            logger.info(f"Stop prompt (session={session_id} iter={iteration} mode={mode}):\n{stop_prompt_filled}")
                            try:
                                stop_resp = model.run_prompt(prompt=stop_prompt_filled, instructions=stop_instructions, temperature=temperature, keep_history=True)[1]
                            except Exception:
                                logger.exception("Model.run_prompt failed for stop decision; treating as CONTINUE")
                                stop_resp = "CONTINUE"
                            logger.info(f"Agent stop response (session={session_id} iter={iteration} mode={mode}): {stop_resp}")
                            stop_resp_up = (stop_resp or "").strip().upper()
                            if ("STOP" in stop_resp_up) and ("CONTINUE" not in stop_resp_up):
                                stop_decision = True

                    # end per-session-mode: compute metrics and append results
                    try:
                        results[mode]["accuracy"].append(accuracy_score(y_true, y_pred))
                        results[mode]["precision"].append(precision_score(y_true, y_pred, average='binary', zero_division=1))
                        results[mode]["recall"].append(recall_score(y_true, y_pred, average='binary', zero_division=1))
                        results[mode]["f1"].append(f1_score(y_true, y_pred, average='binary', zero_division=1))
                    except Exception:
                        logger.exception("Error computing metrics for session %s mode %s", session_id, mode)

                    try:
                        logger.info("Session %s mode %s - y_true: %s - y_pred: %s", session_id, mode, y_true, y_pred)
                    except Exception:
                        logger.exception("Failed logging session preds for session %s mode %s", session_id, mode)

                    preds[mode]["y_true"].append(y_true)
                    preds[mode]["y_pred"].append(y_pred)

    # build DataFrame
    summary = []
    for mode in mode_column_map.keys():
        summary.append([
            mode,
            np.mean(results[mode]["accuracy"]) if results[mode]["accuracy"] else 0,
            np.mean(results[mode]["precision"]) if results[mode]["precision"] else 0,
            np.mean(results[mode]["recall"]) if results[mode]["recall"] else 0,
            np.mean(results[mode]["f1"]) if results[mode]["f1"] else 0
        ])
    metrics_df = pd.DataFrame(summary, columns=["Mode", "Accuracy", "Precision", "Recall", "F1 Score"])
    return metrics_df, preds
    

############################
######### Stopping #########
############################

def _stopping_grid_search(search_results, folds, grid_search=[1,2,5,10]):
    """
    Grid search de stopping que:
      - por fold calcula métricas por threshold en train,
      - selecciona el best_threshold por F1 en ese fold,
      - evalúa ese threshold en el test del fold,
    Devuelve dos DataFrames: metrics_train_df (promedio por threshold en train)
    y metrics_test_df (promedio por threshold evaluado en test cuando fue seleccionado).
    """
    search_results = search_results.copy()
    search_results = _prepare_search_results(search_results)

    # Contenedores para métricas de train (por threshold) y métricas de test cuando ese threshold fue elegido
    train_results = {threshold: {"accuracy": [], "precision": [], "recall": [], "f1": []}
               for threshold in grid_search}
    test_results = {threshold: {"accuracy": [], "precision": [], "recall": [], "f1": []}
                             for threshold in grid_search}

    for i, fold in enumerate(folds.values()):
        logger.info(f"Fold {i+1}/{len(folds)}: Train sessions: {len(fold['train_sessions'])}")
        train_session_ids = fold["train_session_ids"]
        train_df = search_results[search_results["session_id"].isin(train_session_ids)]

        # Acumular vectores por threshold para este fold (train)
        fold_true_by_threshold = {thr: [] for thr in grid_search}
        fold_pred_by_threshold = {thr: [] for thr in grid_search}

        # Recorremos sesiones de train
        for session_id, session in train_df.groupby("session_id"):
            session = session.sort_values("position")
            last_pos = last_click_position(session["visited"].astype(int).tolist())
            if last_pos == 0:
                continue  # No clicks, skip
            for threshold in grid_search:
                # Ahora guardamos el número de la última posición como y_true
                fold_true_by_threshold[threshold].append(last_pos)
                # y_pred es el threshold (vector constante del mismo tamaño)
                fold_pred_by_threshold[threshold].append(threshold)

        # Calcular métricas por threshold para este fold (train) y elegir mejor threshold por F1
        fold_metrics_f1 = {}
        for threshold in grid_search:
            y_t = fold_true_by_threshold[threshold]
            y_p = fold_pred_by_threshold[threshold]
            try:
                acc = accuracy_score(y_t, y_p)
                # multiclass metrics: usar 'micro' para agregación global
                prec = precision_score(y_t, y_p, average='weighted', zero_division=1)
                rec = recall_score(y_t, y_p, average='weighted', zero_division=1)
                f1v = f1_score(y_t, y_p, average='weighted', zero_division=1)
            except Exception:
                logger.exception("Error computing stopping metrics for threshold %s", threshold)
                acc = prec = rec = f1v = 0.0

            train_results[threshold]["accuracy"].append(acc)
            train_results[threshold]["precision"].append(prec)
            train_results[threshold]["recall"].append(rec)
            train_results[threshold]["f1"].append(f1v)

            fold_metrics_f1[threshold] = f1v
            logger.info(f"Threshold {threshold} - fold metrics (train): acc={acc:.4f}, prec={prec:.4f}, rec={rec:.4f}, f1={f1v:.4f}")

        if not fold_metrics_f1:
            logger.info("No train metrics for this fold, skipping selection/evaluation on test for this fold.")
            continue

        # Seleccionar threshold con mejor F1; en empate elegir el umbral más pequeño
        best_threshold_fold = max(fold_metrics_f1.items(), key=lambda x: (x[1], -x[0]))[0]
        logger.info(f"Fold {i+1} - Best threshold on train by F1: {best_threshold_fold}")

        # Evaluar el best_threshold en el conjunto de test del fold
        test_session_ids = fold["test_session_ids"]
        test_df = search_results[search_results["session_id"].isin(test_session_ids)]

        test_true = []
        test_pred = []
        for session_id, session in test_df.groupby("session_id"):
            session = session.sort_values("position")
            last_pos = last_click_position(session["visited"].astype(int).tolist())
            if last_pos == 0:
                continue  # No clicks, skip
            # y_true: último click (posición)
            test_true.append(last_pos)
            # y_pred: el threshold seleccionado (vector constante)
            test_pred.append(best_threshold_fold)

        if len(test_true) > 0:
            try:
                report = classification_report(test_true, test_pred, zero_division=1)
                logger.info(f"Classification report for selected threshold {best_threshold_fold} on test:\n{report}")
                acc_t = accuracy_score(test_true, test_pred)
                prec_t = precision_score(test_true, test_pred, average='weighted', zero_division=1)
                rec_t = recall_score(test_true, test_pred, average='weighted', zero_division=1)
                f1_t = f1_score(test_true, test_pred, average='weighted', zero_division=1)
            except Exception:
                logger.exception("Error computing test metrics for selected threshold %s", best_threshold_fold)
                acc_t = prec_t = rec_t = f1_t = 0.0

            test_results[best_threshold_fold]["accuracy"].append(acc_t)
            test_results[best_threshold_fold]["precision"].append(prec_t)
            test_results[best_threshold_fold]["recall"].append(rec_t)
            test_results[best_threshold_fold]["f1"].append(f1_t)

            logger.info(f"Threshold {best_threshold_fold} - fold metrics (test): acc={acc_t:.4f}, prec={prec_t:.4f}, rec={rec_t:.4f}, f1={f1_t:.4f}")
        else:
            logger.info(f"No test sessions for fold {i+1} to evaluate selected threshold {best_threshold_fold}")

    # Construir DataFrames separados para train y test
    train_summary = []
    for threshold in grid_search:
        train_summary.append([
            threshold,
            np.mean(train_results[threshold]["accuracy"]) if train_results[threshold]["accuracy"] else 0,
            np.mean(train_results[threshold]["precision"]) if train_results[threshold]["precision"] else 0,
            np.mean(train_results[threshold]["recall"]) if train_results[threshold]["recall"] else 0,
            np.mean(train_results[threshold]["f1"]) if train_results[threshold]["f1"] else 0
        ])
    metrics_train_df = pd.DataFrame(train_summary, columns=["Threshold", "Accuracy", "Precision", "Recall", "F1"])

    test_summary = []
    for threshold in grid_search:
        test_summary.append([
            threshold,
            np.mean(test_results[threshold]["accuracy"]) if test_results[threshold]["accuracy"] else 0,
            np.mean(test_results[threshold]["precision"]) if test_results[threshold]["precision"] else 0,
            np.mean(test_results[threshold]["recall"]) if test_results[threshold]["recall"] else 0,
            np.mean(test_results[threshold]["f1"]) if test_results[threshold]["f1"] else 0
        ])
    metrics_test_df = pd.DataFrame(test_summary, columns=["Threshold", "Accuracy", "Precision", "Recall", "F1"])

    return metrics_train_df, metrics_test_df

def _stopping_llm(preds):
    """
    Calculate metrics for stopping based on LLM predictions.
    preds: Dictionary with true and predicted labels for each mode.
    """
    # Log size of preds
    for mode, data in preds.items():
        logger.info(f"Mode {mode} - Number of y_true lists: {len(data.get('y_true', []))} - Number of y_pred lists: {len(data.get('y_pred', []))}")
    modes = preds.keys()

    results = {name: {"accuracy": [], "precision": [], "recall": [], "f1": []} 
            for name in modes}
    
    for mode in modes:
        # preds[mode]["y_true"] and preds[mode]["y_pred"] son listas de listas (cada lista = 0/1 por posición)
        y_trues = preds.get(mode, {}).get("y_true", [])
        y_preds = preds.get(mode, {}).get("y_pred", [])

        from itertools import zip_longest
        # listas aplanadas para cálculo de métricas
        y_true = []
        y_pred = []
        y_true_zeroes = 0
        y_pred_zeroes = 0

        for yt, yp in zip_longest(y_trues, y_preds, fillvalue=[]):
            yt_list = [int(x) for x in yt] if yt else []
            yp_list = [int(x) for x in yp] if yp else []
            # posición del último click según la predicción
            last_pos_true = last_click_position(yt_list)
            if last_pos_true == 0:
                y_true_zeroes += 1
                logger.info(f"No clicks in true labels, skipping this instance.")
                continue  # No clicks, skip
            last_pos_pred = last_click_position(yp_list)
            if last_pos_pred == 0:
                y_pred_zeroes += 1
                logger.info(f"No clicks in predicted labels, skipping this instance.")
                continue  # No clicks, skip
            logger.info(f"Mode {mode} - yt_list: {yt_list} - last_pos_true: {last_pos_true}")
            logger.info(f"Mode {mode} - yp_list: {yp_list} - last_pos_pred: {last_pos_pred}")
            y_true.append(last_pos_true)
            y_pred.append(last_pos_pred)

        logger.info(f"Mode {mode} - y_true len: {len(y_true)} - y_pred len: {len(y_pred)}")
        logger.info(f"y_true zeroes skipped: {y_true_zeroes} - y_pred zeroes skipped: {y_pred_zeroes}")

        report = classification_report(y_true, y_pred, zero_division=1)
        logger.info(f"Classification report for mode {mode}:\n{report}")
        results[mode]["accuracy"].append(accuracy_score(y_true, y_pred))
        results[mode]["precision"].append(precision_score(y_true, y_pred, average='weighted', zero_division=1))
        results[mode]["recall"].append(recall_score(y_true, y_pred, average='weighted', zero_division=1))
        results[mode]["f1"].append(f1_score(y_true, y_pred, average='weighted', zero_division=1))

    # Promediar resultados y crear DataFrame
    summary = []
    for mode in modes:
        summary.append([
            mode,
            np.mean(results[mode]["accuracy"]) if results[mode]["accuracy"] else 0,
            np.mean(results[mode]["precision"]) if results[mode]["precision"] else 0,
            np.mean(results[mode]["recall"]) if results[mode]["recall"] else 0,
            np.mean(results[mode]["f1"]) if results[mode]["f1"] else 0
        ])

    metrics_df = pd.DataFrame(summary, columns=["Mode", "Accuracy", "Precision", "Recall", "F1 Score"])
    return metrics_df

def _stopping_llm_prompt(model, search_results, source_articles, folds, prompt, instructions, repetitions, temperature=0.7):
    """
    Run stopping prediction using LLM.
    """
    search_results = search_results.copy()
    search_results = _prepare_search_results(search_results)

    mode_column_map = _get_mode_column_map()

    results = {name: {"accuracy": [], "precision": [], "recall": [], "f1": []} 
            for name in mode_column_map.keys()}

    for i, fold in enumerate(folds.values()):
        logger.info(f"Fold {i+1}/{len(folds)}: Test sessions: {len(fold['test_sessions'])}")
        test_session_ids = fold["test_session_ids"]
        test_df = search_results[search_results["session_id"].isin(test_session_ids)]

        for rep in range(repetitions):
            logger.info(f"Click prediction repetition {rep+1}/{repetitions}")

            # Acumuladores por modo para esta fold + repetición
            y_true_all = {mode: [] for mode in mode_column_map.keys()}
            y_pred_all = {mode: [] for mode in mode_column_map.keys()}

            for session_id, group in test_df.groupby("session_id"):
                group = group.sort_values("position")
                url = group["article"].iloc[0]
                last_query = group["query"].iloc[0]

                for mode, (col, n, article_mode) in mode_column_map.items():
                    logger.debug(f"Running click LLM for mode \"{mode}\" (session {session_id})")
                    article_text = _get_article_text_for_url(source_articles, url, article_mode)
                    subset = group[col].dropna().astype(str)
                    if n:
                        subset = subset.head(n)
                    entries = subset.tolist()
                    line, n_results = _entries_to_serp_line(entries)

                    if not line:
                        # Si no hay resultados en la SERP, saltar (predicción trivial de no-click)
                        logger.debug("No SERP entries for this mode/session, skipping.")
                        continue

                    full_prompt = prompt.replace("<PLACEHOLDER_WEB_DATA>", article_text).replace("<PLACEHOLDER_LAST_QUERY>", last_query).replace("<PLACEHOLDER_SERP_DATA>", line)
                    logger.info(f"Running prompt: {full_prompt}")
                    logger.debug(f"Instructions: {instructions}")
                    response = model.run_prompt(prompt=full_prompt, instructions=instructions, temperature=temperature)[1]
                    logger.info(f"Response: {response}")

                    # Extraemos lista de clicks reales y calculamos la posición del último click
                    y_true_list = group.sort_values("position")["visited"].head(n_results).tolist()
                    y_true_pos = last_click_position(y_true_list)
                    if y_true_pos == 0:
                        logger.info("No clicks in true labels, skipping this instance.")
                        continue  # No clicks en verdad, saltar

                    # Parsear la respuesta como entero (posición) y validar rango
                    try:
                        y_pred_pos = int(response.strip())
                        if y_pred_pos < 1 or y_pred_pos > n_results:
                            logger.info("Predicted last click position out of bounds, skipping this instance.")
                            continue
                    except Exception:
                        logger.exception("Error parsing response to int, skipping this instance.")
                        continue

                    logger.debug(f"Mode {mode} - y_true_pos: {y_true_pos} - y_pred_pos: {y_pred_pos}")

                    # Acumular para cálculo agregado
                    y_true_all[mode].append(y_true_pos)
                    y_pred_all[mode].append(y_pred_pos)

            # Tras recorrer todas las sesiones para esta fold/repetición, calcular métricas por modo
            for mode in mode_column_map.keys():
                y_t = y_true_all.get(mode, [])
                y_p = y_pred_all.get(mode, [])
                logger.info(f"Mode {mode} - accumulated y_true len: {len(y_t)} - y_pred len: {len(y_p)}")
                if not y_t:
                    logger.info(f"No valid instances collected for mode {mode} in fold {i+1} rep {rep+1}, skipping metrics.")
                    continue

                try:
                    report = classification_report(y_t, y_p, zero_division=1)
                    logger.info(f"Classification report for mode {mode} (fold {i+1} rep {rep+1}):\n{report}")
                    acc = accuracy_score(y_t, y_p)
                    prec = precision_score(y_t, y_p, average='weighted', zero_division=1)
                    rec = recall_score(y_t, y_p, average='weighted', zero_division=1)
                    f1v = f1_score(y_t, y_p, average='weighted', zero_division=1)
                except Exception:
                    logger.exception("Error computing stopping metrics for mode %s", mode)
                    acc = prec = rec = f1v = 0.0

                results[mode]["accuracy"].append(acc)
                results[mode]["precision"].append(prec)
                results[mode]["recall"].append(rec)
                results[mode]["f1"].append(f1v)

    # Promediar resultados y crear DataFrame (si no hay valores usar 0)
    summary = []
    for mode in mode_column_map.keys():
        summary.append([
            mode,
            np.mean(results[mode]["accuracy"]) if results[mode]["accuracy"] else 0,
            np.mean(results[mode]["precision"]) if results[mode]["precision"] else 0,
            np.mean(results[mode]["recall"]) if results[mode]["recall"] else 0,
            np.mean(results[mode]["f1"]) if results[mode]["f1"] else 0
        ])

    metrics_df = pd.DataFrame(summary, columns=["Mode", "Accuracy", "Precision", "Recall", "F1 Score"])
    return metrics_df

class SimLLM:
    """
    Clase que representa el pipeline de la simulación con LLM. Se utilizará para cargar los datos
    una única vez y ejecutar los diferentes métodos de simulación (baseline, LLM, clicks, etc.) según se requiera.

    Atributos:
        source_articles (pd.DataFrame): DataFrame con los artículos fuente.
        search_results (pd.DataFrame): DataFrame con los resultados de búsqueda de los usuarios.
        model (LazyLLM): Instancia del modelo de lenguaje.
        condition_list (list of str): Lista de condiciones a procesar.
        search_results_processed (dict): Diccionario con los resultados de búsqueda procesados por condición.
        run_dict (dict): Diccionario para almacenar la configuración y resultados de las funciones ejecutadas.
    """

    def __init__(self, llm_model_name="qwen3", condition_list=['read_all', 'multiple_queries', 'own_words', 'read_1st', 'no_boost'], save_queries=False, number_folds=10, enable_notifications=False):
        """
        Inicializa la clase SimLLM cargando los datos y configurando los atributos necesarios.

        Args:
            llm_model_name (str): Nombre del modelo de lenguaje a utilizar. Por defecto 'gpt'. Modelos disponibles: gpt, qwen3
            condition_list (list of str): Lista de condiciones a procesar. Por defecto todas las disponibles.
            save_queries (bool): Si es True, guarda las queries generadas en los resultados. Por defecto False.
        """
        logger.info("Loading data...")
        self.source_articles, self.search_results = load_dataset()
        # When using source articles first_para and full_text, also include headline
        self.source_articles = _augment_source_with_headline(self.source_articles)
        try:
            self.source_articles.to_csv("./data_aux/source_articles.csv", index=False)
            self.search_results.to_csv("./data_aux/search_results.csv", index=False)
        except Exception:
            logger.exception("CSV saving failed")
        logger.info(f"Initializing LLM model: {llm_model_name}...")
        self.model = LazyLLM(llm_model_name)
        self.condition_list = condition_list
        self.search_results_processed = {}
        self.search_session_folds = {}
        self.number_folds = number_folds
        self.enable_notifications = enable_notifications
        for condition in self.condition_list:
            # Process search results for each condition
            self.search_results_processed[condition] = _process_search_data(self.search_results, condition)
            # Create folds of search sessions for each condition
            self.search_session_folds[condition] = _create_search_session_folds(self.search_results_processed[condition], number_folds=self.number_folds)
            try:
                self.search_results_processed[condition].to_csv(f"./data_aux/search_results_processed_{condition}.csv", index=False)
            except Exception:
                logger.exception("CSV saving failed")
        self.save_queries = save_queries
        self.run_dict = {}

    def run_initial_query_baseline(self, repetitions=0):
        if repetitions <= 0:
            logger.info("Initial query baseline repetitions must be > 0, skipping...")
        else:
            logger.info(f"Running initial query baseline with {repetitions} repetitions...")
            aux_dict = {"config": {"function": "initial_query_baseline", "repetitions": repetitions}, "metrics":{}}
            for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
                logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
                try:
                    search_results = self.search_results_processed[condition]
                    selection_dict = _initial_query_baseline_selection(self.source_articles, repetitions)
                    if self.save_queries:
                        aux_dict["queries"] = selection_dict
                    bleu_scores = _calculate_metrics_initial_query(selection_dict, search_results)
                    aux_dict["metrics"][condition] = {
                        "BLEU": bleu_scores
                    }
                except Exception:
                    logger.exception("Initial Query Baseline run failed")
            # Save to main dict with timestamp as key
            self.run_dict[get_timestamp()] = aux_dict

    def run_initial_query(self, prompt=None, instructions=None, repetitions=1):
        if prompt is None:
            logger.info("Initial query prompt is None, skipping...")
        else:
            if repetitions > 0:
                if self.enable_notifications:
                    notify_start_process("Initial Query-LLM")
                logger.info(f"Running initial query LLM with {repetitions} repetitions...")
                logger.info(f"Using prompt: {prompt}")
                logger.info(f"Using instructions: {instructions}")
                aux_dict = {"config": {"function": "initial_query_LLM", "repetitions": repetitions, "prompt": prompt, "instructions": instructions}, "metrics":{}}
                for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
                    logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
                    try:
                        search_results = self.search_results_processed[condition]
                        query_dict = _initial_query_llm(self.model, self.source_articles, prompt=prompt, instructions=instructions, repetitions=repetitions)
                        if self.save_queries:
                            aux_dict["queries"] = query_dict
                        bleu_scores = _calculate_metrics_initial_query(query_dict, search_results)
                        aux_dict["metrics"][condition] = {
                            "BLEU": bleu_scores
                        }
                    except Exception:
                        logger.exception("Initial Query LLM run failed")
                # Save to main dict with timestamp as key
                self.run_dict[get_timestamp()] = aux_dict
                if self.enable_notifications:
                    notify_end_process("Initial Query-LLM", extra_info=aux_dict["metrics"])
            else:
                logger.info("Initial query LLM repetitions must be > 0, skipping...")

    def run_reformulation_baseline(self, repetitions=0):
        if repetitions <= 0:
            logger.info("Reformulation query baseline repetitions must be > 0, skipping...")
        else:
            logger.info(f"Running reformulation baseline with {repetitions} repetitions...")
            aux_dict = {"config": {"function": "reformulation_baseline", "repetitions": repetitions}, "metrics":{}}
            for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
                logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
                try:
                    search_results = self.search_results_processed[condition]
                    # First searches
                    first_search_results = search_results[search_results['search_number'] == 0]
                    # Second searches
                    second_search_results = search_results[search_results['search_number'] == 1]
                    selection_dict = _reformulation_baseline_selection(first_search_results, repetitions)
                    if self.save_queries:
                        aux_dict["queries"] = selection_dict
                    bleu_scores = _calculate_metrics_reformulation(selection_dict, second_search_results)
                    aux_dict["metrics"][condition] = {
                        "BLEU": bleu_scores
                    }
                except Exception:
                    logger.exception("Reformulation Baseline run failed")
            # Save to main dict with timestamp as key
            self.run_dict[get_timestamp()] = aux_dict

    def run_reformulation(self, prompt=None, instructions=None, repetitions=1):
        if prompt is None:
            logger.info("Reformulation query prompt is None, skipping...")
        else:
            if repetitions > 0:
                if self.enable_notifications:
                    notify_start_process("Reformulation-LLM")
                logger.info(f"Running reformulation LLM with {repetitions} repetitions...")
                logger.info(f"Using prompt: {prompt}")
                logger.info(f"Using instructions: {instructions}")
                aux_dict = {"config": {"function": "reformulation_LLM", "repetitions": repetitions, "prompt": prompt, "instructions": instructions}, "metrics":{}}
                for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
                    logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
                    try:
                        search_results = self.search_results_processed[condition]
                        # First searches
                        first_search_results = search_results[search_results['search_number'] == 0]
                        # Second searches
                        second_search_results = search_results[search_results['search_number'] == 1]
                        query_dict = _reformulation_llm(self.model, self.source_articles, first_search_results, prompt=prompt, instructions=instructions, repetitions=repetitions)
                        if self.save_queries:
                            aux_dict["queries"] = query_dict
                        bleu_scores = _calculate_metrics_reformulation(query_dict, second_search_results)
                        aux_dict["metrics"][condition] = {
                            "BLEU": bleu_scores
                        }
                    except Exception:
                        logger.exception("Reformulation query LLM run failed")
                # Save to main dict with timestamp as key
                self.run_dict[get_timestamp()] = aux_dict
                if self.enable_notifications:
                    notify_end_process("Reformulation-LLM", extra_info=aux_dict["metrics"])
            else:
                logger.info("Reformulation query LLM repetitions must be > 0, skipping...")
            
    def run_click_baseline(self, repetitions=1):
        logger.info(f"Running click baseline...")
        aux_dict = {"config": {"function": "click_baseline", "repetitions": repetitions, "number_folds": self.number_folds}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                folds = self.search_session_folds[condition]
                metrics_df, preds = _click_baseline(folds, repetitions)
                logger.info(metrics_df)
                metrics_dict = {row["Metric"]: {k: v for k, v in row.items() if k != "Metric"} for row in metrics_df.to_dict(orient="records")}
                aux_dict["metrics"][condition] = metrics_dict
                # Compute click distributions and add to metrics
                try:
                    click_distributions = compute_click_distributions(preds)
                    # Save click distributions outside of "metrics" under a dedicated key
                    aux_dict.setdefault("click_distributions", {})[condition] = click_distributions
                except Exception:
                    logger.exception("Failed computing click distributions from preds")
                try:
                # Use clicking preds to run stopping strategy
                    self.run_stopping(preds, condition)
                except Exception:
                    logger.exception("Stopping LLM run failed")
            except Exception:
                logger.exception("Click Baseline run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict

    def run_click(self, prompt=None, instructions=None, repetitions=1, temperature=0.7):
        logger.info(f"Running click LLM...")
        if self.enable_notifications:
            notify_start_process("Click-llm")
        logger.info(f"Repetitions: {repetitions}, Temperature: {temperature}")
        aux_dict = {"config": {"function": "click_llm", "repetitions": repetitions, "temperature": temperature, "prompt": prompt, "instructions": instructions, "number_folds": self.number_folds}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                folds = self.search_session_folds[condition]
                metrics_df, preds = _click_llm(self.model, search_results=search_results, source_articles=self.source_articles, folds=folds, prompt=prompt, instructions=instructions, repetitions=repetitions, temperature=temperature)
                logger.info(metrics_df)
                metrics_dict = {row["Mode"]: {k: v for k, v in row.items() if k != "Mode"} for row in metrics_df.to_dict(orient="records")}
                aux_dict["metrics"][condition] = metrics_dict
                # Compute click distributions and add to metrics
                try:
                    click_distributions = compute_click_distributions(preds)
                    # Save click distributions outside of "metrics" under a dedicated key
                    aux_dict.setdefault("click_distributions", {})[condition] = click_distributions
                except Exception:
                    logger.exception("Failed computing click distributions from preds")
                try:
                # Use clicking preds to run stopping strategy
                    self.run_stopping(preds, condition)
                except Exception:
                    logger.exception("Stopping LLM run failed")
            except Exception:
                logger.exception("Click LLM run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict
        if self.enable_notifications:
            notify_end_process("Click-llm", extra_info=aux_dict["metrics"])

    def run_click_agent(self, prompt_first=None, prompt_next=None, instructions=None, stop_prompt=None, stop_instructions=None, repetitions=1, temperature=0.7):
        """
        Run interactive click LLM with prompt. This will simulate how a user would interactively click. Asking the LLM to decide which click to
        make based on the presented results. Then the website data will be injected into the context for the next step. The LLM will then
        decide the next click based on the new context until the it decides to stop (inferring here the stopping point).
        This method will work at session level (so, calculate the clicks and the stopping point for a given search and user).
        """
        logger.info(f"Running interactive click LLM...")
        if self.enable_notifications:
            notify_start_process("Click-agent")
        logger.info(f"Temperature: {temperature}")
        aux_dict = {"config": {"function": "click_agent_llm", "temperature": temperature, "prompt_first": prompt_first, "prompt_next": prompt_next, "instructions": instructions, "repetitions": repetitions, "number_folds": self.number_folds}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                folds = self.search_session_folds[condition]
                metrics_df, preds = _click_agent_llm(self.model,
                                        search_results=search_results,
                                        source_articles=self.source_articles,
                                        folds=folds,
                                        prompt_first=prompt_first,
                                        prompt_next=prompt_next,
                                        instructions=instructions,
                                        stop_prompt=stop_prompt,
                                        stop_instructions=stop_instructions,
                                        repetitions=repetitions,
                                        temperature=temperature)
                logger.info(metrics_df)
                metrics_dict = {row["Mode"]: {k: v for k, v in row.items() if k != "Mode"} for row in metrics_df.to_dict(orient="records")}
                aux_dict["metrics"][condition] = metrics_dict
                # Compute click distributions and add to metrics
                try:
                    click_distributions = compute_click_distributions(preds)
                    # Save click distributions outside of "metrics" under a dedicated key
                    aux_dict.setdefault("click_distributions", {})[condition] = click_distributions
                except Exception:
                    logger.exception("Failed computing click distributions from preds")

                try:
                # Use clicking preds to run stopping strategy
                    self.run_stopping(preds, condition)
                except Exception:
                    logger.exception("Stopping LLM run failed")
            except Exception:
                logger.exception("Agent Click LLM run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict
        if self.enable_notifications:
            notify_end_process("Click-agent", extra_info=aux_dict["metrics"])

    def run_click_agent_free(self, prompt_first=None, prompt_next=None, instructions=None, stop_prompt=None, stop_instructions=None, repetitions=1, temperature=0.7):
        """
        Run interactive click LLM with prompt. This will simulate how a user would interactively click. Asking the LLM to decide which click to
        make based on the presented results. Then the website data will be injected into the context for the next step. The LLM will then
        decide the next click based on the new context until the it decides to stop (inferring here the stopping point).
        This method will work at session level (so, calculate the clicks and the stopping point for a given search and user).
        """
        logger.info(f"Running interactive click LLM...")
        if self.enable_notifications:
            notify_start_process("Click-agent-free")
        logger.info(f"Temperature: {temperature}")
        aux_dict = {"config": {"function": "click_agent_llm", "temperature": temperature, "prompt_first": prompt_first, "prompt_next": prompt_next, 
                               "instructions": instructions, "stop_prompt": stop_prompt, "stop_instructions": stop_instructions,
                                 "repetitions": repetitions, "number_folds": self.number_folds}, "metrics":{}}
        aux_dict["preds"] = {}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                folds = self.search_session_folds[condition]
                metrics_df, preds = _click_agent_llm_free_choice(self.model,
                                        search_results=search_results,
                                        source_articles=self.source_articles,
                                        folds=folds,
                                        prompt_first=prompt_first,
                                        prompt_next=prompt_next,
                                        instructions=instructions,
                                        stop_prompt=stop_prompt,
                                        stop_instructions=stop_instructions,
                                        repetitions=repetitions,
                                        temperature=temperature)
                logger.info(metrics_df)
                metrics_dict = {row["Mode"]: {k: v for k, v in row.items() if k != "Mode"} for row in metrics_df.to_dict(orient="records")}
                aux_dict["metrics"][condition] = metrics_dict
                # Compute click distributions and add to metrics
                try:
                    click_distributions = compute_click_distributions(preds)
                    # Save click distributions outside of "metrics" under a dedicated key
                    aux_dict.setdefault("click_distributions", {})[condition] = click_distributions
                except Exception:
                    logger.exception("Failed computing click distributions from preds")

                try:
                # Use clicking preds to run stopping strategy
                    self.run_stopping(preds, condition)
                except Exception:
                    logger.exception("Stopping LLM run failed")
            except Exception:
                logger.exception("Agent Click LLM run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict
        if self.enable_notifications:
            notify_end_process("Click-agent-free", extra_info=aux_dict["metrics"])

    def run_stopping_baseline(self, grid_search=[1,2,5,10]):
        logger.info(f"Running stopping grid search...")
        aux_dict = {"config": {"function": "stopping_grid_search", "grid_search": grid_search, "number_folds": self.number_folds}, "metrics":{}, "metrics_train":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                folds = self.search_session_folds[condition]
                metrics_train_df, metrics_test_df = _stopping_grid_search(search_results, folds, grid_search)
                logger.info(metrics_train_df)
                logger.info(metrics_test_df)
                train_metrics_dict = {row["Threshold"]: {k: v for k, v in row.items() if k != "Threshold"} for row in metrics_train_df.to_dict(orient="records")}
                test_metrics_dict = {row["Threshold"]: {k: v for k, v in row.items() if k != "Threshold"} for row in metrics_test_df.to_dict(orient="records")}
                aux_dict["metrics_train"][condition] = train_metrics_dict
                aux_dict["metrics"][condition] = test_metrics_dict
            except Exception:
                logger.exception("Stopping grid search run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict

    def run_stopping(self, preds, condition):
        """
        Run stopping LLM based on clicking predictions.
        """
        logger.info(f"Running stopping LLM for condition: {condition}...")
        aux_dict = {"config": {"function": "stopping_llm", "number_folds": self.number_folds}, "metrics":{}}
        try:
            metrics_df = _stopping_llm(preds)
            logger.info(metrics_df)
            metrics_dict = {row["Mode"]: {k: v for k, v in row.items() if k != "Mode"} for row in metrics_df.to_dict(orient="records")}
            aux_dict["metrics"][condition] = metrics_dict
        except Exception:
            logger.exception("Stopping LLM run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict

    def run_stopping_prompt(self, prompt, instructions, repetitions=1, temperature=0.7):
        """
        Run stopping LLM with prompt.
        """
        logger.info(f"Running stopping prompt LLM...")
        logger.info(f"Repetitions: {repetitions}, Temperature: {temperature}")
        aux_dict = {"config": {"function": "stopping_prompt", "repetitions": repetitions, "temperature": temperature, "prompt": prompt, "instructions": instructions, "number_folds": self.number_folds}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                folds = self.search_session_folds[condition]
                metrics_df = _stopping_llm_prompt(self.model, search_results=search_results, source_articles=self.source_articles, folds=folds, prompt=prompt, instructions=instructions, repetitions=repetitions, temperature=temperature)
                logger.info(metrics_df)
                metrics_dict = {row["Mode"]: {k: v for k, v in row.items() if k != "Mode"} for row in metrics_df.to_dict(orient="records")}
                aux_dict["metrics"][condition] = metrics_dict
            except Exception:
                logger.exception("Stopping prompt LLM run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict

    def save_results(self, output_file="./data_out/simllm_results.json", metrics_csv=False):
        try:
            # Compute mean for every run and mode
            for timestamp, content in self.run_dict.items():
                if "metrics" in content:
                    self.run_dict[timestamp]["metrics"] = add_means(content["metrics"])
                if "metrics_train" in content:
                    self.run_dict[timestamp]["metrics_train"] = add_means(content["metrics_train"])
        except Exception:
            logger.exception("Mean computation failed")
        try:
            with open(output_file, "w") as f:
                json.dump(self.run_dict, f, indent=4, ensure_ascii=False)
        except Exception:
            logger.exception("JSON saving failed")
        if metrics_csv:
            try:
                save_results_csv(self.run_dict)
            except Exception:
                logger.exception("CSV saving failed")
    
    def save_click_distribution_plots(self, timestamp=None, condition=None, mode=None, kind='line', output_dir='./data_out', prefix='click_dist', dpi=150, overwrite=False):
        """
        Save click distribution plots (y_true / y_pred probabilities per position) to disk (output_dir).
        If timestamp is None use the last run in self.run_dict. If condition is None try to pick the first condition
        that contains click_distributions. If mode is None save all modes found.

        Returns:
            list of saved file paths.
        """
        import os
        import matplotlib
        matplotlib.use('Agg')  # headless backend
        import matplotlib.pyplot as plt
        import numpy as np

        if not self.run_dict:
            logger.error("No run_dict available, nothing to plot.")
            return []

        # pick run
        try:
            if timestamp is None:
                timestamp_key = list(self.run_dict.keys())[-1]
            else:
                timestamp_key = timestamp
            run_content = self.run_dict[timestamp_key]
        except Exception:
            logger.exception("Timestamp not found in run_dict")
            return []

        # locate click_distributions
        click_distributions = None
        # click distributions are now stored under a top-level key "click_distributions"
        if "click_distributions" in run_content:
            if condition is not None:
                click_distributions = run_content.get("click_distributions", {}).get(condition)
            else:
                # pick first condition available
                for cond, val in run_content.get("click_distributions", {}).items():
                    click_distributions = val
                    condition = cond
                    break

        if not click_distributions:
            logger.error("No click_distributions found for timestamp %s and condition %s", timestamp_key, condition)
            return []

        # decide modes to plot
        modes = [mode] if mode else list(click_distributions.keys())

        # create output directory
        os.makedirs(output_dir, exist_ok=True)

        # sanitize timestamp for filenames
        ts_safe = timestamp_key.replace(" ", "_").replace(":", "-").replace(".", "-")

        saved_files = []
        for m in modes:
            data = click_distributions.get(m)
            if not data:
                logger.warning("Mode %s not found in click_distributions, skipping.", m)
                continue

            true_prob = data.get("true_prob", []) or []
            pred_prob = data.get("pred_prob", []) or []
            true_counts = data.get("true_counts", []) or []
            pred_counts = data.get("pred_counts", []) or []

            max_len = max(len(true_prob), len(pred_prob), len(true_counts), len(pred_counts), 1)
            positions = np.arange(1, max_len + 1)

            def _pad(arr):
                return np.array(list(arr) + [0] * (max_len - len(arr)))

            tp = _pad(true_prob)
            pp = _pad(pred_prob)
            tc = _pad(true_counts)
            pc = _pad(pred_counts)

            plt.figure(figsize=(8, 4))
            if kind == 'bar':
                width = 0.35
                plt.bar(positions - width/2, tp, width=width, label='P(click) true', alpha=0.8)
                plt.bar(positions + width/2, pp, width=width, label='P(click) pred', alpha=0.6)
                plt.ylabel("Probability of click")
            else:
                plt.plot(positions, tp, marker='o', label='P(click) true')
                plt.plot(positions, pp, marker='x', label='P(click) pred')
                plt.ylabel("Probability of click")

            plt.xlabel("Result position")
            plt.title(f"Click distribution - mode: {m}")
            plt.xticks(positions)
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()

            fname = f"{prefix}_{ts_safe}_{condition}_{m}.png"
            out_path = os.path.join(output_dir, fname)

            if os.path.exists(out_path) and not overwrite:
                logger.info("File exists and overwrite=False, skipping: %s", out_path)
                saved_files.append(out_path)
                plt.close()
                continue

            try:
                plt.savefig(out_path, dpi=dpi)
                logger.info("Saved click distribution plot to %s", out_path)
                saved_files.append(out_path)
            except Exception:
                logger.exception("Failed saving plot to %s", out_path)
            finally:
                plt.close()

        return saved_files