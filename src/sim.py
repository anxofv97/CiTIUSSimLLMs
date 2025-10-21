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

from pyparsing import line
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve
from pyclick.click_models.PBM import PBM
from pyclick.click_models.UBM import UBM
from pyclick.click_models.DBN import DBN
from pyclick.click_models.DCM import DCM
from pyclick.search_session import SearchResult, SearchSession

from .aux import remove_stopwords, remove_duplicates, next_poisson, calculate_metrics, add_means, save_results_csv
from .llm import LazyLLM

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

    #demographic = pd.read_csv(DATA_DIR+"Demographic.csv")
    #post_eval = pd.read_csv(DATA_DIR+"PostEvaluate.csv")

    # Merge users with search_results on user_id
    search_results = search_results.merge(users, left_on="user_id", right_on="_id", suffixes=("_search", "_user"))
    
    # Merge PageVisit.csv with SearchResults.csv
    page_visit = page_visit[["url", "user_id", "created_at"]].rename(columns={"created_at": "visited_at"})
    search_results = search_results.merge(page_visit, on=["url", "user_id"], how="left")

    # Create bool visited or not
    search_results["visited"] = search_results["visited_at"].notna()
    
    return source_articles, search_results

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

def _create_search_session_folds(search_results):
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
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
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
    # Include headline for both first_para and full_text
    source_articles["first_para"] = source_articles["headline"] + ' ' + source_articles["first_para"]
    source_articles["full_text"] = source_articles["headline"] + ' ' + source_articles["full_text"]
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
            logger.info(f"Running initial query baseline for mode \"{mode}\"")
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
    # Include headline for both first_para and full_text
    source_articles["first_para"] = source_articles["headline"] + '\n' + source_articles["first_para"]
    source_articles["full_text"] = source_articles["headline"] + '\n' + source_articles["full_text"]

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
                query_dict[mode][url].append(nltk.word_tokenize(str(query).lower()))    # Query tokenized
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
            tokens = nltk.word_tokenize(str(query).lower())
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
    # Also include name for snippet
    first_search_results["snippet"] = first_search_results["name"] + '\n' + first_search_results["snippet"]
    # Include headline for both first_para and full_text
    source_articles["full_text"] = source_articles["headline"] + '\n' + source_articles["full_text"]
    source_articles["first_para"] = source_articles["headline"] + '\n' + source_articles["first_para"]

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
        "snippet_llm_full_text_1": ("snippet", 1, "full_text"),
        "name_llm_headline_3": ("name", 3, "headline"), # 3 results
        "snippet_llm_headline_3": ("snippet", 3, "headline"),
        "name_llm_first_para_3": ("name", 3, "first_para"),
        "snippet_llm_first_para_3": ("snippet", 3, "first_para"),
        "name_llm_full_text_3": ("name", 3, "full_text"),
        "snippet_llm_full_text_3": ("snippet", 3, "full_text")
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
                article_text = source_articles.loc[source_articles["url"] == url, article_mode].iloc[0]  # Extract article text for url in group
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
                query_dict[mode][url].append(nltk.word_tokenize(str(query).lower()))    # Query tokenized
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
            tokens = nltk.word_tokenize(str(query).lower())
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
    return metrics_df

def _click_llm(model, search_results, source_articles, folds, prompt, instructions, repetitions, temperature=0.7):
    search_results = search_results.copy()
    search_results['visited'] = search_results['visited'].astype(int)
    # Create session identifier using user_id + created_at_search
    search_results["session_id"] = search_results["user_id"].astype(str) + "_" + search_results["created_at_search"].astype(str)

    mode_column_map = {
        "name_llm_headline": ("name", None, "headline"), # All results
        "snippet_llm_headline": ("snippet", None, "headline"),
        "name_llm_first_para": ("name", None, "first_para"),
        "snippet_llm_first_para": ("snippet", None, "first_para"),
        "name_llm_full_text": ("name", None, "full_text"),
        "snippet_llm_full_text": ("snippet", None, "full_text"),
    }

    results = {name: {"accuracy": [], "precision": [], "recall": [], "f1": []} 
            for name in mode_column_map.keys()}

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
                    article_text = source_articles.loc[source_articles["url"] == url, article_mode].iloc[0]  # Extract article text for url in group
                    subset = group[col].dropna().astype(str)
                    if n:   # All results or N results
                        subset = subset.head(n)
                    entries = subset.tolist()
                    line = "\n".join([f"[{i+1}] {txt}" for i, txt in enumerate(entries)]) # [1] 1st result\n [2] 2nd result\n...
                    n_results = len(entries)    # Fix to avoid crash when less than 10 results
                    if line:
                        full_prompt = prompt.replace("<PLACEHOLDER_WEB_DATA>", article_text).replace("<PLACEHOLDER_LAST_QUERY>", last_query).replace("<PLACEHOLDER_SERP_DATA>", line)
                        logger.info(f"Running prompt: {full_prompt}")
                        logger.debug(f"Instructions: {instructions}")
                        response = model.run_prompt(prompt=full_prompt, instructions=instructions, temperature=temperature)[1]
                        logger.info(f"Response: {response}")
                        try:  # Parse response as list of int
                            response = [int(x) for x in response.strip("[]").replace(" ", "").split(",")]   # Str to list of int
                            # Make sure y_pred only contains 0 and 1. If not, set all to 0
                            if any(x not in [0, 1] for x in response):
                                raise ValueError("Response contains values other than 0 and 1")

                            y_pred = response[:n_results] + [0]*(n_results - len(response[:n_results])) # Make sure predicted has n_results length
                        except Exception as e:
                            logger.exception("Error parsing response, setting y_pred to all 0")
                            y_pred = [0]*n_results
                    else:
                        y_pred = [0]*n_results
                    # y_true: los valores reales de click para los n_results resultados
                    y_true = group.sort_values("position")["visited"].head(n_results).tolist()

                    logger.info(f"y_true: {group.sort_values('position')['visited'].head(n_results).tolist()}")
                    logger.info(f"y_pred: {y_pred}")
                    results[mode]["accuracy"].append(accuracy_score(y_true, y_pred))
                    results[mode]["precision"].append(precision_score(y_true, y_pred, average='binary', zero_division=1))
                    results[mode]["recall"].append(recall_score(y_true, y_pred, average='binary', zero_division=1))
                    results[mode]["f1"].append(f1_score(y_true, y_pred, average='binary', zero_division=1))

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
    return metrics_df

############################
######### Stopping #########
############################

def _stopping_grid_search_full(search_results, grid_search=[1,2,5,10]):
    """
    Run a grid search over different stopping thresholds.

    search_results: DataFrame with search results including 'position' and 'visited' columns.
    grid_search: List of thresholds to evaluate.
    """
    search_results = search_results.copy()
    search_results['visited'] = search_results['visited'].astype(int)
    search_results["created_at_search"] = pd.to_datetime(search_results["created_at_search"])

    results = {threshold: {"accuracy": [], "precision": [], "recall": [], "f1": []} 
            for threshold in grid_search}

    # Iterate over users instead of sessions (to accumulate clicks across searches)
    for user_id, user_group in search_results.groupby("user_id"):
        # Order by search time and position within each search
        user_group = user_group.sort_values(["created_at_search", "position"])
        y_true = user_group["visited"].tolist()
        
        for threshold in grid_search:
            y_pred = []
            clicks = 0
            for _, row in user_group.iterrows():
                if clicks >= threshold:
                    # Once the threshold is reached for this user, all subsequent predictions are 0
                    y_pred.append(0)
                else:
                    # Before reaching the threshold, we predict according to the real value (simulating stopping only when a click has been made)
                    if row["visited"] == 1:
                        clicks += 1
                    y_pred.append(row["visited"])
            logger.info(f"User {user_id} - Threshold {threshold}: y_true: {y_true}, y_pred: {y_pred}")
            # Calcular métricas para este usuario y threshold
            results[threshold]["accuracy"].append(accuracy_score(y_true, y_pred))
            results[threshold]["precision"].append(precision_score(y_true, y_pred, average='binary', zero_division=1))
            results[threshold]["recall"].append(recall_score(y_true, y_pred, average='binary', zero_division=1))
            results[threshold]["f1"].append(f1_score(y_true, y_pred, average='binary', zero_division=1))

    # Mean results and create DataFrame
    summary = []
    for threshold in grid_search:
        summary.append([
            threshold,
            np.mean(results[threshold]["accuracy"]),
            np.mean(results[threshold]["precision"]),
            np.mean(results[threshold]["recall"]),
            np.mean(results[threshold]["f1"])
        ])

    metrics_df = pd.DataFrame(summary, columns=["Threshold", "Accuracy", "Precision", "Recall", "F1 Score"])
    return metrics_df

def _stopping_grid_search(search_results, grid_search=[1,2,5,10]):
    """
    A version of stopping that applies the threshold per search (session).
    For each search (grouped by user_id and created_at_search), it counts clicks up to the threshold, and once it is reached, it marks subsequent results within that search as 0.
    The counter resets for the next search by the same user.
    """
    search_results = search_results.copy()
    search_results['visited'] = search_results['visited'].astype(int)
    search_results["created_at_search"] = pd.to_datetime(search_results["created_at_search"])

    results = {threshold: {"accuracy": [], "precision": [], "recall": [], "f1": []}
               for threshold in grid_search}

    # Iterate over users and, within each user, over searches identified by session_id
    for user_id, user_group in search_results.groupby("user_id"):
        user_group = user_group.sort_values(["created_at_search", "position"])
        user_group = user_group.copy()
        user_group["session_id"] = user_group["user_id"].astype(str) + "_" + user_group["created_at_search"].astype(str)

        # Concatenated list of true values for all user searches (ordered)
        y_true = user_group["visited"].tolist()

        # Get searches (session_id) as ordered lists by position
        searches = [g.sort_values("position") for _, g in user_group.groupby("session_id", sort=True)]

        for threshold in grid_search:
            y_pred = []
            # Iterate over each search separately and reset clicks at the start of each search
            for search in searches:
                clicks = 0
                for _, row in search.iterrows():
                    if clicks >= threshold:
                        y_pred.append(0)
                    else:
                        if int(row["visited"]) == 1:
                            clicks += 1
                        y_pred.append(int(row["visited"]))
            logger.info(f"User {user_id} - Threshold {threshold}: y_true: {y_true}, y_pred: {y_pred}")
            results[threshold]["accuracy"].append(accuracy_score(y_true, y_pred))
            results[threshold]["precision"].append(precision_score(y_true, y_pred, average='binary', zero_division=1))
            results[threshold]["recall"].append(recall_score(y_true, y_pred, average='binary', zero_division=1))
            results[threshold]["f1"].append(f1_score(y_true, y_pred, average='binary', zero_division=1))

    # Mean results and create DataFrame
    summary = []
    for threshold in grid_search:
        summary.append([
            threshold,
            np.mean(results[threshold]["accuracy"]),
            np.mean(results[threshold]["precision"]),
            np.mean(results[threshold]["recall"]),
            np.mean(results[threshold]["f1"])
        ])

    metrics_df = pd.DataFrame(summary, columns=["Threshold", "Accuracy", "Precision", "Recall", "F1 Score"])
    return metrics_df

def _stopping_llm(search_results, source_articles, model, prompt, instructions=None, repetitions=1, temperature=0.7):
    """
    LLM-based stopping prediction (sin folds).

    Para cada sesión (user_id + created_at_search) se construye el prompt (última query + líneas SERP),
    se pregunta al LLM por una posición de parada (entero). Se generan y_pred poniendo a 0 todos los
    clicks después de la posición indicada. Se calcula accuracy/precision/recall/f1 por sesión y se
    promedian por repetición y sesión.
    """
    search_results = search_results.copy()
    source_articles = source_articles.copy()
    logger.info("Running LLM stopping (per-search)...")
    # Prepare text fields
    search_results["snippet"] = search_results["name"] + '\n' + search_results["snippet"]
    source_articles["full_text"] = source_articles["headline"] + '\n' + source_articles["full_text"]
    source_articles["first_para"] = source_articles["headline"] + '\n' + source_articles["first_para"]

    mode_column_map = {
        "name_llm_headline": ("name", None, "headline"), # All results
        "snippet_llm_headline": ("snippet", None, "headline"),
        "name_llm_first_para": ("name", None, "first_para"),
        "snippet_llm_first_para": ("snippet", None, "first_para"),
        "name_llm_full_text": ("name", None, "full_text"),
        "snippet_llm_full_text": ("snippet", None, "full_text")
    }

    results = {mode: {"accuracy": [], "precision": [], "recall": [], "f1": []}
               for mode in mode_column_map.keys()}

    # Ensure types and session id
    search_results['visited'] = search_results['visited'].astype(int)
    search_results["created_at_search"] = pd.to_datetime(search_results["created_at_search"])
    search_results["session_id"] = search_results["user_id"].astype(str) + "_" + search_results["created_at_search"].astype(str)

    # Iterate over users and then over sessions (searches)
    for user_id, user_group in search_results.groupby("user_id"):
        try:
            user_group = user_group.sort_values(["created_at_search", "position"])
        except Exception:
            logger.exception("Error sorting user group, skipping user")
            continue

        # Get searches (session_id) as ordered lists by position
        searches = [g.sort_values("position") for _, g in user_group.groupby("session_id", sort=True)]

        # For each search (session) run the LLM repetitions and record metrics
        for search in searches:
            try:
                y_true = search["visited"].astype(int).tolist()
                url = search["article"].iloc[0] if "article" in search.columns else search.get("url", "").iloc[0]
                last_query = search["query"].iloc[0] if "query" in search.columns else ""
            except Exception:
                logger.exception("Error preparing search/session, skipping")
                continue

            for mode, (col, n, article_mode) in mode_column_map.items():
                try:
                    article_row = source_articles.loc[source_articles["url"] == url]

                    article_text = article_row.iloc[0][article_mode]
                    subset = search[col].dropna().astype(str)
                    if n:
                        subset = subset.head(n)
                    entries = subset.tolist()
                    line = "\n".join([f"[{i+1}] {txt}" for i, txt in enumerate(entries)])

                    # Call LLM repetitions times
                    for _ in range(repetitions):
                        full_prompt = prompt.replace("<PLACEHOLDER_WEB_DATA>", article_text) \
                                            .replace("<PLACEHOLDER_LAST_QUERY>", str(last_query)) \
                                            .replace("<PLACEHOLDER_SERP_DATA>", line)
                        logger.debug(f"Full prompt (user {user_id}, session {search['session_id'].iloc[0]}, mode {mode}): {full_prompt}")
                        try:
                            response = model.run_prompt(prompt=full_prompt, instructions=instructions, temperature=temperature)[1]
                            logger.debug(f"LLM response: {response}")
                            resp_str = str(response).strip()
                            # try direct int first, else extract first integer found
                            try:
                                k = int(resp_str)
                            except Exception:
                                import re
                                m = re.search(r'(-?\d+)', resp_str)
                                if m:
                                    k = int(m.group(1))
                                else:
                                    raise ValueError("No integer found in response")
                        except Exception:
                            logger.exception(f"Error parsing response \"{response}\", setting k=0")
                            k = 0

                        # normalize k
                        if k < 0:
                            k = 0
                        if k > len(y_true):
                            k = len(y_true)

                        # Build y_pred: LLM predicts number of clicks k
                        # If the total true clicks <= k, keep y_true
                        # Otherwise keep only the first k clicks in y_true
                        total_clicks = sum(int(v) for v in y_true)
                        if total_clicks <= k:
                            y_pred = [int(v) for v in y_true]
                        else:
                            clicks_seen = 0
                            y_pred = []
                            for v in y_true:
                                if int(v) == 1:
                                    if clicks_seen < k:
                                        y_pred.append(1)
                                        clicks_seen += 1
                                    else:
                                        y_pred.append(0)
                                else:
                                    y_pred.append(0)
                        logger.info(f"Session k: {k} y_true: {y_true}, y_pred: {y_pred}")
                        results[mode]["accuracy"].append(accuracy_score(y_true, y_pred))
                        results[mode]["precision"].append(precision_score(y_true, y_pred, average='binary', zero_division=1))
                        results[mode]["recall"].append(recall_score(y_true, y_pred, average='binary', zero_division=1))
                        results[mode]["f1"].append(f1_score(y_true, y_pred, average='binary', zero_division=1))

                except Exception:
                    logger.exception(f"Stopping LLM failed for user {user_id}, session {search['session_id'].iloc[0] if 'session_id' in search else 'unknown'}, mode {mode}")
                    # in case of failure, record neutral/default metrics (all zeros prediction)
                    for _ in range(repetitions):
                        y_pred = [0] * len(y_true)
                        results[mode]["accuracy"].append(accuracy_score(y_true, y_pred))
                        results[mode]["precision"].append(precision_score(y_true, y_pred, average='binary', zero_division=1))
                        results[mode]["recall"].append(recall_score(y_true, y_pred, average='binary', zero_division=1))
                        results[mode]["f1"].append(f1_score(y_true, y_pred, average='binary', zero_division=1))

    # Mean results and create DataFrame
    summary = []
    for mode in mode_column_map.keys():
        summary.append([
            mode,
            np.mean(results[mode]["accuracy"]) if results[mode]["accuracy"] else 0.0,
            np.mean(results[mode]["precision"]) if results[mode]["precision"] else 0.0,
            np.mean(results[mode]["recall"]) if results[mode]["recall"] else 0.0,
            np.mean(results[mode]["f1"]) if results[mode]["f1"] else 0.0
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

    def __init__(self, llm_model_name="qwen3", condition_list=['read_all', 'multiple_queries', 'own_words', 'read_1st', 'no_boost'], save_queries=False):
        """
        Inicializa la clase SimLLM cargando los datos y configurando los atributos necesarios.

        Args:
            llm_model_name (str): Nombre del modelo de lenguaje a utilizar. Por defecto 'gpt'. Modelos disponibles: gpt, qwen3
            condition_list (list of str): Lista de condiciones a procesar. Por defecto todas las disponibles.
            save_queries (bool): Si es True, guarda las queries generadas en los resultados. Por defecto False.
        """
        logger.info("Loading data...")
        self.source_articles, self.search_results = load_dataset()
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
        for condition in self.condition_list:
            # Process search results for each condition
            self.search_results_processed[condition] = _process_search_data(self.search_results, condition)
            # Create folds of search sessions for each condition
            self.search_session_folds[condition] = _create_search_session_folds(self.search_results_processed[condition])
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
            else:
                logger.info("Reformulation query LLM repetitions must be > 0, skipping...")
            

    def run_click_baseline(self, repetitions=1):
        logger.info(f"Running click baseline...")
        aux_dict = {"config": {"function": "click_baseline", "repetitions": repetitions}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                folds = self.search_session_folds[condition]
                metrics_df = _click_baseline(folds, repetitions)
                logger.info(metrics_df)
                metrics_dict = {row["Metric"]: {k: v for k, v in row.items() if k != "Metric"} for row in metrics_df.to_dict(orient="records")}
                aux_dict["metrics"][condition] = metrics_dict
            except Exception:
                logger.exception("Click Baseline run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict

    def run_click(self, prompt=None, instructions=None, repetitions=1, temperature=0.7):
        logger.info(f"Running click LLM...")
        aux_dict = {"config": {"function": "click_llm", "repetitions": repetitions, "temperature": temperature, "prompt": prompt, "instructions": instructions}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                folds = self.search_session_folds[condition]
                metrics_df = _click_llm(self.model, search_results=search_results, source_articles=self.source_articles, folds=folds, prompt=prompt, instructions=instructions, repetitions=repetitions, temperature=temperature)
                logger.info(metrics_df)
                metrics_dict = {row["Mode"]: {k: v for k, v in row.items() if k != "Mode"} for row in metrics_df.to_dict(orient="records")}
                aux_dict["metrics"][condition] = metrics_dict
            except Exception:
                logger.exception("Click LLM run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict

    def run_stopping_grid_search_full(self, grid_search=[1,2,5,10]):
        logger.info(f"Running stopping grid search full...")
        aux_dict = {"config": {"function": "stopping_grid_search_full", "grid_search": grid_search}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                metrics_df = _stopping_grid_search_full(search_results, grid_search)
                logger.info(metrics_df)
                metrics_dict = {row["Threshold"]: {k: v for k, v in row.items() if k != "Threshold"} for row in metrics_df.to_dict(orient="records")}
                logger.info(metrics_dict)
                aux_dict["metrics"][condition] = metrics_dict

            except Exception:
                logger.exception("Stopping grid search run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict
    
    def run_stopping_grid_search(self, grid_search=[1,2,5,10]):
        logger.info(f"Running stopping grid search...")
        aux_dict = {"config": {"function": "stopping_grid_search", "grid_search": grid_search}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                metrics_df = _stopping_grid_search(search_results, grid_search)
                logger.info(metrics_df)
                metrics_dict = {row["Threshold"]: {k: v for k, v in row.items() if k != "Threshold"} for row in metrics_df.to_dict(orient="records")}
                logger.info(metrics_dict)
                aux_dict["metrics"][condition] = metrics_dict

            except Exception:
                logger.exception("Stopping grid search run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict

    def run_stopping(self, prompt=None, instructions=None, repetitions=1, temperature=0.7):
        logger.info(f"Running stopping LLM...")
        aux_dict = {"config": {"function": "stopping_llm", "prompt": prompt, "instructions": instructions, "repetitions": repetitions, "temperature": temperature}, "metrics":{}}
        for i, condition in enumerate(self.condition_list):    # Run pipeline for each condition requested
            logger.info(f"[{i+1}/{len(self.condition_list)}] Running condition: {condition}")
            try:
                # Select search results and sessions for condition
                search_results = self.search_results_processed[condition]
                # pass model to function
                metrics_df = _stopping_llm(search_results, self.source_articles, self.model, prompt, instructions, repetitions, temperature)
                logger.info(metrics_df)
                metrics_dict = {row["Mode"]: {k: v for k, v in row.items() if k != "Mode"} for row in metrics_df.to_dict(orient="records")}
                aux_dict["metrics"][condition] = metrics_dict

            except Exception:
                logger.exception("Stopping LLM run failed")
        # Save to main dict with timestamp as key
        self.run_dict[get_timestamp()] = aux_dict

    def save_results(self, output_file="./data_out/simllm_results.json", metrics_csv=False):
        try:
            # Compute mean for every run and mode
            for timestamp, content in self.run_dict.items():
                if "metrics" in content:
                    self.run_dict[timestamp]["metrics"] = add_means(content["metrics"])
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