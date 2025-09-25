#!/usr/bin/env python3
import re
import pandas as pd
import logging
import logging.config
import json
import random
import nltk


from .aux import remove_stopwords, remove_duplicates, next_poisson, calculate_metrics, add_means, save_results_csv
from .llm import LazyLLM

logger = logging.getLogger(__name__)


def _load_dataset(DATA_DIR="./user_study_data/"):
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

def _process_data(data, condition_filtering="no_boost"):
    """
    Processes search results to return first and second search results by user.
        
    Args:
        first_search_results (pd.DataFrame): First search results for each user
        second_search_results (pd.DataFrame): Second search results for each user
        first_search_results_first (pd.DataFrame): Only one row per search (unique queries). Used to calculate metrics for initial queries.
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
    
    # First searches
    first_search_results = search_results[search_results['search_number'] == 0]
    
    # Second searches
    second_search_results = search_results[search_results['search_number'] == 1]

    # Get only one row of the first search results (list of initial queries)
    first_search_results_first = search_results.copy()
    first_search_results_first["created_at_search"] = pd.to_datetime(first_search_results_first["created_at_search"])
    first_search_results_first = first_search_results_first.sort_values("created_at_search").drop_duplicates(subset="user_id", keep="first")
    return first_search_results, second_search_results, first_search_results_first

def _initial_query_baseline_selection(source_articles_orig, initial_query_baseline_repetitions=1):
    """
    Run a baseline simulation with random and popular query selection strategies for initial query.

    initial_query_baseline_repetitions: Number of times to repeat the random query generation for averaging results.
    """
    source_articles = source_articles_orig.copy()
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
    for _ in range(initial_query_baseline_repetitions):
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

def _initial_query_llm(model, source_articles_orig, prompt, instructions=None):
    """
    Run query generation using LLM for initial query.

    model (LazyLLM()): class encapsulating LLM model
    source_articles: DataFrame with source articles.
    prompt: Prompt template with <DATA> placeholder for article text.
    instructions: Optional instructions for the LLM.
    """
    source_articles = source_articles_orig.copy()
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

def _calculate_metrics_initial_query(selection_dict, first_search_results):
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
        if pd.notna(query):
            tokens = nltk.word_tokenize(str(query).lower())
            if url not in ref_dict:
                ref_dict[url] = []
            ref_dict[url].append(tokens)
    
    bleu_scores= calculate_metrics(selection_dict, ref_dict)
    return bleu_scores

def _reformulation_baseline_selection(first_search_results_orig, reformulation_baseline_repetitions=1):
    """
    Run a baseline simulation with random and popular query selection strategies for query reformulation.

    first_search_results: DataFrame with first search results.
    reformulation_baseline_repetitions: Number of times to repeat the random query generation for averaging results.
    """
    first_search_results = first_search_results_orig.copy()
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
            for _ in range(reformulation_baseline_repetitions):
                if words:
                    selection_list = [random.choice(words) for _ in range(next_poisson())]
                else:
                    selection_list = []
                selection_dict[mode][url].append(selection_list)

    return selection_dict

def _reformulation_llm(model, source_articles_orig, first_search_results_orig, prompt, instructions=None):
    """
    Run query generation using LLM for reformulation.

    model (LazyLLM()): class encapsulating LLM model
    first_search_results: DataFrame with first search results.
    prompt: Prompt template with <DATA> placeholder for article text.
    instructions: Optional instructions for the LLM.
    """
    source_articles = source_articles_orig.copy()
    first_search_results = first_search_results_orig.copy()
    logger.info("Running LLM reformulation query...")
    # Also include name for snippet
    first_search_results["snippet"] = first_search_results["name"] + '\n' + first_search_results["snippet"]
    # Include headline for both first_para and full_text
    source_articles["full_text"] = source_articles["headline"] + '\n' + source_articles["full_text"]
    source_articles["first_para"] = source_articles["headline"] + '\n' + source_articles["first_para"]

    # Initial Query
    urls = first_search_results["article"]

    # Mapping de modo → (columna, n_resultados)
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

    for (user_id, search_time), group in grouped:
        url = group["article"].iloc[0]
        last_query = group["query"].iloc[0]
        
        for mode, (col, n, article_mode) in mode_column_map.items():
            logger.info(f"Running reformulation LLM for mode \"{mode}\"")
            logger.info(f"Using col \"{col}\" n \"{n}\"article mode \"{article_mode}\"")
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
        if pd.notna(query):
            tokens = nltk.word_tokenize(str(query).lower())
            if url not in ref_dict:
                ref_dict[url] = []
            ref_dict[url].append(tokens)
    
    bleu_scores = calculate_metrics(selection_dict, ref_dict)
    return bleu_scores

##### PUBLIC FUNCTIONS #####
def run_llm(initial_query_prompt=None, initial_query_instructions=None, 
                   reformulation_prompt=None, reformulation_instructions=None, 
                   condition_filtering="no_boost", output_file="./data_out/llm.json", llm_model_name="gpt", save_queries=False):
    """
    Execute LLM for initial query and reformulation.

    This function configures and executes a set of simulations where initial queries
    and reformulations are generated under different conditions. The results are
    saved to a JSON output file.

    Args:
        initial_query_prompt (str): Base prompt for the initial query. Unused if None.
        initial_query_instructions (str): Additional instructions to guide 
            the generation of the initial query. Defaults to None.
        reformulation_prompt (str): Base prompt for the reformulation.
        reformulation_instructions (str): Additional instructions to guide 
            the generation of the reformulation. Defaults to None.
        condition_filtering (str or list[str]): Method for condition filtering. Defaults to "no_boost".
            Will compute for each individual condition and return the mean if list provided.
            Available conditions: 'read_all', 'multiple_queries', 'own_words', 'read_1st', 'no_boost'
        output_file (str): Path to the file where the simulation results will 
            be saved in JSON format. Defaults to "./data_out/results.json".
        llm_model_name (str, optional): Name of the language model to use. Default 'gpt'.
        save_queries (bool): Whether to save the generated queries to a dedicated CSV. Defaults to False.
    """
    # Results dict to be saved to disk
    results = {
        "config": {
            "condition_filtering": condition_filtering,
            "llm_model_name": llm_model_name,
            "initial_query_prompt": initial_query_prompt,
            "initial_query_instructions": initial_query_instructions,
            "reformulation_query": reformulation_prompt,
            "reformulation_instructions": reformulation_instructions
        },
        "results":{
            "initial_query": {},
            "reformulation": {}
        }
    }
    # If prompt is provided, initialize model
    if initial_query_prompt is not None or reformulation_prompt is not None:
        model = LazyLLM(llm_model_name)
    else:
        model = None
    logger.info("Loading Data...")
    source_articles, search_results = _load_dataset()
    logger.info(source_articles.head())
    try:
        source_articles.to_csv("./data_aux/source_articles.csv", index=False)
        search_results.to_csv("./data_aux/search_results.csv", index=False)
    except:
        logger.exception("CSV saving failed")
    
    # If str, to list
    if isinstance(condition_filtering, str):
        condition_list = [condition_filtering]
    else:
        condition_list = condition_filtering
    
    for i, condition in enumerate(condition_list):    # Run pipeline for each condition requested
        logger.info(f"[{i+1}/{len(condition_list)}] Running condition: {condition}")
        # Preform results dictionary
        results["results"]["initial_query"][condition] = {"baseline":{}, "llm":{}}
        results["results"]["reformulation"][condition] = {"baseline":{}, "llm":{}}

        first_search_results, second_search_results, first_search_results_first = _process_data(search_results, condition)
        try:
            first_search_results.to_csv("./data_aux/first_search_results_"+condition+".csv", index=False)
        except:
            logger.exception("CSV saving failed")
        ###### INITIAL QUERY ######
        # Run model-based strategies for initial query
        try:
            if initial_query_prompt is not None:
                query_dict = _initial_query_llm(model, source_articles, prompt=initial_query_prompt, instructions=initial_query_instructions)
                bleu_scores = _calculate_metrics_initial_query(query_dict, first_search_results_first)
                results["results"]["initial_query"][condition]["llm"]["metrics"] = {
                    "BLEU": bleu_scores
                }
        except Exception:
            logger.exception("Initial Query LLM run failed")
        ###### QUERY REFORMULATION ######
        # Run model-based strategies for reformulation
        try:
            if reformulation_prompt is not None:
                query_dict = _reformulation_llm(model, source_articles, first_search_results, prompt=reformulation_prompt, instructions=reformulation_instructions)
                bleu_scores = _calculate_metrics_reformulation(query_dict, second_search_results)
                results["results"]["reformulation"][condition]["llm"]["metrics"] = {
                    "BLEU": bleu_scores
                }
        except Exception:
            logger.exception("Reformulation LLM run failed")

    try:
        # Compute mean of every mode
        for part in ["initial_query", "reformulation"]:
            results["results"][part] = add_means(results["results"][part])
    except Exception:
        logger.exception("Mean computation failed")
    try:
        # Save all results to a single JSON file including the mean
        with open(output_file, "w") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
    except Exception:
        logger.exception("JSON saving failed")
    # Create tables and save CSVs
    save_results_csv(results, output_file)

def run_baseline(initial_query_baseline_repetitions=0, reformulation_baseline_repetitions=0, reformulation_prompt=None, reformulation_instructions=None, 
                   condition_filtering="no_boost", output_file="./data_out/baseline.json", save_queries=False):
    """
    'read_all', 'multiple_queries', 'own_words', 'read_1st', 'no_boost'

    Execute baselines for initial query and reformulation.

    Args:
        initial_query_baseline_repetitions (int): Number of baseline repetitions
            for the initial query. Unused if 0.
        reformulation_baseline_repetitions (int): Number of baseline repetitions 
            for the reformulation. Unused if 0.
        condition_filtering (str or list[str]): Method for condition filtering. Defaults to "no_boost".
            Will compute for each individual condition and return the mean if list provided.
            Available conditions: 'read_all', 'multiple_queries', 'own_words', 'read_1st', 'no_boost'
        output_file (str): Path to the file where the simulation results will 
            be saved in JSON format. Defaults to "./data_out/results.json".
        save_queries (bool): Whether to save the generated queries to a dedicated CSV. Defaults to False.
    """
    # Results dict to be saved to disk
    results = {
        "config": {
            "initial_query_baseline_repetitions": initial_query_baseline_repetitions,
            "reformulation_baseline_repetitions": reformulation_baseline_repetitions,
            "condition_filtering": condition_filtering,
            "reformulation_query": reformulation_prompt,
            "reformulation_instructions": reformulation_instructions
        },
        "results":{
            "initial_query": {},
            "reformulation": {}
        }
    }
    if save_queries:
        output_queries = {"initial_query": {}, "reformulation": {}}
    logger.info("Loading Data...")
    source_articles, search_results = _load_dataset()
    logger.info(source_articles.head())
    try:
        source_articles.to_csv("./data_aux/source_articles.csv", index=False)
        search_results.to_csv("./data_aux/search_results.csv", index=False)
    except:
        logger.exception("CSV saving failed")
    # If str, to list
    if isinstance(condition_filtering, str):
        condition_list = [condition_filtering]
    else:
        condition_list = condition_filtering
    
    for i, condition in enumerate(condition_list):    # Run pipeline for each condition requested
        logger.info(f"[{i+1}/{len(condition_list)}] Running condition: {condition}")
        # Preform results dictionary
        results["results"]["initial_query"][condition] = {"baseline":{}, "llm":{}}
        results["results"]["reformulation"][condition] = {"baseline":{}, "llm":{}}

        first_search_results, second_search_results, first_search_results_first = _process_data(search_results, condition)
        first_search_results.to_csv("./data_aux/first_search_results_"+condition+".csv", index=False)
        ###### INITIAL QUERY ######
        # Run selection strategies for initial query
        try:
            if initial_query_baseline_repetitions:
                selection_dict = _initial_query_baseline_selection(source_articles, initial_query_baseline_repetitions)
                if save_queries:
                    output_queries["initial_query"][condition] = selection_dict
                bleu_scores = _calculate_metrics_initial_query(selection_dict, first_search_results_first)
                results["results"]["initial_query"][condition]["baseline"]["metrics"] = {
                    "BLEU": bleu_scores
                }
        except Exception:
            logger.exception("Initial Query Baseline run failed")
        ###### QUERY REFORMULATION ######
        # Run baseline strategies for reformulation
        try:
            if reformulation_baseline_repetitions:
                selection_dict = _reformulation_baseline_selection(first_search_results, reformulation_baseline_repetitions)
                if save_queries:
                    output_queries["reformulation"][condition] = selection_dict
                bleu_scores = _calculate_metrics_reformulation(selection_dict, second_search_results)
                results["results"]["reformulation"][condition]["baseline"]["metrics"] = {
                    "BLEU": bleu_scores
                }
        except Exception:
            logger.exception("Reformulation Baseline run failed")
    
    try:
        # Compute mean of every mode
        for part in ["initial_query", "reformulation"]:
            results["results"][part] = add_means(results["results"][part])
    except Exception:
        logger.exception("Mean computation failed")
    try:
        # Save all results to a single JSON file including the mean
        with open(output_file, "w") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
    except Exception:
        logger.exception("JSON saving failed")
    # Create tables and save CSVs
    save_results_csv(results, output_file)
    # Save queries to specific JSON file
    if save_queries:
        try:
            with open(output_file.replace(".json", "_output_queries.json"), "w") as f:
                json.dump(output_queries, f, indent=4, ensure_ascii=False)
        except Exception:
            logger.exception("JSON saving failed")