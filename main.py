import logging
import json

from src.sim import load_dataset, initial_query_baseline_selection, calculate_metrics_queries

# Config logging from file
def setup_logging(config_file="./logging_config.json"):
    with open(config_file, "r") as f:
        config = json.load(f)
    logging.config.dictConfig(config)
setup_logging()
logger = logging.getLogger(__name__)

if __name__=="__main__":
    logger.info("Loading Data...")
    # Load data
    source_articles, search_results, page_visit, first_search_results = load_dataset()
    logger.info(source_articles.head())
    # Run selection strategies for initial query
    selection_dict = initial_query_baseline_selection(source_articles, 10)
    logger.info(selection_dict)
    with open("./data_out/selection.json", "w") as f:
        json.dump(selection_dict, f, indent=4)
    calculate_metrics_queries(selection_dict, first_search_results)
    # Run model-based strategies for initial query