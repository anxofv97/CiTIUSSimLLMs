import logging
import json

from src.sim import initial_query_llm, load_dataset, initial_query_baseline_selection, calculate_metrics_queries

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
    """# Run selection strategies for initial query
    selection_dict = initial_query_baseline_selection(source_articles, 10)
    logger.info(selection_dict)
    with open("./data_out/initial_query_baseline.json", "w") as f:
        json.dump(selection_dict, f, indent=4)
    calculate_metrics_queries(selection_dict, first_search_results)"""
    # Run model-based strategies for initial query
    prompt = "Eres una persona que está interesada en verificar la información leída en una página web. Tu tarea es escribir la consulta textual que realizarías en un motor de búsqueda para verificar esa información. Ten en cuenta que, en promedio, las consultas de usuario para verificar este tipo de información tienen 7.75 palabras. La información de la web que quieres verificar es la siguiente: <DATA>"
    instructions = "No utilices tu conocimiento interno sobre esta temática, asume que no conoces nada sobre el tema. Solo escribe la consulta textual que escribirías. Responde en inglés."
    query_dict = initial_query_llm(source_articles, prompt=prompt, instructions=instructions)
    with open("./data_out/initial_query_llm.json", "w") as f:
        json.dump(query_dict, f, indent=4)
    calculate_metrics_queries(query_dict, first_search_results, file_name="./data_out/initial_query_llm_results.json")