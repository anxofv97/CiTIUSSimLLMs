import logging
import json

from src.sim import run_simulation

# Config logging from file
def setup_logging(config_file="./logging_config.json"):
    with open(config_file, "r") as f:
        config = json.load(f)
    logging.config.dictConfig(config)
setup_logging()
logger = logging.getLogger(__name__)

if __name__=="__main__":
    prompt = "Eres una persona que está interesada en verificar la información leída en una página web. Tu tarea es escribir la consulta textual que realizarías en un motor de búsqueda para verificar esa información. Ten en cuenta que, en promedio, las consultas de usuario para verificar este tipo de información tienen 7.75 palabras. La información de la web que quieres verificar es la siguiente: <DATA>"
    instructions = "No utilices tu conocimiento interno sobre esta temática, asume que no conoces nada sobre el tema. Solo escribe la consulta textual que escribirías. Responde en inglés."
    reformulation_prompt = "Eres una persona que está interesada en verificar la información leída en una página web. Ya has realizado una búsqueda que ha sido la siguiente \"<LAST_QUERY>\". Tu tarea es reescribir una nueva consulta textual que realizarías en un motor de búsqueda para verificar esa información. Ten en cuenta que, en promedio, las consultas de usuario para verificar este tipo de información tienen 7.75 palabras. La búsqueda anterior ha obtenido los siguientes resultados: <DATA>"
    reformulation_instructions = "No utilices tu conocimiento interno sobre esta temática, asume que no conoces nada sobre el tema. Solo escribe la consulta textual que escribirías. Responde en inglés."
    
    # Baselines No-boost
    run_simulation(
        initial_query_baseline_repetitions=10000, initial_query_prompt=None, initial_query_instructions=None,
        reformulation_baseline_repetitions=10000, reformulation_prompt=None, reformulation_instructions=None,
        output_file="./data_out/baselines_no_boost.json", condition_filtering='no_boost', save_queries=False
    )
    # Baselines FULL
    run_simulation(
        initial_query_baseline_repetitions=10000, initial_query_prompt=None, initial_query_instructions=None,
        reformulation_baseline_repetitions=10000, reformulation_prompt=None, reformulation_instructions=None,
        output_file="./data_out/baselines.json", condition_filtering=['read_all', 'multiple_queries', 'own_words', 'read_1st', 'no_boost'],
        save_queries=False
    )
    