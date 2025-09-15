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
    run_simulation(
        1, initial_query_prompt=prompt, initial_query_instructions=instructions, 
        output_file="./data_out/results.json", reformulation_query="Test", reformulation_instructions="Test"
    )