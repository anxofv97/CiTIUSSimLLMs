import logging
import json
import os

from src.sim import SimLLM

# Config logging from file
def setup_logging(config_file="./logging_config.json"):
    with open(config_file, "r") as f:
        config = json.load(f)
    logging.config.dictConfig(config)
setup_logging()
logger = logging.getLogger(__name__)

if __name__=="__main__":
    # Create output folders
    for folder in ["./data_out", "./data_aux", "./logs"]:
        if not os.path.exists(folder):
            os.mkdir(folder)

    prompt = "Eres una persona que está interesada en verificar la información leída en una página web. La información de la web que quieres verificar figura debajo en la sección WEB_DATA. Tu tarea es escribir la consulta textual que realizarías en un motor de búsqueda para verificar esa información. Ten en cuenta que, en promedio, las consultas de usuario para verificar este tipo de información tienen 7.75 palabras.\n<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>"
    instructions = "No utilices tu conocimiento interno sobre esta temática, asume que no conoces nada sobre el tema. Solo escribe la consulta textual que escribirías. Responde en inglés."
    reformulation_prompt = "Eres una persona que está interesada en verificar la información leída en una página web. La información de la web que quieres verificar figura debajo en la sección WEB_DATA. Ya has realizado la búsqueda que figura en la sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que figuran en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto la información de la web a verificar como los resultados obtenidos en la búsqueda anterior, escribir una nueva consulta textual que realizarías en un motor de búsqueda para verificar la información. Ten en cuenta que, en promedio, las consultas de usuario para verificar este tipo de información tienen 7.75 palabras.\n<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    reformulation_prompt_no_length = "Eres una persona que está interesada en verificar la información leída en una página web. La información de la web que quieres verificar figura debajo en la sección WEB_DATA. Ya has realizado la búsqueda que figura en la sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que figuran en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto la información de la web a verificar como los resultados obtenidos en la búsqueda anterior, escribir una nueva consulta textual que realizarías en un motor de búsqueda para verificar la información.\n<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    reformulation_instructions = "No utilices tu conocimiento interno sobre esta temática, asume que no conoces nada sobre el tema. Solo escribe la consulta textual que escribirías. Responde en inglés."
    
    simllm = SimLLM("qwen3", save_queries=True, condition_list=["no_boost"])
    #simllm.run_initial_query_baseline(repetitions=1)
    #simllm.run_reformulation_baseline(repetitions=1)
    #simllm.run_initial_query(prompt=prompt, instructions=instructions, repetitions=1)
    #simllm.run_reformulation(prompt=reformulation_prompt, instructions=reformulation_instructions, repetitions=1)
    simllm.run_click_baseline()
    simllm.save_results(output_file="./data_out/simllm_results.json", metrics_csv=False)