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
    
    click_prompt = "Eres una persona que está interesada en verificar la información leída en una página web. La información de la web que quieres verificar figura debajo en la sección WEB_DATA. Has realizado la búsqueda que figura en la sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que figuran en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto la información de la web a verificar como los resultados obtenidos en la búsqueda, decidir en qué resultados clicar para investigar en mayor profundidad.\n<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    click_prompt_person = "Eres una persona que está interesada en verificar la información leída en una página web. La información de la web que quieres verificar figura debajo en la sección WEB_DATA. Has realizado la búsqueda que figura en la sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que figuran en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto la información de la web a verificar como los resultados obtenidos en la búsqueda, decidir en qué resultados clicar para investigar en mayor profundidad. Ten en cuenta que debes actuar como una persona, por lo tanto te cansas y no clicarás en demasiados resultados.\n<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    click_instructions = "No utilices tu conocimiento interno sobre esta temática, asume que no conoces nada sobre el tema. Solo escribe la lista de clicks que harías en formato \"[x, x, x, x, x, x, x, x, x, x]\". Esta lista debe ser de tamaño 10 y tener un 1 en las posiciones que clicarías y un 0 en las que no."

    stopping_prompt = "Eres una persona que está interesada en verificar la información leída en una página web. La información de la web que quieres verificar figura debajo en la sección WEB_DATA. Has realizado la búsqueda que figura en la sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que figuran en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto la información de la web a verificar como los resultados obtenidos en la búsqueda, decidir cuantos resultados revisarías antes de dejar de investigar.\n<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    stopping_instructions = "Responde solo con un número entero indicando cuántos resultados revisarías antes de dejar de investigar."

    # No boost condition
    simllm = SimLLM("qwen3", save_queries=False, condition_list=["no_boost"])
    # Other conditions
    #simllm = SimLLM("qwen3", save_queries=False, condition_list=['read_all', 'multiple_queries', 'own_words', 'read_1st'])
    
    # Baselines
    #simllm.run_initial_query_baseline(repetitions=1)
    #simllm.run_reformulation_baseline(repetitions=1)
    #simllm.run_click_baseline(repetitions=100)
    #simllm.run_stopping_grid_search([1,2,3,4,5,6,7,8,9,10])

    # LLM runs
    #simllm.run_initial_query(prompt=prompt, instructions=instructions, repetitions=1)
    #simllm.run_reformulation(prompt=reformulation_prompt, instructions=reformulation_instructions, repetitions=1)

    #simllm.run_click(prompt=click_prompt, instructions=click_instructions, repetitions=2, temperature=0.1)
    #simllm.run_click(prompt=click_prompt_person, instructions=click_instructions, repetitions=5, temperature=0.1)

    simllm.run_stopping(prompt=stopping_prompt, instructions=stopping_instructions, repetitions=10, temperature=0.1)

    simllm.save_results(output_file="./data_out/click_no_boost.json", metrics_csv=True)