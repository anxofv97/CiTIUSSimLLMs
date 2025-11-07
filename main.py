import logging
import json
import os

from src.sim import SimLLM
from src.notify import notify_start_process, notify_end_process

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

    prompt = (
        "Eres una persona que está interesada en verificar la información leída "
        "en una página web. La información de la web que quieres verificar figura "
        "debajo en la sección WEB_DATA. Tu tarea es escribir la consulta textual "
        "que realizarías en un motor de búsqueda para verificar esa información. "
        "Ten en cuenta que, en promedio, las consultas de usuario para verificar "
        "este tipo de información tienen 7.75 palabras.\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>"
    )
    instructions = (
        "No utilices tu conocimiento interno sobre esta temática, asume que no "
        "conoces nada sobre el tema. Solo escribe la consulta textual que "
        "escribirías. Responde en inglés."
    )
    
    reformulation_prompt = (
        "Eres una persona que está interesada en verificar la información leída "
        "en una página web. La información de la web que quieres verificar figura "
        "debajo en la sección WEB_DATA. Ya has realizado la búsqueda que figura "
        "en la sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que "
        "figuran en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto "
        "la información de la web a verificar como los resultados obtenidos en la "
        "búsqueda anterior, escribir una nueva consulta textual que realizarías en "
        "un motor de búsqueda para verificar la información. Ten en cuenta que, "
        "en promedio, las consultas de usuario para verificar este tipo de "
        "información tienen 7.75 palabras.\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    reformulation_prompt_no_length = (
        "Eres una persona que está interesada en verificar la información leída "
        "en una página web. La información de la web que quieres verificar figura "
        "debajo en la sección WEB_DATA. Ya has realizado la búsqueda que figura "
        "en la sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que "
        "figuran en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto "
        "la información de la web a verificar como los resultados obtenidos en la "
        "búsqueda anterior, escribir una nueva consulta textual que realizarías en "
        "un motor de búsqueda para verificar la información.\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    reformulation_instructions = (
        "No utilices tu conocimiento interno sobre esta temática, asume que no "
        "conoces nada sobre el tema. Solo escribe la consulta textual que "
        "escribirías. Responde en inglés."
    )
    
    click_prompt = (
        "Eres una persona que está interesada en verificar la información leída "
        "en una página web. La información de la web que quieres verificar figura "
        "debajo en la sección WEB_DATA. Has realizado la búsqueda que figura en la "
        "sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que figuran "
        "en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto la "
        "información de la web a verificar como los resultados obtenidos en la "
        "búsqueda, decidir en qué resultados clicar para investigar en mayor "
        "profundidad.\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    click_prompt_person = (
        "Eres una persona que está interesada en verificar la información leída "
        "en una página web. La información de la web que quieres verificar figura "
        "debajo en la sección WEB_DATA. Has realizado la búsqueda que figura en la "
        "sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que figuran "
        "en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto la "
        "información de la web a verificar como los resultados obtenidos en la "
        "búsqueda, decidir en qué resultados clicar para investigar en mayor "
        "profundidad. Ten en cuenta que debes actuar como una persona, por lo "
        "tanto te cansas y no clicarás en demasiados resultados. Además, una "
        "persona tiende a clicar en los primeros resultados más que en los "
        "últimos.\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    click_instructions = (
        "Solo escribe la lista de clicks que harías con un 1 en las posiciones "
        "que clicarías y un 0 en las que no. Esta lista debe ser siempre de "
        "tamaño 10. Evita explicaciones adicionales. Ejemplo de respuesta: "
        "\"[1,0,0,1,0,0,0,0,0,0]\"."
    )

    stopping_prompt = (
        "Eres una persona que está interesada en verificar la información leída "
        "en una página web. La información de la web que quieres verificar figura "
        "debajo en la sección WEB_DATA. Has realizado la búsqueda que figura en la "
        "sección LAST_QUERY. Esta búsqueda ha obtenido los resultados que figuran "
        "en la sección SERP_DATA. Tu tarea es, teniendo en cuenta tanto la "
        "información de la web a verificar como los resultados obtenidos en la "
        "búsqueda, decidir hasta que resultado investigar en mayor profundidad. "
        "Ten en cuenta que debes actuar como una persona, por lo tanto tiendes a "
        "centrarte en los primeros resultados.\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    stopping_instructions = (
        "Solo escribe el número de resultados que revisarías, empezando desde el "
        "primero. Evita explicaciones adicionales. Ejemplo de respuesta: \"4\"."
    )
    
    #### AGENT CLICKING PROMPTS ####
    # Full prompt for position 1 (completo)
    agent_click_prompt_first = (
        "Eres una persona que quiere verificar la información que aparece en una página web mediante el uso de un motor de búsqueda. "
        "La información de la página que quieres verificar está en la sección WEB_DATA. "
        "Ya has realizado la búsqueda que figura en la sección LAST_QUERY. En la sección SERP_DATA se muestra el primer resultado de la búsqueda. "
        "Tu tarea es: decidir si harías click en ese resultado para inspeccionarlo o prefieres no hacerlo y pasar al siguiente. "
        "Responde únicamente con 'CLICK' o 'NO CLICK', sin texto adicional.\n\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    # Full prompt for position 1 (completo) HUMAN
    agent_click_prompt_first_human = (
        "Eres una persona que quiere verificar la información que aparece en una página web mediante el uso de un motor de búsqueda. "
        "La información de la página que quieres verificar está en la sección WEB_DATA. "
        "Ya has realizado la búsqueda que figura en la sección LAST_QUERY. En la sección SERP_DATA se muestra el primer resultado de la búsqueda. "
        "Tu tarea es: decidir si harías click en ese resultado para inspeccionarlo o prefieres no hacerlo y pasar al siguiente. "
        "Ten en cuenta que debes actuar como un humano que se cansa y tiende a solo revisar unos pocos resultados. "
        "Responde únicamente con 'CLICK' o 'NO CLICK', sin texto adicional.\n\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    # Short prompt para positions 2..N (menos contexto, inyecta páginas clicadas acumuladas)
    agent_click_prompt_next = (
        "Basándote en la información anterior y en las páginas ya clicadas e inspeccionadas (sección CLICKED_PAGES), "
        "responde si clicarías en este resultado (sección SERP_DATA) o prefieres pasar al siguiente. "
        "Responde únicamente con 'CLICK' o 'NO CLICK', sin texto adicional.\n\n"
        "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )

    # Instrucciones click
    agent_click_instructions = (
        "Actúa como un usuario humano que sólo usa la información provista en los prompts. No utilices conocimiento externo. "
        "Responde EXACTAMENTE con 'CLICK' o 'NO CLICK' y nada más. "
        "No añadas signos, comillas, puntuación extra ni explicaciones."
    )

    # Prompt para la DECISIÓN DE PARADA (follow-up tras click o tras NO CLICK).
    # Usar este prompt rellenando el marcador <CLICKED_PAGE_TEXT> o <SERP_SNIPPET> según corresponda.
    agent_stop_prompt = (
        "Teniendo en cuenta la información recopilada en la sección CLICKED_PAGES, decide si ya tienes suficiente información y decides parar "
        "la búsqueda o necesitas clicar e inspeccionar más resultados. Responde únicamente con 'STOP' o 'CONTINUE', "
        "sin texto adicional.\n\n"
        "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>"
    )
    agent_stop_prompt_human = (
        "Teniendo en cuenta la información recopilada en la sección CLICKED_PAGES, decide si ya tienes suficiente información y decides parar "
        "la búsqueda o necesitas ver más resultados. Responde únicamente con 'STOP' o 'CONTINUE', sin texto adicional."
        "Ten en cuenta que debes actuar como un humano que se cansa y tiende a solo revisar unos pocos resultados.\n\n"
        "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>"
    )

    # Instrucciones (system) para los follow-ups de parada.
    agent_stop_instructions = (
        "Actúa como un usuario humano que sólo usa la información provista en los prompts. No utilices conocimiento externo. "
        "Responde EXACTAMENTE 'STOP' o 'CONTINUE' y nada más. "
        "No añadas signos, comillas, puntuación extra ni explicaciones."
    )

    #### AGENT FREE CLICKING PROMPTS ####
    # Full prompt for position 1 (completo)
    free_agent_click_prompt_first = (
        "Eres una persona que quiere verificar la información que aparece en una página web mediante el uso de un motor de búsqueda. "
        "La información de la página que quieres verificar está en la sección WEB_DATA. "
        "Ya has realizado la búsqueda que figura en la sección LAST_QUERY. En la sección SERP_DATA se muestran los resultados de la búsqueda. "
        "Tu tarea es: decidir en que resultado clicarías en primer lugar para inspeccionarlo. "
        "Responde únicamente con 'CLICK' y el número del resultado (por ejemplo, 'CLICK 1'), sin texto adicional.\n\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    free_agent_click_prompt_first_human = (
        "Eres una persona que quiere verificar la información que aparece en una página web mediante el uso de un motor de búsqueda. "
        "La información de la página que quieres verificar está en la sección WEB_DATA. "
        "Ya has realizado la búsqueda que figura en la sección LAST_QUERY. En la sección SERP_DATA se muestran los resultados de la búsqueda. "
        "Tu tarea es: decidir en que resultado clicarías en primer lugar para inspeccionarlo. "
        "Ten en cuenta que debes actuar como un humano que se cansa y tiende a solo revisar unos pocos resultados. "
        "Responde únicamente con 'CLICK' y el número del resultado (por ejemplo, 'CLICK 1'), sin texto adicional.\n\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    # Short prompt para positions 2..N (menos contexto, inyecta páginas clicadas acumuladas)
    free_agent_click_prompt_next = (
        "Basándote en la información anterior y en las páginas ya clicadas e inspeccionadas (sección CLICKED_PAGES), "
        "responde con el siguiente click que harías entre los resultados que quedan por clicar (sección SERP_DATA). "
        "Responde únicamente con 'CLICK' y el número del resultado, sin texto adicional.\n\n"
        "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )

    # Instrucciones click
    free_agent_click_instructions = (
        "Actúa como un usuario humano que sólo usa la información provista en los prompts. No utilices conocimiento externo. "
        "Responde EXACTAMENTE con 'CLICK <posicion>' y nada más. Donde posición es el número que acompaña a cada resultado y nada más. "
        "Por ejemplo: 'CLICK 1'. No añadas signos, comillas, puntuación extra ni explicaciones."
    )

    notify_start_process("Agent-sequential")
    # No boost condition
    simllm = SimLLM("qwen3", save_queries=False, condition_list=["no_boost"], number_folds=10)
    # Other conditions
    #simllm = SimLLM("qwen3", save_queries=False, condition_list=['read_all', 'multiple_queries', 'own_words', 'read_1st'], number_folds=5)
    
    # Baselines
    #simllm.run_initial_query_baseline(repetitions=1)
    #simllm.run_reformulation_baseline(repetitions=1)
    #simllm.run_click_baseline(repetitions=100)
    #simllm.run_stopping_baseline([1,2,3,4,5,6,7,8,9,10])

    # LLM runs
    #simllm.run_initial_query(prompt=prompt, instructions=instructions, repetitions=1)
    #simllm.run_reformulation(prompt=reformulation_prompt, instructions=reformulation_instructions, repetitions=1)

    #simllm.run_click(prompt=click_prompt, instructions=click_instructions, repetitions=1, temperature=0.1)
    #simllm.run_click(prompt=click_prompt_person, instructions=click_instructions, repetitions=5, temperature=0.1)
    
    #simllm.run_stopping_prompt(prompt=stopping_prompt, instructions=stopping_instructions, repetitions=1, temperature=0.7)

    simllm.run_click_agent(
        prompt_first=agent_click_prompt_first,
        prompt_next=agent_click_prompt_next,
        instructions=agent_click_instructions,
        stop_prompt=agent_stop_prompt,
        stop_instructions=agent_stop_instructions,
        repetitions=10,
        temperature=0.7
    )
    simllm.save_results(output_file="./data_out/agent_no_boost.json", metrics_csv=True)
    notify_end_process("Agent-sequential")
    # HUMAN
    notify_start_process("Agent-sequential-human")
    simllm = SimLLM("qwen3", save_queries=False, condition_list=["no_boost"], number_folds=10)
    simllm.run_click_agent(
        prompt_first=agent_click_prompt_first_human,
        prompt_next=agent_click_prompt_next,
        instructions=agent_click_instructions,
        stop_prompt=agent_stop_prompt_human,
        stop_instructions=agent_stop_instructions,
        repetitions=10,
        temperature=0.7
    )
    simllm.save_results(output_file="./data_out/agent_no_boost_human.json", metrics_csv=True)
    notify_end_process("Agent-sequential-human")
    # FREE CLICKING AGENT
    notify_start_process("Agent-free")
    simllm = SimLLM("qwen3", save_queries=False, condition_list=["no_boost"], number_folds=10)
    simllm.run_click_agent_free(
        prompt_first=free_agent_click_prompt_first,
        prompt_next=free_agent_click_prompt_next,
        instructions=free_agent_click_instructions,
        stop_prompt=agent_stop_prompt,
        stop_instructions=agent_stop_instructions,
        repetitions=10,
        temperature=0.7
    )
    simllm.save_results(output_file="./data_out/agent_free_no_boost.json", metrics_csv=True)
    notify_end_process("Agent-free")
    # FREE CLICKING AGENT HUMAN
    notify_start_process("Agent-free-human")
    simllm = SimLLM("qwen3", save_queries=False, condition_list=["no_boost"], number_folds=10)
    simllm.run_click_agent_free(
        prompt_first=free_agent_click_prompt_first_human,
        prompt_next=free_agent_click_prompt_next,
        instructions=free_agent_click_instructions,
        stop_prompt=agent_stop_prompt_human,
        stop_instructions=agent_stop_instructions,
        repetitions=10,
        temperature=0.7
    )
    simllm.save_results(output_file="./data_out/agent_free_no_boost_human.json", metrics_csv=True)
    notify_end_process("Agent-free-human")