import logging
from typing import Tuple

logger = logging.getLogger(__name__)

"""
File to store the different prompts used in the project.
"""
def get_initial_query_prompt() -> Tuple[str, str]:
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
    return prompt, instructions

def get_reformulation_query_prompt() -> Tuple[str, str]:
    prompt = (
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
    instructions = (
        "No utilices tu conocimiento interno sobre esta temática, asume que no "
        "conoces nada sobre el tema. Solo escribe la consulta textual que "
        "escribirías. Responde en inglés."
    )
    return prompt, instructions

def get_click_prompt(human=False) -> Tuple[str, str]:
    if not human:
        prompt = (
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
    else:
        # Prompt para modelo que simula persona
        prompt = (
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
    instructions = (
        "Solo escribe la lista de clicks que harías con un 1 en las posiciones "
        "que clicarías y un 0 en las que no. Esta lista debe ser siempre de "
        "tamaño 10. Evita explicaciones adicionales. Ejemplo de respuesta: "
        "\"[1,0,0,1,0,0,0,0,0,0]\"."
    )
    return prompt, instructions

def get_stopping_prompt() -> Tuple[str, str]:
    prompt = (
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
    instructions = (
        "Solo escribe el número de resultados que revisarías, empezando desde el "
        "primero. Evita explicaciones adicionales. Ejemplo de respuesta: \"4\"."
    )
    return prompt, instructions

def get_agent_click_prompt(human=False) -> Tuple[str, str, str, str, str]:
    """
    Get the prompt for the clicking agent.

    Args:
        human (bool): Whether the agent simulates a human.
    """
    if not human:
        # Full prompt for position 1 (completo)
        prompt_first = (
            "Eres una persona que quiere verificar la información que aparece en una página web mediante el uso de un motor de búsqueda. "
            "La información de la página que quieres verificar está en la sección WEB_DATA. "
            "Ya has realizado la búsqueda que figura en la sección LAST_QUERY. En la sección SERP_DATA se muestra el primer resultado de la búsqueda. "
            "Tu tarea es: decidir si harías click en ese resultado para inspeccionarlo o prefieres no hacerlo y pasar al siguiente. "
            "Responde únicamente con 'CLICK' o 'NO CLICK', sin texto adicional.\n\n"
            "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
            "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
            "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
        )
    else:
        # Full prompt for position 1 (completo) HUMAN
        prompt_first = (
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
    prompt_next = (
        "Basándote en la información anterior y en las páginas ya clicadas e inspeccionadas (sección CLICKED_PAGES), "
        "responde si clicarías en este resultado (sección SERP_DATA) o prefieres pasar al siguiente. "
        "Responde únicamente con 'CLICK' o 'NO CLICK', sin texto adicional.\n\n"
        "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    # Instrucciones click
    click_instructions = (
        "Actúa como un usuario humano que sólo usa la información provista en los prompts. No utilices conocimiento externo. "
        "Responde EXACTAMENTE con 'CLICK' o 'NO CLICK' y nada más. "
        "No añadas signos, comillas, puntuación extra ni explicaciones."
    )
    if not human:
        stop_prompt = (
            "Teniendo en cuenta la información recopilada en la sección CLICKED_PAGES, decide si ya tienes suficiente información y decides parar "
            "la búsqueda o necesitas clicar e inspeccionar más resultados. Responde únicamente con 'STOP' o 'CONTINUE', "
            "sin texto adicional.\n\n"
            "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>"
        )
    else:
        stop_prompt = (
            "Teniendo en cuenta la información recopilada en la sección CLICKED_PAGES, decide si ya tienes suficiente información y decides parar "
            "la búsqueda o necesitas ver más resultados. Responde únicamente con 'STOP' o 'CONTINUE', sin texto adicional."
            "Ten en cuenta que debes actuar como un humano que se cansa y tiende a solo revisar unos pocos resultados.\n\n"
            "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>"
        )

    # Instrucciones (system) para los follow-ups de parada.
    stop_instructions = (
        "Actúa como un usuario humano que sólo usa la información provista en los prompts. No utilices conocimiento externo. "
        "Responde EXACTAMENTE 'STOP' o 'CONTINUE' y nada más. "
        "No añadas signos, comillas, puntuación extra ni explicaciones."
    )
    return prompt_first, prompt_next, click_instructions, stop_prompt, stop_instructions

def get_free_agent_click_prompt(human=False) -> Tuple[str, str, str, str, str]:
    """
    Get the prompt for the clicking agent. Free election mode.

    Args:
        human (bool): Whether the agent simulates a human.
    """
    if not human:
        # Full prompt for position 1 (completo)
        prompt_first = (
        "Eres una persona que quiere verificar la información que aparece en una página web mediante el uso de un motor de búsqueda. "
        "La información de la página que quieres verificar está en la sección WEB_DATA. "
        "Ya has realizado la búsqueda que figura en la sección LAST_QUERY. En la sección SERP_DATA se muestran los resultados de la búsqueda. "
        "Tu tarea es: decidir en que resultado clicarías en primer lugar para inspeccionarlo. "
        "Responde únicamente con 'CLICK' y el número del resultado (por ejemplo, 'CLICK 1'), sin texto adicional.\n\n"
        "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
        "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    else:
        # Full prompt for position 1 (completo) HUMAN
        prompt_first = (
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
    prompt_next = (
        "Basándote en la información anterior y en las páginas ya clicadas e inspeccionadas (sección CLICKED_PAGES), "
        "responde con el siguiente click que harías entre los resultados que quedan por clicar (sección SERP_DATA). "
        "Responde únicamente con 'CLICK' y el número del resultado, sin texto adicional.\n\n"
        "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>\n"
        "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
    )
    # Instrucciones click
    click_instructions = (
        "Actúa como un usuario humano que sólo usa la información provista en los prompts. No utilices conocimiento externo. "
        "Responde EXACTAMENTE con 'CLICK <posicion>' y nada más. Donde posición es el número que acompaña a cada resultado y nada más. "
        "Por ejemplo: 'CLICK 1'. No añadas signos, comillas, puntuación extra ni explicaciones."
    )
    if not human:
        stop_prompt = (
            "Teniendo en cuenta la información recopilada en la sección CLICKED_PAGES, decide si ya tienes suficiente información y decides parar "
            "la búsqueda o necesitas clicar e inspeccionar más resultados. Responde únicamente con 'STOP' o 'CONTINUE', "
            "sin texto adicional.\n\n"
            "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>"
        )
    else:
        stop_prompt = (
            "Teniendo en cuenta la información recopilada en la sección CLICKED_PAGES, decide si ya tienes suficiente información y decides parar "
            "la búsqueda o necesitas ver más resultados. Responde únicamente con 'STOP' o 'CONTINUE', sin texto adicional."
            "Ten en cuenta que debes actuar como un humano que se cansa y tiende a solo revisar unos pocos resultados.\n\n"
            "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>"
        )

    # Instrucciones (system) para los follow-ups de parada.
    stop_instructions = (
        "Actúa como un usuario humano que sólo usa la información provista en los prompts. No utilices conocimiento externo. "
        "Responde EXACTAMENTE 'STOP' o 'CONTINUE' y nada más. "
        "No añadas signos, comillas, puntuación extra ni explicaciones."
    )
    return prompt_first, prompt_next, click_instructions, stop_prompt, stop_instructions