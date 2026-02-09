import logging
from typing import Tuple

logger = logging.getLogger(__name__)

"""
File to store the different prompts used in the project.
"""
def get_initial_query_prompt(lang="es") -> Tuple[str, str]:
    if lang == "es":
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
    elif lang == "en":
        prompt = (
            "You are a person who is interested in verifying the information read on a web page. The information "
            "from the website that you want to verify appears below in the WEB_DATA section. Your task is to write the "
            "textual query that you would submit to a search engine to verify that information. Keep in mind that, on "
            "average, user queries to verify this type of information have 7.75 words.\n"
            "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>"
        )
        instructions = (
            "Do not use your internal knowledge about this topic; assume that you do not know anything about it. "
            "Only write the textual query that you would type. Respond in English."
        )
    return prompt, instructions

def get_reformulation_query_prompt(lang="es") -> Tuple[str, str]:
    if lang == "es":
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
    elif lang == "en":
        prompt = (
            "You are a person who is interested in verifying the information read on a web page. The information "
            "from the website that you want to verify appears below in the WEB_DATA section. You have already "
            "carried out the search shown in the LAST_QUERY section. This search has returned the results shown in "
            "the SERP_DATA section. Your task is, taking into account both the web information to be verified and the "
            "results obtained from the previous search, to write a new textual query that you would submit to a search "
            "engine to verify the information. Keep in mind that, on average, user queries to verify this type of "
            "information have 7.75 words.\n"
            "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
            "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
            "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
        )
        instructions = (
            "Do not use your internal knowledge about this topic; assume that you do not know anything about it. "
            "Only write the textual query that you would type. Respond in English."
        )
    return prompt, instructions

def get_click_prompt(human=False, lang="es") -> Tuple[str, str]:
    if lang == "es":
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
    elif lang == "en":
        if not human:
            prompt = (
                "You are a person who is interested in verifying the information read on a web page. The information "
                "from the website that you want to verify appears below in the WEB_DATA section. You have performed "
                "the search shown in the LAST_QUERY section. This search has returned the results shown in the "
                "SERP_DATA section. Your task is, taking into account both the web information to be verified and the "
                "results obtained from the search, to decide which results to click on in order to investigate further.\n"
                "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
                "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
                "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
            )
        else:
            # Prompt para modelo que simula persona
            prompt = (
                "You are a person who is interested in verifying the information read on a web page. The information "
                "from the website that you want to verify appears below in the WEB_DATA section. You have performed "
                "the search shown in the LAST_QUERY section. This search has returned the results shown in the "
                "SERP_DATA section. Your task is, taking into account both the web information to be verified and the "
                "results obtained from the search, to decide which results to click on in order to investigate further. Keep "
                "in mind that you must act like a human; therefore, you get tired and will not click on too many results. In "
                "addition, a person tends to click on the first results more than on the last ones.\n"
                "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
                "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
                "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
            )
        instructions = (
            "Only write the list of clicks you would make, with a 1 in the positions you would click and a 0 in those "
            "you would not. This list must always be of size 10. Avoid additional explanations. Example response: "
            "\"[1,0,0,1,0,0,0,0,0,0]\"."
        )
    return prompt, instructions

def get_stopping_prompt(lang="es") -> Tuple[str, str]:
    if lang == "es":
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
    elif lang == "en":
        prompt = (
            "You are a person who is interested in verifying the information read on a web page. The information "
            "from the website that you want to verify appears below in the WEB_DATA section. You have performed "
            "the search shown in the LAST_QUERY section. This search has returned the results shown in the "
            "SERP_DATA section. Your task is, taking into account both the web information to be verified and the "
            "results obtained from the search, to decide up to which result to investigate in greater depth. Keep in "
            "mind that you must act like a human; therefore, you tend to focus on the first results.\n"
            "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
            "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
            "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
        )
        instructions = (
            "Only write the number of results you would review, starting from the first one. Avoid additional "
            "explanations. Example response: \"4\"."
        )
    return prompt, instructions

def get_agent_click_prompt(human=False, lang="es") -> Tuple[str, str, str, str, str]:
    """
    Get the prompt for the clicking agent.

    Args:
        human (bool): Whether the agent simulates a human.
    """
    if lang == "es":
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
    elif lang == "en":
        if not human:
            # Full prompt for position 1 (completo)
            prompt_first = (
                "You are a person who wants to verify the information that appears on a web page by using a search "
                "engine. The information from the page that you want to verify is in the WEB_DATA section. You have "
                "already performed the search shown in the LAST_QUERY section. In the SERP_DATA section, the first "
                "search result is shown. Your task is to decide whether you would click on that result to inspect it or prefer "
                "not to and move on to the next one. Respond only with 'CLICK' or 'NO CLICK', with no additional text.\n\n"
                "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
                "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
                "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
            )
        else:
            # Full prompt for position 1 (completo) HUMAN
            prompt_first = (
                "You are a person who wants to verify the information that appears on a web page by using a search "
                "engine. The information from the page that you want to verify is in the WEB_DATA section. You have "
                "already performed the search shown in the LAST_QUERY section. In the SERP_DATA section, the first "
                "search result is shown. Your task is to decide whether you would click on that result to inspect it or prefer "
                "not to and move on to the next one. Keep in mind that you must act like a human who gets tired and "
                "tends to review only a few results. Respond only with 'CLICK' or 'NO CLICK', with no additional text.\n\n"
                "<WEB_DATA><PLACEHOLDER_WEB_DATA><WEB_DATA>\n"
                "<LAST_QUERY><PLACEHOLDER_LAST_QUERY><LAST_QUERY>\n"
                "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
            )
        prompt_next = (
            "Based on the previous information and the pages already clicked and inspected (CLICKED_PAGES "
            "section), respond whether you would click on this result (SERP_DATA section) or prefer to move on to the "
            "next one. Respond only with 'CLICK' or 'NO CLICK', with no additional text.\n\n"
            "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>\n"
            "<SERP_DATA><PLACEHOLDER_SERP_DATA><SERP_DATA>"
        )
        # Instrucciones click
        click_instructions = (
            "Act as a human user who only uses the information provided in the prompts. Do not use external "
            "knowledge. Respond EXACTLY with 'CLICK' or 'NO CLICK' and nothing else. Do not add symbols, quotes, "
            "extra punctuation, or explanations."
        )
        if not human:
            stop_prompt = (
                "Taking into account the information collected in the CLICKED_PAGES section, decide whether you already "
                "have enough information and choose to stop the search, or if you need to click and inspect more results. "
                "Respond only with 'STOP' or 'CONTINUE', with no additional text.\n\n"
                "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>"
            )
        else:
            stop_prompt = (
                "Taking into account the information collected in the CLICKED_PAGES section, decide whether you already "
                "have enough information and choose to stop the search, or if you need to view more results. Respond "
                "only with 'STOP' or 'CONTINUE', with no additional text. Keep in mind that you must act like a human "
                "who gets tired and tends to review only a few results.\n\n"
                "<CLICKED_PAGES><PLACEHOLDER_CLICKED_PAGES><CLICKED_PAGES>"
            )

        # Instrucciones (system) para los follow-ups de parada.
        stop_instructions = (
            "Act as a human user who only uses the information provided in the prompts. Do not use external "
            "knowledge. Respond EXACTLY with 'STOP' or 'CONTINUE' and nothing else. Do not add symbols, quotes, "
            "extra punctuation, or explanations."
        )
    return prompt_first, prompt_next, click_instructions, stop_prompt, stop_instructions