import os
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

"""
File to load the different prompts used in the project.
"""

def _load_prompt(filename: str, lang: str = "en") -> str:
    base_dir = os.path.join(os.path.dirname(__file__), "prompt_templates", lang)
    filepath = os.path.join(base_dir, filename)
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        logger.error(f"Prompt file not found: {filepath}")
        return ""

def get_initial_query_prompt(lang="en") -> Tuple[str, str]:
    prompt = _load_prompt("initial_query_prompt.txt", lang)
    instructions = _load_prompt("initial_query_instructions.txt", lang)
    return prompt, instructions

def get_reformulation_query_prompt(lang="en") -> Tuple[str, str]:
    prompt = _load_prompt("reformulation_query_prompt.txt", lang)
    instructions = _load_prompt("reformulation_query_instructions.txt", lang)
    return prompt, instructions

def get_click_prompt(human=False, lang="en") -> Tuple[str, str]:
    if human:
        prompt = _load_prompt("click_prompt_human.txt", lang)
    else:
        prompt = _load_prompt("click_prompt.txt", lang)
    instructions = _load_prompt("click_instructions.txt", lang)
    return prompt, instructions

def get_stopping_prompt(lang="en") -> Tuple[str, str]:
    prompt = _load_prompt("stopping_prompt.txt", lang)
    instructions = _load_prompt("stopping_instructions.txt", lang)
    return prompt, instructions

def get_agent_click_prompt(human=False, lang="en") -> Tuple[str, str, str, str, str]:
    """
    Get the prompt for the clicking agent.

    Args:
        human (bool): Whether the agent simulates a human.
    """
    if human:
        prompt_first = _load_prompt("agent_click_prompt_first_human.txt", lang)
        stop_prompt = _load_prompt("agent_stop_prompt_human.txt", lang)
    else:
        prompt_first = _load_prompt("agent_click_prompt_first.txt", lang)
        stop_prompt = _load_prompt("agent_stop_prompt.txt", lang)
        
    prompt_next = _load_prompt("agent_click_prompt_next.txt", lang)
    click_instructions = _load_prompt("agent_click_instructions.txt", lang)
    stop_instructions = _load_prompt("agent_stop_instructions.txt", lang)
    
    return prompt_first, prompt_next, click_instructions, stop_prompt, stop_instructions
