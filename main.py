import logging
import json
import os

from src.sim import SimLLM
from prompts import get_initial_query_prompt, get_reformulation_query_prompt, get_click_prompt, get_stopping_prompt, get_agent_click_prompt, get_free_agent_click_prompt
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

    # Get prompts and instructions
    iq_prompt, iq_instructions = get_initial_query_prompt()
    ref_prompt, ref_instructions = get_reformulation_query_prompt()
    click_prompt, click_instructions = get_click_prompt(human=False)
    click_prompt_person, _ = get_click_prompt(human=True)
    stopping_prompt, stopping_instructions = get_stopping_prompt()

    prompt_first, prompt_next, agent_click_instructions, stop_prompt, stop_instructions = get_agent_click_prompt(human=False)
    prompt_first_human, _, _, stop_prompt_human, _ = get_agent_click_prompt(human=True)

    prompt_first_free, prompt_next_free, agent_click_instructions_free, stop_prompt_free, stop_instructions_free = get_free_agent_click_prompt(human=False)
    prompt_first_free_human, _, _, stop_prompt_free_human, _ = get_free_agent_click_prompt(human=True)

    # No boost condition
    #simllm = SimLLM("mistral", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    # Other conditions
    #simllm = SimLLM("qwen3", save_queries=False, condition_list=['read_all', 'multiple_queries', 'own_words', 'read_1st'], number_folds=10)
    
    # Baselines
    #simllm.run_initial_query_baseline(repetitions=1)
    #simllm.run_reformulation_baseline(repetitions=1)
    #simllm.run_click_baseline(repetitions=100)
    #simllm.run_stopping_baseline([1,2,3,4,5,6,7,8,9,10])

    # LLM runs
    #simllm.run_initial_query(prompt=iq_prompt, instructions=iq_instructions, repetitions=1)
    #simllm.run_reformulation(prompt=ref_prompt, instructions=ref_instructions, repetitions=1)

    #simllm.run_click(prompt=click_prompt, instructions=click_instructions, repetitions=1, temperature=0.7)
    #simllm.run_click(prompt=click_prompt_person, instructions=click_instructions, repetitions=15, temperature=0.7)
    
    #simllm.run_stopping_prompt(prompt=stopping_prompt, instructions=stopping_instructions, repetitions=50, temperature=0.7)

    # CLICK SIMPLE + HUMAN
    """simllm = SimLLM("mistral", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_click(prompt=click_prompt, instructions=click_instructions, repetitions=30, temperature=0.7)
    simllm.save_results(output_file="./data_out/click.json", metrics_csv=True)
    simllm.save_click_distribution_plots(condition="no_boost")

    simllm = SimLLM("mistral", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_click(prompt=click_prompt_person, instructions=click_instructions, repetitions=30, temperature=0.7)
    simllm.save_results(output_file="./data_out/click_human.json", metrics_csv=True)
    simllm.save_click_distribution_plots(condition="no_boost")"""

    # Qwen3 Initial Query
    """simllm = SimLLM("qwen3", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_initial_query(prompt=iq_prompt, instructions=iq_instructions, repetitions=100)
    simllm.save_results(output_file="./data_out/init_qwen3.json", metrics_csv=True)
    # Mistral Initial Query
    simllm = SimLLM("gemma", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_initial_query(prompt=iq_prompt, instructions=iq_instructions, repetitions=100)
    simllm.save_results(output_file="./data_out/init_gemma.json", metrics_csv=True)
    # GPT Initial Query
    simllm = SimLLM("gpt", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_initial_query(prompt=iq_prompt, instructions=iq_instructions, repetitions=50)
    simllm.save_results(output_file="./data_out/init_gpt.json", metrics_csv=True)"""

    # Qwen3 Reformulation
    simllm = SimLLM("qwen3", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_reformulation(prompt=ref_prompt, instructions=ref_instructions, repetitions=10)
    simllm.save_results(output_file="./data_out/reform_qwen3.json", metrics_csv=True)
    # Mistral Reformulation
    simllm = SimLLM("mistral", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_reformulation(prompt=ref_prompt, instructions=ref_instructions, repetitions=10)
    simllm.save_results(output_file="./data_out/reform_mistral.json", metrics_csv=True)
    # Gemma Reformulation
    simllm = SimLLM("gemma", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_reformulation(prompt=ref_prompt, instructions=ref_instructions, repetitions=10)
    simllm.save_results(output_file="./data_out/reform_gemma.json", metrics_csv=True)
    # GPT Reformulation
    simllm = SimLLM("gpt", save_queries=False, condition_list=["no_boost"], number_folds=10, enable_notifications=True)
    simllm.run_reformulation(prompt=ref_prompt, instructions=ref_instructions, repetitions=5)
    simllm.save_results(output_file="./data_out/reform_gpt.json", metrics_csv=True)