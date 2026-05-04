#!/bin/bash
# Ground truthCSV
python scripts/compute_click_stop_stats.py -i data_aux/search_results.csv -o data_out/data_stats/GT_click_stats.json

# Model session JSONs
python scripts/compute_click_stop_stats.py -i data_out/click_qwen3_sessions.json -o data_out/data_stats/click_stats.json
python scripts/compute_click_stop_stats.py -i data_out/click_qwen3_sessions_human.json -o data_out/data_stats/click_stats_human.json
python scripts/compute_click_stop_stats.py -i data_out/click_qwen3_sessions_agent.json -o data_out/data_stats/click_stats_agent.json
python scripts/compute_click_stop_stats.py -i data_out/click_qwen3_sessions_agent_human.json -o data_out/data_stats/click_stats_agent_human.json