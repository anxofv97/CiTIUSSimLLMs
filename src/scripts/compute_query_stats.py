#!/usr/bin/env python3
"""
Calcular estadísticas de la columna `query` en search_results.csv

Salida: JSON con conteos y porcentajes de queries que contienen '?' y
queries que contienen alguna de las palabras clave especificadas.
"""
import argparse
import json
import re
import sys
from collections import defaultdict

import pandas as pd

KEYWORDS = [
    "true", "false", "fake", "real", "accurate", "correct", "legit", "legitimate",
    "hoax", "misinformation", "disinformation", "verify", "check", "fact-check",
    "confirm", "validate", "debunk", "investigate", "examine", "trustworthy",
    "suspicious", "evidence", "proof", "source", "references",
]

# Allow 'fact-check' or 'fact check' with optional hyphen in the expression
pattern_words = r"\b(?:" + "|".join(w.replace("-", "-?") for w in KEYWORDS) + r")\b"


def main():
    parser = argparse.ArgumentParser(description="Calcular estadísticas de la columna 'query'.")
    parser.add_argument("-i", "--input", default="data_aux/search_results.csv", help="Ruta al CSV o JSON de entrada")
    parser.add_argument("-o", "--output", help="Ruta JSON de salida (opcional)")
    args = parser.parse_args()

    input_path = args.input

    # Load queries from JSON or CSV
    if input_path.lower().endswith('.json'):
        try:
            with open(input_path, 'r', encoding='utf-8') as f:
                j = json.load(f)
        except Exception as e:
            print(f"Error leyendo JSON: {e}", file=sys.stderr)
            sys.exit(1)

        # Collect queries per category
        categories = defaultdict(list)
        for entry in (j.values() if isinstance(j, dict) else []):
            if not isinstance(entry, dict):
                continue
            queries_block = entry.get('queries', {})
            if not isinstance(queries_block, dict):
                continue
            for category_name, category_dict in queries_block.items():
                if not isinstance(category_dict, dict):
                    continue
                for page_url, qlists in category_dict.items():
                    if not isinstance(qlists, list):
                        continue
                    for q in qlists:
                        if isinstance(q, list):
                            # Handle possible nested lists
                            if any(isinstance(el, list) for el in q):
                                for sub in q:
                                    if isinstance(sub, list):
                                        text = " ".join(str(tok) for tok in sub).strip()
                                        if text:
                                            categories[category_name].append(text)
                                    else:
                                        text = str(sub).strip()
                                        if text:
                                            categories[category_name].append(text)
                            else:
                                text = " ".join(str(tok) for tok in q).strip()
                                if text:
                                    categories[category_name].append(text)
                        else:
                            text = str(q).strip()
                            if text:
                                categories[category_name].append(text)

        # Flatten all categories into overall queries as well
        all_queries = []
        for cat_list in categories.values():
            all_queries.extend(cat_list)
        queries = pd.Series(all_queries)
    else:
        try:
            df = pd.read_csv(input_path, dtype=str)
        except Exception as e:
            print(f"Error leyendo CSV: {e}", file=sys.stderr)
            sys.exit(1)

        if "query" not in df.columns:
            print("Columna 'query' no encontrada en el CSV", file=sys.stderr)
            sys.exit(1)

        # If this is the main search_results.csv used by sim.py, compute per-search "search_number"
        # following sim._process_search_data: rank created_at_search per user (dense) - 1
        df = df.copy()
        if "created_at_search" in df.columns and "user_id" in df.columns:
            try:
                df["created_at_search"] = pd.to_datetime(df["created_at_search"], errors='coerce')
                df = df.sort_values(["user_id", "created_at_search", "position"])
                # rank per user on created_at_search, dense, convert to int and subtract 1
                df["search_number"] = df.groupby('user_id')["created_at_search"].rank(method='dense').astype(pd.Int64Dtype()) - 1
            except Exception:
                # fallback: leave df as-is without search_number
                pass

        queries = df["query"].fillna("").astype(str)

    def compute_stats_for_series(series):
        s = pd.Series(series).fillna("").astype(str)
        total = len(s)
        if total == 0:
            return {"total_queries": 0, "queries_with_question_mark": 0, "pct_with_question_mark": 0.0,
                    "queries_with_keywords": 0, "pct_with_keywords": 0.0, "mean_query_length": 0.0}
        has_q = s.str.contains(r"\?", regex=True, na=False)
        pct_q = 100.0 * has_q.sum() / total
        has_kw = s.str.contains(pattern_words, flags=re.IGNORECASE, regex=True, na=False)
        pct_kw = 100.0 * has_kw.sum() / total
        # mean length in characters (empty strings counted as length 0)
        try:
            mean_len = float(s.str.len().mean())
        except Exception:
            mean_len = 0.0
        # mean length in words
        try:
            # split on whitespace to count words
            mean_words = float(s.str.split().map(len).mean())
        except Exception:
            mean_words = 0.0
        return {"total_queries": int(total),
                "queries_with_question_mark": int(has_q.sum()),
                "pct_with_question_mark": round(pct_q, 2),
                "queries_with_keywords": int(has_kw.sum()),
                "pct_with_keywords": round(pct_kw, 2),
                "mean_query_length": round(mean_len, 2),
                "mean_query_words": round(mean_words, 2)}

    total = len(queries)
    if total == 0:
        print("No hay queries para analizar.")
        sys.exit(0)

    # Overall stats
    overall_stats = compute_stats_for_series(queries.tolist())

    # Base result dict (always include overall and keywords)
    result = {
        "overall": overall_stats,
        "keywords": KEYWORDS,
    }

    # If we have search_number computed (CSV only), compute stats for initial and reformulation searches
    if 'df' in locals() and "search_number" in df.columns:
        try:
            initial_qs = df[df["search_number"] == 0]["query"].fillna("").astype(str)
            reform_qs = df[df["search_number"] == 1]["query"].fillna("").astype(str)
            result["initial_search"] = compute_stats_for_series(initial_qs.tolist())
            result["reformulation_search"] = compute_stats_for_series(reform_qs.tolist())
        except Exception:
            pass

    # If we loaded JSON categories, compute per-category stats for all categories found
    if input_path.lower().endswith('.json'):
        per_cat = {}
        for cat, items in categories.items():
            per_cat[cat] = compute_stats_for_series(items)
        result["by_category"] = per_cat
    else:
        # For CSV input we do not compute per-condition stats (user requested overall-only)
        pass

    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
