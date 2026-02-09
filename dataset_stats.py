import statistics
import numpy as np
import pandas as pd
import json
from datetime import timedelta
from src.sim import load_dataset

def query_length_mean(df):
    """
    Calculate the mean length of queries in the dataset, excluding duplicates. RESULT: 7.75 (7.79 including duplicates)
    """
    df = df.copy()
    print("--- Query length ---")
    # Drop duplicate queries
    df = df.drop_duplicates(subset=["query"])
    # Word count in query col
    df["word_count"] = df["query"].str.split().str.len()

    # Calc mean of word count
    mean_word_count = df["word_count"].mean()

    print("Word count mean in 'query' (dropping duplicates):", mean_word_count)

    
def queries_per_user(df):
    df = df.copy()
    print("--- Queries per user ---")
    # Número de queries únicas por usuario
    queries_per_user = (
        df.groupby("user_id")["query"]
        .nunique()
    )

    mean_queries_per_user = queries_per_user.mean()

    print("Mean number of different queries per user:", mean_queries_per_user)
    print("Median:", queries_per_user.median())
    print("Min:", queries_per_user.min())
    print("Max:", queries_per_user.max())
    print("Percentiles:", queries_per_user.quantile([0.25, 0.5, 0.75, 0.9]))

def count_search_sessions(df, inactivity_minutes: int = 30, save_path: str = "data_out/search_sessions_counts.json"):
    """
    Count search sessions in a DataFrame of search results.

    A search session is all queries from the user's first query until their last query,
    with a new session started when the gap between consecutive queries exceeds
    `inactivity_minutes`.

    The function is robust to either `created_at_search` or `created_at` timestamp
    column names and will deduplicate events by `(user_id, timestamp, query)` when
    possible.

    Returns the summary dict and also writes it to `save_path`.
    """
    df = df.copy()
    print("--- Search session stats ---")

    # Choose timestamp column
    if "created_at_search" in df.columns:
        ts_col = "created_at_search"
    elif "created_at" in df.columns:
        ts_col = "created_at"
    else:
        raise KeyError("DataFrame must contain 'created_at_search' or 'created_at' column")

    # Ensure datetime
    df[ts_col] = pd.to_datetime(df[ts_col])

    # Deduplicate query events; include `condition` if present so we don't mix conditions
    if "condition" in df.columns:
        if "query" in df.columns:
            events = df[["condition", "user_id", ts_col, "query"]].drop_duplicates()
        else:
            events = df[["condition", "user_id", ts_col]].drop_duplicates()
        # Sort by condition, user and time
        events = events.sort_values(["condition", "user_id", ts_col])

        threshold = pd.Timedelta(minutes=inactivity_minutes)

        # Keep per-session lengths aggregated overall and per-condition
        sessions_per_user = {}
        sessions_per_condition = {}
        session_lengths_overall = []
        session_lengths_per_condition = {}

        for (condition, user), grp in events.groupby(["condition", "user_id"]):
            grp = grp.sort_values(ts_col)
            # iterate rows to split sessions by inactivity threshold
            prev_t = None
            cur_len = 0
            lengths = []
            for _, row in grp.iterrows():
                t = row[ts_col]
                if prev_t is None:
                    cur_len = 1
                else:
                    if (t - prev_t) > threshold:
                        lengths.append(cur_len)
                        cur_len = 1
                    else:
                        cur_len += 1
                prev_t = t
            if prev_t is not None:
                lengths.append(cur_len)

            # record
            key = f"{condition}|{user}"
            sessions_per_user[key] = int(len(lengths))
            sessions_per_condition[condition] = sessions_per_condition.get(condition, 0) + len(lengths)

            # extend session length lists
            session_lengths_overall.extend(lengths)
            session_lengths_per_condition.setdefault(condition, []).extend(lengths)
    else:
        print("No 'condition' column found)")

    total_sessions = int(sum(sessions_per_user.values()))
    total_queries = int(len(events))
    num_users = int(len(sessions_per_user))

    # Save a small sample of per-user counts to avoid huge JSONs
    sample = dict(list(sessions_per_user.items())[:20])

    # Build distribution of session lengths (number of queries per session)
    from collections import Counter

    overall_counter = Counter(session_lengths_overall)
    overall_dist = {str(k): int(v) for k, v in sorted(overall_counter.items())}

    per_condition_dist = {}
    for cond, lengths in session_lengths_per_condition.items():
        c = Counter(lengths)
        per_condition_dist[str(cond)] = {str(k): int(v) for k, v in sorted(c.items())}

    out = {
        "total_queries": total_queries,
        "num_users": num_users,
        "total_sessions": total_sessions,
        "inactivity_minutes": inactivity_minutes,
        "sessions_per_user_sample": sample,
        "session_length_distribution": overall_dist,
        "session_length_distribution_per_condition": per_condition_dist,
    }

    print(f"Total queries (events): {total_queries}")
    print(f"Users: {num_users}")
    print(f"Total sessions: {total_sessions}")
    print("Session length distribution (queries per session):")
    for length, count in overall_dist.items():
        print(f"  {length} queries: {count} sessions")

    return out

_, df = load_dataset()
query_length_mean(df)
count_search_sessions(df)
queries_per_user(df)
