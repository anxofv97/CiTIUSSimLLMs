#!/usr/bin/env python3
"""
Compute click and stopping statistics from ground-truth CSV and simulated JSONs.

CSV implementation is provided. JSON handling is left as a placeholder
for the user to adapt their simulated-output format.

Outputs a JSON with overall statistics:
- total_queries
- mean_clicks_per_query
- mean_unique_domains_clicked_per_query
- mean_stopping_point

"""
import argparse
import json
import sys
from collections import defaultdict
from urllib.parse import urlparse
import os
try:
    import tldextract
    _HAVE_TLDEXTRACT = True
except Exception:
    tldextract = None
    _HAVE_TLDEXTRACT = False

import pandas as pd

def is_visited(val: object) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip().lower()
    return s in ("true", "1", "t", "yes")


def domain_from_url(u: str) -> str:
    try:
        parsed = urlparse(u)
        host = parsed.netloc.lower()
        # remove port if present
        if ':' in host:
            host = host.split(':', 1)[0]
        # remove common www prefix
        if host.startswith("www."):
            host = host[4:]
        # prefer tldextract registered domain when available
        if _HAVE_TLDEXTRACT:
            try:
                reg = tldextract.extract(host).registered_domain
                if reg:
                    return reg.lower()
            except Exception:
                pass
        # fallback: use the last two labels as a heuristic
        parts = host.split('.')
        if len(parts) >= 2:
            return '.'.join(parts[-2:])
        return host
    except Exception:
        return ""


def load_newsguard_scores(scores_path="data_aux/overall_bias.csv"):
    scores = {}
    try:
        if not os.path.exists(scores_path):
            return scores
        df_scores = pd.read_csv(scores_path, sep=';')
        for _, r in df_scores.iterrows():
            dom = str(r.get('domain', '')).lower().replace('www.', '')
            ng = r.get('newsguard')
            if pd.isna(dom) or pd.isna(ng):
                continue
            try:
                ngf = float(str(ng).replace(',', '.'))
            except Exception:
                continue
            scores[dom] = ngf
    except Exception:
        return {}
    return scores


def compute_stats_from_sessions(sessions):
    """Compute aggregated stats from a list of session-like dicts.

    Each session dict may contain:
    - 'visited': list of ints/bools indicating clicks
    - 'urls': list of URLs aligned with 'visited'
    - 'positions': list of position values aligned with 'visited'

    Returns a dict with generic keys (useful for both CSV and JSON flows).
    """
    def mean(xs):
        return float(pd.Series(xs).mean()) if xs else 0.0

    clicks_per_session = []
    unique_domains_per_session = []
    stopping_per_session = []
    clicked_domains_set = set()
    scores_map = load_newsguard_scores()
    newsguard_means_per_session = []
    all_clicked_ngs = []
    total_clicked_urls = 0
    total_matched_newsguard = 0

    for s in sessions:
        raw_visited = s.get("visited") or []
        try:
            visited = [int(x) for x in raw_visited]
        except Exception:
            visited = [1 if str(x).strip().lower() in ("true", "1", "t", "yes") else 0 for x in raw_visited]
            
        clicks = sum(visited)
        clicks_per_session.append(clicks)

        urls = s.get("urls") or []
        domains = set()
        ngs = []
        
        for idx, u in enumerate(urls):
            was_clicked = bool(visited[idx]) if idx < len(visited) else False
            if not was_clicked:
                continue
            
            total_clicked_urls += 1
            if not u:
                continue
                
            d = domain_from_url(str(u))
            if not d:
                continue
                
            domains.add(d)
            clicked_domains_set.add(d)
            
            d_simple = d.replace('www.', '')
            if d_simple in scores_map:
                ngs.append(scores_map[d_simple])
                all_clicked_ngs.append(scores_map[d_simple])
                total_matched_newsguard += 1
                
        unique_domains_per_session.append(len(domains))
        if ngs:
            newsguard_means_per_session.append(float(pd.Series(ngs).mean()))

        positions = s.get("positions") or []
        last_idx = None
        for idx in range(len(visited)-1, -1, -1):
            if visited[idx] == 1:
                last_idx = idx
                break
                
        if last_idx is None:
            stopping = 0
        elif positions and len(visited) == len(positions):
            try:
                stopping = int(positions[last_idx])
            except Exception:
                stopping = last_idx + 1
        else:
            stopping = last_idx + 1

        stopping_per_session.append(stopping)

    clicked_domains_list = sorted(clicked_domains_set)
    clicked_domains_newsguard = {}
    for d in clicked_domains_list:
        d_simple = d.replace('www.', '')
        if d_simple in scores_map:
            try:
                clicked_domains_newsguard[d] = round(float(scores_map[d_simple]), 4)
            except Exception:
                clicked_domains_newsguard[d] = scores_map[d_simple]

    total_clicks = int(sum(clicks_per_session)) if clicks_per_session else 0
    sessions_with_no_clicks = int(sum(1 for c in clicks_per_session if c == 0))
    total_unique_domains_clicked = len(clicked_domains_list)

    result = {
        # Overall volume
        "total_sessions": int(len(sessions)),
        "total_clicks": total_clicks,
        "total_unique_domains_clicked": total_unique_domains_clicked,
        "sessions_with_no_clicks": sessions_with_no_clicks,

        # Means
        "mean_clicks_per_session": round(mean(clicks_per_session), 4),
        "mean_unique_domains_clicked_per_session": round(mean(unique_domains_per_session), 4),
        "mean_stopping_point": round(mean(stopping_per_session), 4),
        # Median
        "median_clicks_per_session": float(pd.Series(clicks_per_session).median()) if clicks_per_session else 0.0,
        "median_unique_domains_per_session": float(pd.Series(unique_domains_per_session).median()) if unique_domains_per_session else 0.0,

        # Credibility & NewsGuard
        "newsguard": {
            "mean_clicked_newsguard_score": round(float(pd.Series(newsguard_means_per_session).mean()) if newsguard_means_per_session else 0.0, 4),
            "pct_newsguard_score_present_in_clicked": round((total_matched_newsguard / total_clicked_urls) * 100.0, 4) if total_clicked_urls > 0 else 0.0,
            "clicked_domains_newsguard": clicked_domains_newsguard
        },

        # Domain distribution
        "clicked_domains": clicked_domains_list
    }

    return result

def compute_from_csv(path: str):
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception as e:
        print(f"Error reading CSV: {e}", file=sys.stderr)
        sys.exit(1)

    required = {"query", "position", "url", "visited"}
    if not required.issubset(set(df.columns)):
        print(f"CSV missing required columns: {required - set(df.columns)}", file=sys.stderr)
        sys.exit(1)

    df = df.copy()
    df["visited_bool"] = df["visited"].apply(is_visited)
    # safe numeric position
    df["position_num"] = pd.to_numeric(df["position"], errors="coerce").fillna(0).astype(int)

    # transform grouped rows into session-like dicts (one per query)
    sessions = []
    grouped = df.groupby("query")
    for q, group in grouped:
        # sort by position
        grp = group.sort_values("position_num")
        visited = [1 if v else 0 for v in grp["visited_bool"].tolist()]
        urls = grp["url"].fillna("").astype(str).tolist()
        positions = grp["position_num"].tolist()
        sess = {"visited": visited, "urls": urls, "positions": positions, "query": q}
        sessions.append(sess)

    return compute_stats_from_sessions(sessions)

def compute_from_json(path: str):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            j = json.load(f)
    except Exception as e:
        print(f"Error reading JSON: {e}", file=sys.stderr)
        sys.exit(1)

    # Always prefer `y_pred` when reading JSON: predictions must be
    # aligned with the session metadata (`sessions`) so we can compute
    # clicks/positions/domains from the predicted `visited` arrays.
    runs = j if isinstance(j, dict) else {}
    sessions = []
    for ts, run_content in runs.items():
        if not isinstance(run_content, dict):
            continue
        preds_by_condition = run_content.get("preds") or run_content.get("predictions")
        if not preds_by_condition:
            continue
        # preds_by_condition: {condition: {mode: {"y_true":..., "y_pred":..., "sessions": [...]}}}
        for condition, preds in preds_by_condition.items():
            if not isinstance(preds, dict):
                continue
            for mode, data in preds.items():
                if not isinstance(data, dict):
                    continue
                pred_list = data.get("y_pred")
                if not (pred_list and isinstance(pred_list, list)):
                    continue
                template = data.get("sessions") or []
                for idx, pred in enumerate(pred_list):
                    sess = {}
                    # Build `visited` from y_pred. Accept lists, dicts with `visited`, or scalar ints/bools.
                    if isinstance(pred, list):
                        visited = []
                        for x in pred:
                            try:
                                visited.append(int(x))
                            except Exception:
                                visited.append(1 if str(x).strip().lower() in ("true", "1", "t", "yes") else 0)
                        sess["visited"] = visited
                    elif isinstance(pred, dict) and "visited" in pred:
                        sess["visited"] = pred.get("visited")
                    else:
                        try:
                            v = int(pred)
                            sess["visited"] = [v]
                        except Exception:
                            sess["visited"] = [1 if str(pred).strip().lower() in ("true", "1", "t", "yes") else 0]

                    # copy metadata (urls/positions) from template if present
                    if idx < len(template) and isinstance(template[idx], dict):
                        sess["urls"] = template[idx].get("urls")
                        sess["positions"] = template[idx].get("positions")
                        # also copy identifiers if useful (session_id, query)
                        for k in ("session_id", "query"):
                            if k in template[idx]:
                                sess[k] = template[idx][k]
                    sessions.append(sess)
        if sessions:
            break

    if not sessions:
        raise NotImplementedError(
            "JSON does not contain 'y_pred' lists under 'preds' -> <condition> -> <mode>."
        )

    return compute_stats_from_sessions(sessions)

def main():
    parser = argparse.ArgumentParser(description="Compute click & stopping stats from CSV or simulated JSON.")
    parser.add_argument("-i", "--input", default="data_aux/search_results.csv", help="Path to input CSV (ground-truth) or JSON (simulated)")
    parser.add_argument("-o", "--output", help="Optional output JSON file to save results")
    args = parser.parse_args()

    input_path = args.input
    if input_path.lower().endswith(".json"):
        try:
            res = compute_from_json(input_path)
        except NotImplementedError as e:
            print(str(e), file=sys.stderr)
            sys.exit(2)
    else:
        res = compute_from_csv(input_path)

    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
