import time
import json
import numpy as np
import pandas as pd
from datetime import datetime
import os

def calculate_percentiles(data):
    if len(data) == 0:
        return {}
    return {
        "min": float(np.min(data)),
        "p50": float(np.percentile(data, 50)),
        "p90": float(np.percentile(data, 90)),
        "p95": float(np.percentile(data, 95)),
        "p99": float(np.percentile(data, 99)),
        "max": float(np.max(data))
    }

def get_run_directory():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("results", timestamp)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def save_raw_results(results, filename, run_dir="results"):
    os.makedirs(run_dir, exist_ok=True)
    with open(f"{run_dir}/{filename}.jsonl", "a", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

def save_responses(results, run_dir):
    responses_dir = os.path.join(run_dir, "responses")
    os.makedirs(responses_dir, exist_ok=True)
    for res in results:
        # Create a safe filename
        model_name = res.get("model", "unknown").replace("/", "_")
        loc = res.get("location", "global")
        pt = res.get("payload_type", "unknown")
        trial = res.get("trial", 1)
        level = res.get("thinking_level", "none")
        
        filename = f"{model_name}_{loc}_{level}_{pt}_trial{trial}.txt"
        filepath = os.path.join(responses_dir, filename)
        
        content = res.get("response_text", "")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

def summarize_results(results):
    if not results:
        return pd.DataFrame()
    
    df = pd.DataFrame(results)
    # Group by model, thinking_level, location, payload_type
    group_cols = ["model", "thinking_level", "location", "payload_type"]
    summary_list = []
    
    for keys, group in df.groupby(group_cols, dropna=False):
        stats = {
            "model": keys[0],
            "thinking_level": keys[1],
            "location": keys[2],
            "payload_type": keys[3],
            "count": len(group),
            "error_rate": (group["status_code"] != 200).mean()
        }
        
        # Latency metrics
        for col in ["ttft", "e2e_latency", "tps"]:
            if col in group.columns:
                valid_data = group[group["status_code"] == 200][col].dropna()
                p = calculate_percentiles(valid_data)
                for k, v in p.items():
                    stats[f"{col}_{k}"] = v
        
        # Token metrics
        for col in ["input_tokens", "output_tokens", "cached_tokens"]:
            if col in group.columns:
                valid_data = group[group["status_code"] == 200][col].dropna()
                p = calculate_percentiles(valid_data)
                for k, v in p.items():
                    stats[f"{col}_{k}"] = v
                    
        summary_list.append(stats)
        
    return pd.DataFrame(summary_list)
