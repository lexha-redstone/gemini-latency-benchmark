import asyncio
from benchmark_core import BenchmarkCore, load_prompt
from benchmark_utils import save_raw_results, summarize_results, get_run_directory, save_responses
import pandas as pd
import os

# --- PARAMETERS ---
MODELS = [
    "gemini-3.5-flash", 
    "claude-opus-4-7", 
    "gemini-3-flash-preview", "gemini-3.1-flash-lite", "claude-opus-4-6", "claude-sonnet-4-6"
] # 
THINKING_LEVELS = ["minimal"] # "low", "medium", "high"
LOCATIONS = ["global", "us", "eu"]
TRIALS = 2 #10
PAYLOAD_TYPES = ["1k"] # , "2k", "5k", "10k", "50k", "100k"
CONCURRENCY = 1 #5 # Number of parallel requests to speed up testing
# ------------------

async def main():
    core = BenchmarkCore()
    run_dir = get_run_directory()
    
    # Pre-load prompts for each payload type
    prompts = {pt: load_prompt(pt) for pt in PAYLOAD_TYPES}
    
    tasks = []
    for pt in PAYLOAD_TYPES:
        prompt = prompts[pt]
        for model in MODELS:
            # Thinking levels and Locations are only varied for Gemini models
            is_gemini = "gemini" in model.lower()
            current_levels = THINKING_LEVELS if is_gemini else [None]
            current_locs = LOCATIONS if is_gemini else ["global"]
            
            for level in current_levels:
                for loc in current_locs:
                    for i in range(TRIALS):
                        config = {
                            "model": model,
                            "thinking_level": level,
                            "location": loc,
                            "prompt": prompt,
                            "payload_type": pt,
                            "trial": i + 1
                        }
                        tasks.append(config)
    
    print(f"Starting Basic Test: {len(tasks)} total requests...")
    
    results = []
    # Semi-parallel execution to respect rate limits
    for i in range(0, len(tasks), CONCURRENCY):
        batch = tasks[i : i + CONCURRENCY]
        batch_results = await asyncio.gather(*[core.execute_task(t) for t in batch])
        results.extend(batch_results)
        print(f"Completed {len(results)}/{len(tasks)} requests...")
        
        # Intermediate save
        save_raw_results(batch_results, "basic_test_raw", run_dir=run_dir)
        save_responses(batch_results, run_dir=run_dir)

    # Generate summary
    summary_df = summarize_results(results)
    summary_path = os.path.join(run_dir, "basic_test_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Basic Test Completed. Summary saved to {summary_path}")

if __name__ == "__main__":
    asyncio.run(main())
