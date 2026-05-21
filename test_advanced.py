import asyncio
import time
from benchmark_core import BenchmarkCore, load_prompt
from benchmark_utils import save_raw_results, summarize_results, get_run_directory, save_responses
import pandas as pd
import os
from datetime import datetime, timedelta

# --- PARAMETERS ---
MODELS = ["gemini-3.5-flash", "claude-opus-4-7"]
THINKING_LEVEL = "medium"
LOCATIONS = ["global", "us"]
PAYLOAD_TYPES = ["1k", "10k", "100k"]
ENDURANCE_DURATION_MINS = 1
ENDURANCE_INTERVAL_SEC = 30
QPS_STEPS = [1, 2, 5]
# ------------------

async def run_endurance_test(core, run_dir):
    all_results = []
    for pt in PAYLOAD_TYPES:
        print(f"Starting Endurance Test for {pt} payload, {ENDURANCE_DURATION_MINS} minutes...")
        end_time = datetime.now() + timedelta(minutes=ENDURANCE_DURATION_MINS)
        prompt = load_prompt(pt)
        
        trial_counter = 0
        while datetime.now() < end_time:
            batch_tasks = []
            trial_counter += 1
            for model in MODELS:
                is_gemini = "gemini" in model.lower()
                current_locs = LOCATIONS if is_gemini else ["global"]
                current_thinking = THINKING_LEVEL if is_gemini else None
                for loc in current_locs:
                    config = {
                        "model": model,
                        "thinking_level": current_thinking,
                        "location": loc,
                        "prompt": prompt,
                        "payload_type": f"endurance_{pt}",
                        "trial": trial_counter
                    }
                    batch_tasks.append(core.execute_task(config))
            
            batch_results = await asyncio.gather(*batch_tasks)
            all_results.extend(batch_results)
            save_raw_results(batch_results, "endurance_test_raw", run_dir=run_dir)
            save_responses(batch_results, run_dir=run_dir)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Endurance batch ({pt}) completed.")
            if datetime.now() < end_time:
                await asyncio.sleep(ENDURANCE_INTERVAL_SEC)
    
    return all_results

async def run_concurrency_test(core, run_dir):
    print("Starting Concurrency (QPS) Test...")
    all_results = []
    
    for pt in PAYLOAD_TYPES:
        print(f"Payload Type: {pt}")
        prompt = load_prompt(pt)
        for qps in QPS_STEPS:
            print(f"  Testing QPS: {qps}")
            # Send 'qps' requests every second for 10 seconds
            for tick in range(10):
                start_tick = time.perf_counter()
                batch_tasks = []
                model = MODELS[0]
                is_gemini = "gemini" in model.lower()
                loc = "us" if is_gemini else "global"
                
                for i in range(qps):
                    config = {
                        "model": model,
                        "thinking_level": THINKING_LEVEL if is_gemini else None,
                        "location": loc,
                        "prompt": prompt,
                        "payload_type": f"qps_{qps}_{pt}",
                        "trial": f"tick{tick}_n{i}"
                    }
                    batch_tasks.append(core.execute_task(config))
                
                batch_results = await asyncio.gather(*batch_tasks)
                all_results.extend(batch_results)
                save_raw_results(batch_results, "concurrency_test_raw", run_dir=run_dir)
                save_responses(batch_results, run_dir=run_dir)
                
                elapsed = time.perf_counter() - start_tick
                await asyncio.sleep(max(0, 1.0 - elapsed))
            
    return all_results

async def run_payload_test(core, run_dir):
    print("Starting Workload Payload Test (All Payloads)...")
    all_results = []
    
    for pt in PAYLOAD_TYPES:
        print(f"Testing Payload: {pt}")
        prompt = load_prompt(pt)
        batch_tasks = []
        for model in MODELS:
            is_gemini = "gemini" in model.lower()
            for i in range(5): # 5 trials per payload
                config = {
                    "model": model,
                    "thinking_level": THINKING_LEVEL if is_gemini else None,
                    "location": "global",
                    "prompt": prompt,
                    "payload_type": f"workload_{pt}",
                    "trial": i + 1
                }
                batch_tasks.append(core.execute_task(config))
        
        batch_results = await asyncio.gather(*batch_tasks)
        all_results.extend(batch_results)
        save_raw_results(batch_results, "payload_test_raw", run_dir=run_dir)
        save_responses(batch_results, run_dir=run_dir)
        
    return all_results

async def main():
    core = BenchmarkCore()
    run_dir = get_run_directory()
    
    # Run tests
    endurance_res = await run_endurance_test(core, run_dir)
    concurrency_res = await run_concurrency_test(core, run_dir)
    payload_res = await run_payload_test(core, run_dir)
    
    total_results = endurance_res + concurrency_res + payload_res
    summary_df = summarize_results(total_results)
    summary_path = os.path.join(run_dir, "advanced_test_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Advanced Tests Completed. Summary saved to {summary_path}")

if __name__ == "__main__":
    asyncio.run(main())
