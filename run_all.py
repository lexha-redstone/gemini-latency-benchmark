import subprocess
import os

def run_script(script_name):
    print(f"\n{'='*20}")
    print(f"Executing {script_name}...")
    print(f"{'='*20}\n")
    try:
        subprocess.run(["python3", script_name], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error executing {script_name}: {e}")

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    
    # You can choose to run one or both
    run_script("test_basic.py")
    run_script("test_advanced.py")
    
    print("\nAll benchmark runs completed. Check the 'results/' directory for data.")
