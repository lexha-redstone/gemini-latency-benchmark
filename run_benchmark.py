#!/usr/bin/env python3
"""
Main entry point for running the Gemini API and Vertex AI benchmark.
"""

import asyncio
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.benchmark_runner import BenchmarkRunner


async def main():
    """Run the complete benchmark suite."""
    print("Gemini API & Vertex AI Performance Benchmark")
    print("=" * 50)
    print("Based on Artificial Analysis Methodology")
    print("=" * 50)
    
    # Initialize runner
    runner = BenchmarkRunner("performance-prompts.xlsx")
    
    try:
        # Print configuration
        runner.print_configuration()
        
        # Ask user what to run
        print("Select benchmark mode:")
        print("1. Full benchmark (Gemini API + Vertex AI)")
        print("2. Gemini API only")
        print("3. Vertex AI only")
        
        choice = input("\nEnter choice (1-3) or press Enter for full benchmark: ").strip()
        
        if choice == "2":
            print("\nRunning Gemini API benchmark only...")
            results = await runner.run_single_provider_benchmark("gemini")
        elif choice == "3":
            print("\nRunning Vertex AI benchmark only...")
            results = await runner.run_single_provider_benchmark("vertex")
        else:
            print("\nRunning full benchmark (all providers, all models)...")
            results = await runner.run_full_benchmark()
        
        # Generate and display report
        if results:
            print("\n" + "="*60)
            print("BENCHMARK RESULTS")
            print("="*60)
            
            report = runner.generate_report(results)
            print(report)
            
            # Save results
            filename = runner.save_results(results)
            print(f"\nResults saved to {filename}.*")
            
            # Generate comparison if both providers were tested
            comparison = runner.analyzer.compare_providers(results)
            if comparison and not ("error" in comparison):
                print("\nPROVIDER COMPARISON")
                print("-" * 30)
                for workload, comp in comparison.items():
                    print(f"{workload.replace('_tokens', ' tokens')}:")
                    print(f"  Fastest TTFT: {comp['fastest_ttft']}")
                    print(f"  Fastest Output: {comp['fastest_output']}")
                    print(f"  TTFT Ratio: {comp['ttft_ratio']:.2f}x")
                    print(f"  Speed Ratio: {comp['speed_ratio']:.2f}x")
                    print()
        else:
            print("No results were generated. Check the logs for errors.")
        
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")
    except Exception as e:
        print(f"Benchmark failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main()) 