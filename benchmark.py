#!/usr/bin/env python3
"""
Unified CLI interface for Gemini API and Vertex AI benchmarks.
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.cli_utils import BenchmarkCLI, BenchmarkMode


async def main():
    """Main CLI interface."""
    parser = argparse.ArgumentParser(description="Gemini API & Vertex AI Benchmark Tool")
    parser.add_argument(
        "--mode", 
        choices=["full", "gemini", "vertex", "interactive"],
        default="interactive",
        help="Benchmark mode (default: interactive)"
    )
    parser.add_argument(
        "--provider",
        help="Specific provider to benchmark (used with --mode interactive)"
    )
    parser.add_argument(
        "--excel-file",
        default="performance-prompts.xlsx",
        help="Excel file with prompts (default: performance-prompts.xlsx)"
    )
    parser.add_argument(
        "--thinking-mode",
        choices=["none", "low", "medium", "high", "max"],
        help="Enable thinking mode with specified budget level"
    )
    parser.add_argument(
        "--thinking-budgets",
        nargs="+",
        help="Custom thinking budgets to test (space-separated list)"
    )
    
    args = parser.parse_args()
    
    cli = BenchmarkCLI(args.excel_file)
    
    if args.mode == "interactive":
        cli.print_header("Multi-Model Gemini API & Vertex AI Benchmark")
        
        runner = cli.initialize_runner()
        runner.print_configuration()
        
        if not cli.print_model_summary(runner):
            return
        
        choice = cli.get_interactive_choice()
        
        if choice == "2":
            mode = BenchmarkMode.GEMINI_ONLY
            filename_prefix = "gemini_benchmark_results"
        elif choice == "3":
            mode = BenchmarkMode.VERTEX_ONLY
            filename_prefix = "vertex_benchmark_results"
        elif choice == "4":
            provider = cli.get_provider_choice(runner)
            if not provider:
                return
            mode = BenchmarkMode.INTERACTIVE
            filename_prefix = f"{provider}_benchmark_results"
            args.provider = provider
        elif choice == "5":
            thinking_level, thinking_provider = cli.get_thinking_mode_choice()
            if thinking_level == "none":
                print("No thinking mode selected. Exiting.")
                return
            
            print(f"\nRunning thinking mode benchmark with {thinking_level} budget...")
            # For thinking mode, we'll use a special mode
            mode = BenchmarkMode.FULL if thinking_provider == "both" else BenchmarkMode.GEMINI_ONLY if thinking_provider == "gemini" else BenchmarkMode.VERTEX_ONLY
            filename_prefix = f"thinking_{thinking_level}_benchmark_results"
            args.thinking_mode = thinking_level
            args.provider = thinking_provider if thinking_provider != "both" else None
        else:
            mode = BenchmarkMode.FULL
            filename_prefix = "multi_model_benchmark_results"
    else:
        # Direct mode selection
        mode_map = {
            "full": (BenchmarkMode.FULL, "Multi-Model Gemini API & Vertex AI Benchmark", "multi_model_benchmark_results"),
            "gemini": (BenchmarkMode.GEMINI_ONLY, "Gemini API Performance Benchmark", "gemini_benchmark_results"),
            "vertex": (BenchmarkMode.VERTEX_ONLY, "Vertex AI Performance Benchmark", "vertex_benchmark_results")
        }
        
        benchmark_mode, title, filename_prefix = mode_map[args.mode]
        cli.print_header(title)
        
        runner = cli.initialize_runner()
        runner.print_configuration()
        
        if not cli.print_model_summary(runner):
            return
        
        mode = benchmark_mode
    
    # Run benchmark with thinking mode support
    thinking_mode = getattr(args, 'thinking_mode', None)
    results = await cli.run_benchmark(mode, args.provider, thinking_mode)
    cli.process_results(results, filename_prefix)
    
    # Generate comparison for full benchmarks
    if mode == BenchmarkMode.FULL:
        cli.generate_model_comparison(results)


if __name__ == "__main__":
    asyncio.run(main())