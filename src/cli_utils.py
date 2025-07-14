"""
Shared CLI utilities for benchmark scripts.
"""

import asyncio
import sys
import traceback
from pathlib import Path
from typing import List, Optional, Dict, Any
from enum import Enum

from .benchmark_runner import BenchmarkRunner


class BenchmarkMode(Enum):
    """Benchmark execution modes."""
    FULL = "full"
    GEMINI_ONLY = "gemini"
    VERTEX_ONLY = "vertex"
    INTERACTIVE = "interactive"


class BenchmarkCLI:
    """Shared CLI functionality for benchmark scripts."""
    
    def __init__(self, excel_file: str = "performance-prompts.xlsx"):
        self.excel_file = excel_file
        self.runner: Optional[BenchmarkRunner] = None
    
    def setup_python_path(self) -> None:
        """Add src to Python path."""
        src_path = str(Path(__file__).parent.parent / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
    
    def print_header(self, title: str, subtitle: str = "Based on Artificial Analysis Methodology") -> None:
        """Print formatted header."""
        separator = "=" * len(title)
        print(f"\n{title}")
        print(separator)
        print(subtitle)
        print(separator)
    
    def initialize_runner(self) -> BenchmarkRunner:
        """Initialize benchmark runner."""
        if not self.runner:
            self.runner = BenchmarkRunner(self.excel_file)
        return self.runner
    
    def print_model_summary(self, runner: BenchmarkRunner) -> bool:
        """Print model summary and return True if models are available."""
        summary = runner.model_manager.get_model_summary()
        print(f"\nModel Summary:")
        print(f"  Total Models: {summary['total_models']}")
        print(f"  Working Models: {summary['working_models']}")
        print(f"  Failed Models: {summary['failed_models']}")
        
        if summary['working_models'] == 0:
            print("\nNo working models available. Please check your configuration and API access.")
            return False
        
        return True
    
    def get_interactive_choice(self) -> str:
        """Get user choice for interactive mode."""
        print("\nSelect benchmark mode:")
        print("1. Full benchmark (all providers, all models)")
        print("2. Gemini API only (all Gemini models)")
        print("3. Vertex AI only (all Vertex models)")
        print("4. Single provider with model selection")
        print("5. Thinking mode benchmark")
        
        return input("\nEnter choice (1-5) or press Enter for full benchmark: ").strip()
    
    def get_thinking_mode_choice(self) -> tuple[str, Optional[str]]:
        """Get thinking mode configuration from user."""
        from .config import get_thinking_levels, get_thinking_budget
        
        print("\nThinking Mode Configuration:")
        print("Available thinking levels:")
        levels = get_thinking_levels()
        for i, level in enumerate(levels, 1):
            budget = get_thinking_budget(level)
            budget_str = f" ({budget} tokens)" if budget else " (disabled)"
            print(f"  {i}. {level.title()}{budget_str}")
        
        choice = input(f"\nSelect thinking level (1-{len(levels)}): ").strip()
        try:
            level_idx = int(choice) - 1
            if 0 <= level_idx < len(levels):
                selected_level = levels[level_idx]
                
                # Ask for provider
                print("\nSelect provider for thinking mode:")
                print("1. Gemini API")
                print("2. Vertex AI") 
                print("3. Both providers")
                
                provider_choice = input("\nEnter choice (1-3): ").strip()
                provider_map = {"1": "gemini", "2": "vertex", "3": "both"}
                provider = provider_map.get(provider_choice, "both")
                
                return selected_level, provider
        except ValueError:
            pass
        
        return "none", None
    
    def get_provider_choice(self, runner: BenchmarkRunner) -> Optional[str]:
        """Get provider choice from user."""
        providers = runner.model_manager.get_available_providers()
        print(f"\nAvailable providers: {', '.join(providers)}")
        provider = input("Select provider: ").strip().lower()
        
        if provider not in providers:
            print(f"Invalid provider. Available: {', '.join(providers)}")
            return None
        
        return provider
    
    async def run_benchmark(self, mode: BenchmarkMode, provider: str = None, thinking_mode: str = None) -> List[Any]:
        """Run benchmark based on mode."""
        runner = self.initialize_runner()
        
        # If thinking mode is specified, use thinking mode benchmark
        if thinking_mode and thinking_mode != "none":
            providers_list = None
            if provider and provider != "both":
                providers_list = [provider]
            elif provider == "both":
                providers_list = None  # Use all providers
            
            print(f"\nRunning thinking mode benchmark with {thinking_mode} budget...")
            return await runner.run_thinking_mode_benchmark(thinking_mode, providers_list)
        
        if mode == BenchmarkMode.FULL:
            print("\nRunning full multi-model benchmark (all providers, all models)...")
            return await runner.run_full_benchmark()
        elif mode == BenchmarkMode.GEMINI_ONLY:
            print("\nRunning Gemini API multi-model benchmark...")
            return await runner.run_single_provider_benchmark("gemini")
        elif mode == BenchmarkMode.VERTEX_ONLY:
            print("\nRunning Vertex AI multi-model benchmark...")
            return await runner.run_single_provider_benchmark("vertex")
        elif mode == BenchmarkMode.INTERACTIVE and provider:
            print(f"\nRunning {provider} multi-model benchmark...")
            return await runner.run_single_provider_benchmark(provider)
        else:
            raise ValueError(f"Invalid benchmark mode: {mode}")
    
    def process_results(self, results: List[Any], filename_prefix: str) -> None:
        """Process and save benchmark results."""
        if not results:
            print("No results were generated. Check the logs for errors.")
            return
        
        runner = self.runner
        
        # Generate and display report
        print("\n" + "="*60)
        print("BENCHMARK RESULTS")
        print("="*60)
        
        report = runner.generate_report(results)
        print(report)
        
        # Save results
        filename = runner.save_results(results, filename_prefix)
        print(f"\nResults saved to {filename}.*")
    
    def generate_model_comparison(self, results: List[Any]) -> None:
        """Generate model performance comparison."""
        print("\nMODEL PERFORMANCE COMPARISON")
        print("-" * 40)
        
        # Group results by provider and model
        model_performance = {}
        for result in results:
            if result.error is None:
                key = f"{result.provider}:{result.model}"
                if key not in model_performance:
                    model_performance[key] = []
                model_performance[key].append(result)
        
        # Show summary per model
        for model_key, model_results in model_performance.items():
            if model_results:
                avg_ttft = sum(r.ttft for r in model_results) / len(model_results)
                avg_speed = sum(r.output_speed for r in model_results) / len(model_results)
                print(f"{model_key}:")
                print(f"  Avg TTFT: {avg_ttft:.3f}s")
                print(f"  Avg Speed: {avg_speed:.1f} tok/s")
                print(f"  Tests: {len(model_results)}")
                print()
    
    async def run_with_error_handling(self, benchmark_func) -> None:
        """Run benchmark function with proper error handling."""
        try:
            await benchmark_func()
        except KeyboardInterrupt:
            print("\nBenchmark interrupted by user.")
        except Exception as e:
            print(f"Benchmark failed: {e}")
            traceback.print_exc()


def create_simple_runner(title: str, mode: BenchmarkMode, filename_prefix: str):
    """Create a simple benchmark runner function."""
    async def run():
        cli = BenchmarkCLI()
        cli.print_header(title)
        
        runner = cli.initialize_runner()
        runner.print_configuration()
        
        if not cli.print_model_summary(runner):
            return
        
        results = await cli.run_benchmark(mode)
        cli.process_results(results, filename_prefix)
    
    return run


def create_interactive_runner(title: str):
    """Create an interactive benchmark runner function."""
    async def run():
        cli = BenchmarkCLI()
        cli.print_header(title)
        
        runner = cli.initialize_runner()
        runner.print_configuration()
        
        if not cli.print_model_summary(runner):
            return
        
        choice = cli.get_interactive_choice()
        
        if choice == "2":
            results = await cli.run_benchmark(BenchmarkMode.GEMINI_ONLY)
            filename_prefix = "gemini_benchmark_results"
        elif choice == "3":
            results = await cli.run_benchmark(BenchmarkMode.VERTEX_ONLY)
            filename_prefix = "vertex_benchmark_results"
        elif choice == "4":
            provider = cli.get_provider_choice(runner)
            if not provider:
                return
            results = await cli.run_benchmark(BenchmarkMode.INTERACTIVE, provider)
            filename_prefix = f"{provider}_benchmark_results"
        else:
            results = await cli.run_benchmark(BenchmarkMode.FULL)
            filename_prefix = "multi_model_benchmark_results"
        
        cli.process_results(results, filename_prefix)
        
        if choice in ["1", ""]:  # Full benchmark or default
            cli.generate_model_comparison(results)
    
    return run