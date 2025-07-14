"""
Main benchmark runner that coordinates all components.
"""

import asyncio
import logging
from typing import List, Optional, Dict
from datetime import datetime

from tqdm.asyncio import tqdm

from .base import BenchmarkResult, setup_logging
from .config import WORKLOAD_CONFIGS, CONCURRENT_REQUESTS, get_output_tokens_for_workload
from .prompt_generator import PromptGenerator
from .analyzer import ResultsAnalyzer
from .model_manager import ModelManager, ModelConfig


class BenchmarkRunner:
    """Main benchmark runner that coordinates all components."""
    
    def __init__(self, excel_file: str = "performance-prompts.xlsx", 
                 providers: List[str] = None, models: Dict[str, List[str]] = None):
        setup_logging()
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Initialize components
        self.prompt_generator = PromptGenerator(excel_file)
        self.model_manager = ModelManager()
        self.analyzer = ResultsAnalyzer()
        
        # Initialize models
        self.model_manager.initialize_models(providers, models)
        
        self.results: List[BenchmarkResult] = []
        
        self.logger.info("Benchmark runner initialized")
        self.model_manager.print_available_models()
    
    async def run_single_test(self, client, provider: str, model: str, prompt: str, 
                            input_tokens: int, target_output_tokens: int, 
                            concurrent_requests: int, thinking_budget: Optional[int] = None) -> BenchmarkResult:
        """Run a single benchmark test."""
        ttft, output_speed, output_tokens, error, thinking_info, response_content, thinking_content = await client.generate_response(
            prompt, target_output_tokens, thinking_budget
        )
        
        # Calculate total response time for 100 tokens (standardized metric)
        total_response_time = ttft + (100 / output_speed) if output_speed > 0 else ttft
        
        # Get accurate input token count from the client
        accurate_input_tokens = self._get_accurate_input_tokens(client, prompt)
        
        # Extract thinking information
        thinking_tokens = None
        thinking_time = None
        if thinking_info:
            thinking_tokens, thinking_time = thinking_info
        
        return BenchmarkResult(
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            target_output_tokens=target_output_tokens,
            ttft=ttft,
            output_speed=output_speed,
            total_response_time=total_response_time,
            concurrent_requests=concurrent_requests,
            timestamp=datetime.now(),
            actual_input_tokens=accurate_input_tokens,
            actual_output_tokens=output_tokens,
            thinking_budget=thinking_budget,
            thinking_tokens=thinking_tokens,
            thinking_time=thinking_time,
            error=error,
            response_content=response_content,
            thinking_content=thinking_content
        )
    
    def _get_accurate_input_tokens(self, client, prompt: str) -> Optional[int]:
        """Get accurate input token count from client."""
        if not hasattr(client, 'count_tokens_accurate'):
            return None
        
        try:
            return client.count_tokens_accurate(prompt)
        except Exception as e:
            self.logger.warning(f"Failed to get accurate input token count: {e}")
            return None
    
    async def run_concurrent_tests(self, client, provider: str, model: str, prompt: str,
                                 input_tokens: int, target_output_tokens: int,
                                 concurrent_requests: int, thinking_budget: Optional[int] = None) -> List[BenchmarkResult]:
        """Run multiple concurrent tests."""
        thinking_str = f", thinking budget: {thinking_budget}" if thinking_budget else ""
        self.logger.info(
            f"Running {concurrent_requests} concurrent tests for {provider} "
            f"({input_tokens} input tokens, {target_output_tokens} target output tokens{thinking_str})"
        )
        
        tasks = []
        for _ in range(concurrent_requests):
            task = self.run_single_test(
                client, provider, model, prompt, input_tokens, 
                target_output_tokens, concurrent_requests, thinking_budget
            )
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions and return valid results
        valid_results = []
        for result in results:
            if isinstance(result, BenchmarkResult):
                valid_results.append(result)
            else:
                self.logger.error(f"Test failed with exception: {result}")
        
        return valid_results
    
    async def run_provider_benchmarks(self, provider: str) -> List[BenchmarkResult]:
        """Run benchmarks for a specific provider with all its models."""
        self.logger.info(f"Starting {provider} benchmarks")
        results = []
        
        # Get all model configs for this provider
        model_configs = self.model_manager.get_model_configs(provider)
        
        if not model_configs:
            self.logger.warning(f"No models available for provider: {provider}")
            return results
        
        prompts = self.prompt_generator.get_all_workload_prompts()
        
        for config_key, model_config in model_configs.items():
            if model_config.client is None:
                self.logger.warning(f"Skipping {config_key} - client not available")
                continue
            
            self.logger.info(f"Testing model: {model_config.display_name}")
            
            for workload_size, prompt in prompts.items():
                target_output_tokens = get_output_tokens_for_workload(workload_size)
                actual_input_tokens = self.prompt_generator.token_counter.count_tokens(prompt)
                
                for concurrent in CONCURRENT_REQUESTS:
                    batch_results = await self.run_concurrent_tests(
                        model_config.client,
                        provider,
                        model_config.model_id,
                        prompt,
                        actual_input_tokens,
                        target_output_tokens,
                        concurrent
                    )
                    results.extend(batch_results)
                    
                    # Brief pause between batches
                    await asyncio.sleep(1)
        
        self.logger.info(f"Completed {provider} benchmarks: {len(results)} results")
        return results
    
    async def run_all_models_benchmark(self, provider: str) -> List[BenchmarkResult]:
        """Run benchmarks for all models of a specific provider."""
        return await self.run_provider_benchmarks(provider)
    
    async def run_full_benchmark(self) -> List[BenchmarkResult]:
        """Run the complete benchmark suite for all providers and models."""
        self.logger.info("Starting full benchmark suite")
        
        available_providers = self.model_manager.get_available_providers()
        working_models = self.model_manager.filter_working_models()
        
        self.logger.info(f"Testing {len(working_models)} models across {len(available_providers)} providers")
        
        all_results = []
        
        # Run benchmarks for each provider
        for provider in available_providers:
            try:
                provider_results = await self.run_provider_benchmarks(provider)
                all_results.extend(provider_results)
            except Exception as e:
                self.logger.error(f"{provider} benchmarks failed: {e}")
        
        self.results = all_results
        self.logger.info(f"Full benchmark completed: {len(all_results)} total results")
        
        return all_results
    
    async def run_single_provider_benchmark(self, provider: str) -> List[BenchmarkResult]:
        """Run benchmarks for a specific provider only."""
        if provider.lower() not in self.model_manager.get_available_providers():
            available = ", ".join(self.model_manager.get_available_providers())
            raise ValueError(f"Provider '{provider}' not available. Available providers: {available}")
        
        return await self.run_provider_benchmarks(provider.lower())
    
    async def run_thinking_mode_benchmark(self, thinking_level: str, providers: Optional[List[str]] = None) -> List[BenchmarkResult]:
        """Run benchmarks specifically for thinking mode with specified budget."""
        from .config import get_thinking_budget, is_thinking_mode_supported
        
        thinking_budget = get_thinking_budget(thinking_level)
        if thinking_budget is None and thinking_level != "none":
            raise ValueError(f"Invalid thinking level: {thinking_level}")
        
        self.logger.info(f"Starting thinking mode benchmark with level: {thinking_level}")
        
        # Use all providers if none specified
        if providers is None:
            providers = self.model_manager.get_available_providers()
        
        all_results = []
        prompts = self.prompt_generator.get_all_workload_prompts()
        
        for provider in providers:
            model_configs = self.model_manager.get_model_configs(provider)
            
            for config_key, model_config in model_configs.items():
                if model_config.client is None:
                    continue
                
                # Check if model supports thinking mode
                if thinking_budget is not None and not is_thinking_mode_supported(model_config.model_id):
                    self.logger.warning(f"Model {model_config.model_id} does not support thinking mode, skipping")
                    continue
                
                self.logger.info(f"Testing thinking mode with {model_config.display_name}")
                
                for workload_size, prompt in prompts.items():
                    target_output_tokens = get_output_tokens_for_workload(workload_size)
                    actual_input_tokens = self.prompt_generator.token_counter.count_tokens(prompt)
                    
                    # Run with reduced concurrency for thinking mode (more intensive)
                    concurrent_levels = [1, 2] if thinking_budget else CONCURRENT_REQUESTS
                    
                    for concurrent in concurrent_levels:
                        batch_results = await self.run_concurrent_tests(
                            model_config.client,
                            provider,
                            model_config.model_id,
                            prompt,
                            actual_input_tokens,
                            target_output_tokens,
                            concurrent,
                            thinking_budget
                        )
                        all_results.extend(batch_results)
                        
                        # Longer pause for thinking mode tests
                        await asyncio.sleep(2)
        
        self.results = all_results
        self.logger.info(f"Thinking mode benchmark completed: {len(all_results)} total results")
        
        return all_results
    
    def generate_report(self, results: Optional[List[BenchmarkResult]] = None) -> str:
        """Generate a formatted report from results."""
        if results is None:
            results = self.results
        
        return self.analyzer.generate_report(results)
    
    def save_results(self, results: Optional[List[BenchmarkResult]] = None, 
                    filename: Optional[str] = None) -> str:
        """Save results to files."""
        if results is None:
            results = self.results
        
        return self.analyzer.save_results(results, filename)
    
    def print_configuration(self) -> None:
        """Print the current benchmark configuration."""
        print("\n" + "=" * 60)
        print("BENCHMARK CONFIGURATION")
        print("=" * 60)
        print(f"Workload Configurations:")
        for workload_size, config in WORKLOAD_CONFIGS.items():
            print(f"  {config['description']}: {config['input_tokens']} → {config['output_tokens']} tokens")
        
        print(f"\nConcurrency Levels: {CONCURRENT_REQUESTS}")
        
        # Show available models per provider
        working_models = self.model_manager.filter_working_models()
        print(f"\nAvailable Models ({len(working_models)} total):")
        for provider in self.model_manager.get_available_providers():
            configs = self.model_manager.get_model_configs(provider)
            working_configs = {k: v for k, v in configs.items() if v.client is not None}
            print(f"  {provider.upper()}: {len(working_configs)}/{len(configs)} models working")
            for config in working_configs.values():
                print(f"    - {config.display_name} ({config.model_id})")
        
        print("=" * 60 + "\n")


async def main():
    """Main function for running benchmarks."""
    runner = BenchmarkRunner()
    
    try:
        # Print configuration
        runner.print_configuration()
        
        # Run full benchmark
        print("Starting comprehensive benchmark...")
        results = await runner.run_full_benchmark()
        
        # Generate and display report
        report = runner.generate_report(results)
        print("\n" + report)
        
        # Save results
        filename = runner.save_results(results)
        print(f"\nResults saved to {filename}.*")
        
        # Generate comparison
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
        
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")
    except Exception as e:
        logging.error(f"Benchmark failed: {e}")
        print(f"Benchmark failed: {e}")


if __name__ == "__main__":
    asyncio.run(main()) 