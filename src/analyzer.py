"""
Results analyzer for benchmark data analysis and reporting.
"""

import json
import logging
from typing import List, Dict, Any
from datetime import datetime
from dataclasses import asdict

import pandas as pd
from tabulate import tabulate

from .base import BenchmarkResult


class ResultsAnalyzer:
    """Analyzes benchmark results and generates reports."""
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def analyze_results(self, results: List[BenchmarkResult]) -> Dict[str, Any]:
        """Analyze benchmark results and generate statistics."""
        if not results:
            return {"error": "No results to analyze"}
        
        valid_results = [r for r in results if r.error is None]
        if not valid_results:
            return {"error": "No successful results to analyze"}
        
        df = pd.DataFrame([asdict(r) for r in valid_results])
        analysis = self._analyze_by_provider_and_workload(df)
        analysis["overall"] = self._calculate_overall_stats(results, valid_results, df)
        
        return analysis
    
    def _analyze_by_provider_and_workload(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze results grouped by provider and workload."""
        analysis = {}
        
        for provider in df['provider'].unique():
            provider_data = df[df['provider'] == provider]
            analysis[provider] = {}
            
            for workload in df['input_tokens'].unique():
                workload_data = provider_data[provider_data['input_tokens'] == workload]
                
                if not workload_data.empty:
                    analysis[provider][f"{workload}_tokens"] = self._calculate_workload_metrics(workload_data)
        
        return analysis
    
    def _calculate_workload_metrics(self, workload_data: pd.DataFrame) -> Dict[str, float]:
        """Calculate metrics for a specific workload."""
        return {
            "median_ttft": float(workload_data['ttft'].median()),
            "median_output_speed": float(workload_data['output_speed'].median()),
            "median_total_response_time": float(workload_data['total_response_time'].median()),
            "p95_ttft": float(workload_data['ttft'].quantile(0.95)),
            "p95_output_speed": float(workload_data['output_speed'].quantile(0.95)),
            "success_rate": 100.0,  # Only successful results included
            "sample_count": len(workload_data),
            "avg_output_tokens": float(workload_data['output_tokens'].mean()),
            "target_output_tokens": workload_data['target_output_tokens'].iloc[0]
        }
    
    def _calculate_overall_stats(self, results: List[BenchmarkResult], 
                               valid_results: List[BenchmarkResult], 
                               df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate overall statistics."""
        return {
            "total_tests": len(results),
            "successful_tests": len(valid_results),
            "error_rate": (len(results) - len(valid_results)) / len(results) * 100,
            "providers_tested": list(df['provider'].unique()),
            "workloads_tested": sorted(df['input_tokens'].unique())
        }
    
    def generate_report(self, results: List[BenchmarkResult]) -> str:
        """Generate a formatted benchmark report."""
        analysis = self.analyze_results(results)
        
        if "error" in analysis:
            return f"Report generation failed: {analysis['error']}"
        
        report = []
        report.append("=" * 80)
        report.append("GEMINI API & VERTEX AI PERFORMANCE BENCHMARK REPORT")
        report.append("Based on Artificial Analysis Methodology")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total tests run: {analysis['overall']['total_tests']}")
        report.append(f"Successful tests: {analysis['overall']['successful_tests']}")
        report.append(f"Error rate: {analysis['overall']['error_rate']:.1f}%")
        report.append("")
        
        # Summary table
        table_data = []
        headers = [
            "Provider", 
            "Workload", 
            "Median TTFT (s)", 
            "Median Speed (tok/s)", 
            "P95 TTFT (s)", 
            "Avg Output Tokens",
            "Target Output Tokens",
            "Samples"
        ]
        
        for provider in analysis['overall']['providers_tested']:
            if provider in analysis:
                workloads = analysis[provider]
                for workload, metrics in workloads.items():
                    table_data.append([
                        provider,
                        workload.replace("_tokens", " tokens"),
                        f"{metrics['median_ttft']:.3f}",
                        f"{metrics['median_output_speed']:.1f}",
                        f"{metrics['p95_ttft']:.3f}",
                        f"{metrics['avg_output_tokens']:.0f}",
                        f"{metrics['target_output_tokens']:.0f}",
                        metrics['sample_count']
                    ])
        
        report.append("PERFORMANCE SUMMARY")
        report.append("-" * 40)
        report.append(tabulate(table_data, headers=headers, tablefmt="grid"))
        report.append("")
        
        # Detailed analysis
        for provider in analysis['overall']['providers_tested']:
            if provider in analysis:
                report.append(f"\n{provider.upper()} DETAILED RESULTS")
                report.append("-" * 40)
                
                workloads = analysis[provider]
                for workload, metrics in workloads.items():
                    report.append(f"\n{workload.replace('_tokens', ' tokens')}:")
                    report.append(f"  Time to First Token (median): {metrics['median_ttft']:.3f}s")
                    report.append(f"  Output Speed (median): {metrics['median_output_speed']:.1f} tokens/s")
                    report.append(f"  Total Response Time (median): {metrics['median_total_response_time']:.3f}s")
                    report.append(f"  TTFT 95th percentile: {metrics['p95_ttft']:.3f}s")
                    report.append(f"  Average Output Tokens: {metrics['avg_output_tokens']:.0f}")
                    report.append(f"  Target Output Tokens: {metrics['target_output_tokens']:.0f}")
                    report.append(f"  Success Rate: {metrics['success_rate']:.1f}%")
        
        # Error summary if any
        error_results = [r for r in results if r.error is not None]
        if error_results:
            report.append("\nERROR SUMMARY")
            report.append("-" * 40)
            error_counts = {}
            for result in error_results:
                error_type = result.error.split(':')[0] if ':' in result.error else result.error
                error_counts[error_type] = error_counts.get(error_type, 0) + 1
            
            for error_type, count in error_counts.items():
                report.append(f"  {error_type}: {count} occurrences")
        
        return "\n".join(report)
    
    def save_results(self, results: List[BenchmarkResult], filename: str = None) -> str:
        """Save results to JSON and CSV files."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"benchmark_results_{timestamp}"
        
        results_data = [asdict(r) for r in results]
        
        # Save files
        self._save_json(results_data, f"{filename}.json")
        self._save_csv(results_data, f"{filename}.csv")
        self._save_report(results, f"{filename}_report.txt")
        
        self.logger.info(f"Results saved to {filename}.*")
        return filename
    
    def _save_json(self, results_data: List[Dict], filepath: str) -> None:
        """Save results as JSON."""
        with open(filepath, "w") as f:
            json.dump(results_data, f, indent=2, default=str)
    
    def _save_csv(self, results_data: List[Dict], filepath: str) -> None:
        """Save results as CSV."""
        df = pd.DataFrame(results_data)
        df.to_csv(filepath, index=False)
    
    def _save_report(self, results: List[BenchmarkResult], filepath: str) -> None:
        """Save formatted report."""
        report = self.generate_report(results)
        with open(filepath, "w") as f:
            f.write(report)
    
    def compare_providers(self, results: List[BenchmarkResult]) -> Dict[str, Any]:
        """Compare performance between providers."""
        analysis = self.analyze_results(results)
        
        if "error" in analysis:
            return analysis
        
        comparison = {}
        providers = analysis['overall']['providers_tested']
        
        if len(providers) >= 2:
            for workload in analysis['overall']['workloads_tested']:
                workload_key = f"{workload}_tokens"
                comparison[workload_key] = {}
                
                # Get metrics for each provider
                provider_metrics = {}
                for provider in providers:
                    if provider in analysis and workload_key in analysis[provider]:
                        provider_metrics[provider] = analysis[provider][workload_key]
                
                # Compare metrics
                if len(provider_metrics) >= 2:
                    ttft_values = [metrics['median_ttft'] for metrics in provider_metrics.values()]
                    speed_values = [metrics['median_output_speed'] for metrics in provider_metrics.values()]
                    
                    comparison[workload_key] = {
                        "fastest_ttft": min(provider_metrics.keys(), 
                                          key=lambda p: provider_metrics[p]['median_ttft']),
                        "fastest_output": max(provider_metrics.keys(), 
                                            key=lambda p: provider_metrics[p]['median_output_speed']),
                        "ttft_ratio": max(ttft_values) / min(ttft_values) if min(ttft_values) > 0 else 0,
                        "speed_ratio": max(speed_values) / min(speed_values) if min(speed_values) > 0 else 0
                    }
        
        return comparison 