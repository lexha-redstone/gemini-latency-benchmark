"""
Reusable visualization utilities for benchmark results.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List


class BenchmarkVisualizer:
    """Reusable visualization class for benchmark results."""
    
    def __init__(self, style: str = "seaborn-v0_8", palette: str = "husl"):
        """Initialize visualizer with style settings."""
        plt.style.use(style)
        sns.set_palette(palette)
    
    def load_results(self, results_file: str) -> pd.DataFrame:
        """Load benchmark results from JSON file."""
        with open(results_file, 'r') as f:
            data = json.load(f)
        
        df = pd.DataFrame(data)
        # Filter out failed tests
        df = df[df['error'].isna()]
        return df
    
    def create_performance_comparison(self, df: pd.DataFrame, output_path: str) -> None:
        """Create performance comparison plots."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Gemini API vs Vertex AI Performance Comparison', fontsize=16)
        
        # TTFT by workload
        sns.boxplot(data=df, x='input_tokens', y='ttft', hue='provider', ax=axes[0,0])
        axes[0,0].set_title('Time to First Token by Workload Size')
        axes[0,0].set_xlabel('Input Tokens')
        axes[0,0].set_ylabel('TTFT (seconds)')
        axes[0,0].set_yscale('log')
        
        # Output speed by workload
        sns.boxplot(data=df, x='input_tokens', y='output_speed', hue='provider', ax=axes[0,1])
        axes[0,1].set_title('Output Speed by Workload Size')
        axes[0,1].set_xlabel('Input Tokens')
        axes[0,1].set_ylabel('Tokens per Second')
        
        # Total response time by workload
        sns.boxplot(data=df, x='input_tokens', y='total_response_time', hue='provider', ax=axes[1,0])
        axes[1,0].set_title('Total Response Time by Workload Size')
        axes[1,0].set_xlabel('Input Tokens')
        axes[1,0].set_ylabel('Total Response Time (seconds)')
        
        # Concurrent performance
        sns.boxplot(data=df, x='concurrent_requests', y='ttft', hue='provider', ax=axes[1,1])
        axes[1,1].set_title('TTFT vs Concurrent Requests')
        axes[1,1].set_xlabel('Concurrent Requests')
        axes[1,1].set_ylabel('TTFT (seconds)')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_metrics_heatmap(self, df: pd.DataFrame, output_path: str) -> None:
        """Create heatmap of median metrics."""
        metrics = ['ttft', 'output_speed', 'total_response_time']
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, metric in enumerate(metrics):
            pivot = df.pivot_table(values=metric, index='provider', columns='input_tokens', aggfunc='median')
            sns.heatmap(pivot, annot=True, fmt='.3f', cmap='viridis', ax=axes[i])
            axes[i].set_title(f'Median {metric.replace("_", " ").title()}')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_scaling_analysis(self, df: pd.DataFrame, output_path: str) -> None:
        """Create scaling analysis plots."""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # TTFT scaling
        for provider in df['provider'].unique():
            provider_data = df[df['provider'] == provider]
            workload_means = provider_data.groupby('input_tokens')['ttft'].median()
            axes[0].plot(workload_means.index, workload_means.values, marker='o', label=provider)
        
        axes[0].set_xlabel('Input Tokens')
        axes[0].set_ylabel('Median TTFT (seconds)')
        axes[0].set_title('TTFT Scaling with Input Size')
        axes[0].set_xscale('log')
        axes[0].set_yscale('log')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Output speed scaling
        for provider in df['provider'].unique():
            provider_data = df[df['provider'] == provider]
            workload_means = provider_data.groupby('input_tokens')['output_speed'].median()
            axes[1].plot(workload_means.index, workload_means.values, marker='o', label=provider)
        
        axes[1].set_xlabel('Input Tokens')
        axes[1].set_ylabel('Median Output Speed (tokens/s)')
        axes[1].set_title('Output Speed vs Input Size')
        axes[1].set_xscale('log')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_all_plots(self, df: pd.DataFrame, output_dir: str = "plots") -> None:
        """Create all visualization plots."""
        Path(output_dir).mkdir(exist_ok=True)
        
        self.create_performance_comparison(df, f'{output_dir}/performance_comparison.png')
        self.create_metrics_heatmap(df, f'{output_dir}/metrics_heatmap.png')
        self.create_scaling_analysis(df, f'{output_dir}/scaling_analysis.png')
        
        print(f"Plots saved to {output_dir}/ directory")
    
    def generate_summary_stats(self, df: pd.DataFrame) -> str:
        """Generate summary statistics as formatted string."""
        report = []
        report.append("=" * 60)
        report.append("BENCHMARK SUMMARY STATISTICS")
        report.append("=" * 60)
        
        for provider in df['provider'].unique():
            provider_data = df[df['provider'] == provider]
            report.append(f"\n{provider}:")
            report.append("-" * 30)
            
            for workload in sorted(df['input_tokens'].unique()):
                workload_data = provider_data[provider_data['input_tokens'] == workload]
                if not workload_data.empty:
                    report.append(f"\n{workload} tokens:")
                    report.append(f"  TTFT median: {workload_data['ttft'].median():.3f}s")
                    report.append(f"  TTFT 95th percentile: {workload_data['ttft'].quantile(0.95):.3f}s")
                    report.append(f"  Output speed median: {workload_data['output_speed'].median():.1f} tok/s")
                    report.append(f"  Samples: {len(workload_data)}")
        
        return "\n".join(report)
    
    def print_summary_stats(self, df: pd.DataFrame) -> None:
        """Print summary statistics."""
        print(self.generate_summary_stats(df))
    
    def process_results_file(self, results_file: str, output_dir: str = "plots") -> pd.DataFrame:
        """Complete processing pipeline for a results file."""
        df = self.load_results(results_file)
        
        if df.empty:
            print("No valid results found in the file.")
            return df
        
        print(f"Loaded {len(df)} benchmark results")
        print(f"Providers: {', '.join(df['provider'].unique())}")
        print(f"Workload sizes: {sorted(df['input_tokens'].unique())}")
        
        # Generate visualizations
        self.create_all_plots(df, output_dir)
        
        # Print summary statistics
        self.print_summary_stats(df)
        
        return df


def create_visualizations(results_file: str, output_dir: str = "plots") -> None:
    """Convenience function to create all visualizations."""
    visualizer = BenchmarkVisualizer()
    visualizer.process_results_file(results_file, output_dir)