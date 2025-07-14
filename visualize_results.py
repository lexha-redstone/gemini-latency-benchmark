#!/usr/bin/env python3
"""
Visualization script for Gemini API and Vertex AI benchmark results.
"""

import argparse
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.visualization import create_visualizations


def main():
    """Main function for visualization script."""
    parser = argparse.ArgumentParser(description='Visualize benchmark results')
    parser.add_argument('results_file', help='Path to benchmark results JSON file')
    parser.add_argument('--output-dir', default='plots', help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Create visualizations using the reusable module
    create_visualizations(args.results_file, args.output_dir)


if __name__ == "__main__":
    main()