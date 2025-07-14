#!/usr/bin/env python3
"""
Run Gemini API benchmark only.
"""

import asyncio
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.cli_utils import create_simple_runner, BenchmarkMode


async def main():
    """Run Gemini API benchmark only."""
    runner = create_simple_runner(
        "Gemini API Performance Benchmark",
        BenchmarkMode.GEMINI_ONLY,
        "gemini_benchmark_results"
    )
    await runner()


if __name__ == "__main__":
    asyncio.run(main())