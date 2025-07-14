#!/usr/bin/env python3
"""
Run Vertex AI benchmark only.
"""

import asyncio
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.cli_utils import create_simple_runner, BenchmarkMode


async def main():
    """Run Vertex AI benchmark only."""
    runner = create_simple_runner(
        "Vertex AI Performance Benchmark",
        BenchmarkMode.VERTEX_ONLY,
        "vertex_benchmark_results"
    )
    await runner()


if __name__ == "__main__":
    asyncio.run(main())