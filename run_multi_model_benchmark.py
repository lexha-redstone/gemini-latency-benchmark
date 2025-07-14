#!/usr/bin/env python3
"""
Run benchmarks across multiple models for both Gemini API and Vertex AI.
"""

import asyncio
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.cli_utils import create_interactive_runner


async def main():
    """Run multi-model benchmark."""
    runner = create_interactive_runner("Multi-Model Gemini API & Vertex AI Benchmark")
    await runner()


if __name__ == "__main__":
    asyncio.run(main())