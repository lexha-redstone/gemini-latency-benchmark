"""
Configuration module for Gemini benchmark.
Follows Artificial Analysis methodology.
"""

import os
from typing import Dict, List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = os.getenv("LOCATION", "us-central1")

# Benchmark Configuration - Following Artificial Analysis methodology
WORKLOAD_CONFIGS = {
    100: {
        "input_tokens": 100,
        "output_tokens": 300,
        "description": "100 input token workload (AA standard)"
    },
    1000: {
        "input_tokens": 1000,
        "output_tokens": 1000,
        "description": "1k input token workload (AA primary benchmark)"
    },
    10000: {
        "input_tokens": 10000,
        "output_tokens": 1500,
        "description": "10k input token workload (AA standard)"
    },
    100000: {
        "input_tokens": 100000,
        "output_tokens": 2000,
        "description": "100k input token workload (AA standard)"
    }
}

# Model Parameters (Following AA methodology)
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))  # Deterministic
TOP_P = float(os.getenv("TOP_P", "1.0"))

# Concurrency Levels (AA methodology)
CONCURRENT_REQUESTS = [int(x.strip()) for x in os.getenv("CONCURRENT_REQUESTS", "1,5,10").split(",")]

# AA Methodology Constants
AA_TARGET_OUTPUT_TOKENS = 100  # Standard output length for AA benchmarks
AA_WARMUP_REQUESTS = int(os.getenv("AA_WARMUP_REQUESTS", "3"))  # Warmup requests before measurement
AA_SAMPLE_SIZE = int(os.getenv("AA_SAMPLE_SIZE", "10"))  # Number of samples per test

# Thinking Mode Configuration
THINKING_MODE_ENABLED = os.getenv("THINKING_MODE_ENABLED", "false").lower() == "true"
THINKING_BUDGETS = {
    "none": None,  # No thinking mode
    "low": 4000,   # Low thinking budget
    "medium": 8000,  # Medium thinking budget
    "high": 16000,   # High thinking budget
    "max": 32000     # Maximum thinking budget
}

# Default thinking budget levels to test
DEFAULT_THINKING_LEVELS = ["none", "low", "medium", "high"]
THINKING_BUDGET_RANGE = [int(x.strip()) for x in os.getenv("THINKING_BUDGETS", "4000,8000,16000,32000").split(",")]

# Models to test - focused on Gemini 2.5 series only
MODELS = {
    "gemini": [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite-preview-06-17"
    ],
    "vertex": [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite-preview-06-17"
    ]
}

# Model display names for better reporting
MODEL_DISPLAY_NAMES = {
    "gemini-2.5-pro": "Gemini 2.5 Pro",
    "gemini-2.5-flash": "Gemini 2.5 Flash",
    "gemini-2.5-flash-lite-preview-06-17": "Gemini 2.5 Flash Lite (Preview)"
}

# Vertex AI region mapping per model
MODEL_REGIONS = {
    "gemini-2.5-pro": "us-central1",
    "gemini-2.5-flash": "us-central1",
    "gemini-2.5-flash-lite-preview-06-17": "global"
}

def get_output_tokens_for_workload(input_tokens: int) -> int:
    """Get the target output tokens for a given input token count."""
    return WORKLOAD_CONFIGS.get(input_tokens, {}).get("output_tokens", 100)

def get_available_models(provider: str) -> List[str]:
    """Get available models for a specific provider."""
    return MODELS.get(provider, [])

def get_model_display_name(model_id: str) -> str:
    """Get the display name for a model."""
    return MODEL_DISPLAY_NAMES.get(model_id, model_id)

def get_thinking_budget(level: str) -> int:
    """Get thinking budget for a specific level."""
    return THINKING_BUDGETS.get(level, None)

def get_thinking_levels() -> List[str]:
    """Get available thinking levels."""
    return list(THINKING_BUDGETS.keys())

def get_model_region(model_id: str) -> str:
    """Get the Vertex AI region for a specific model."""
    return MODEL_REGIONS.get(model_id, "us-central1")

def is_thinking_mode_supported(model_id: str) -> bool:
    """Check if model supports thinking mode."""
    # All Gemini 2.5 models support thinking mode
    thinking_supported_models = [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite-preview-06-17"
    ]
    return model_id in thinking_supported_models 