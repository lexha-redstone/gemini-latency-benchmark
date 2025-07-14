"""
Base classes and utilities for the benchmark system.
"""

import time
import logging
from datetime import datetime
from typing import Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod

try:
    from google import genai
    from google.genai.types import HttpOptions
    GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    GOOGLE_GENAI_AVAILABLE = False


@dataclass
class BenchmarkResult:
    """Stores benchmark results for a single test."""
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    target_output_tokens: int
    ttft: float  # Time to First Token
    output_speed: float  # Tokens per second
    total_response_time: float  # End-to-end time
    concurrent_requests: int
    timestamp: datetime
    actual_input_tokens: Optional[int] = None  # From usage metadata
    actual_output_tokens: Optional[int] = None  # From usage metadata
    total_tokens: Optional[int] = None  # From usage metadata
    thinking_budget: Optional[int] = None  # Thinking budget used
    thinking_tokens: Optional[int] = None  # Thinking tokens generated
    thinking_time: Optional[float] = None  # Time spent thinking
    error: Optional[str] = None
    response_content: Optional[str] = None  # Full response content
    thinking_content: Optional[str] = None  # Thinking content if available


class TokenCounter:
    """Token counting using Google GenAI SDK with fallback."""
    
    def __init__(self, model_name: str = "gemini-1.5-pro"):
        self.model_name = model_name
        # Use None - will be initialized by child classes with proper credentials
        self.client = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using Google GenAI SDK with fallback."""
        # This is a fallback implementation - actual clients should override
        # with their properly authenticated clients
        return len(text.split())


class BaseClient(ABC):
    """Abstract base class for LLM clients."""
    
    def __init__(self):
        self.token_counter = TokenCounter()
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    def get_model_name(self) -> str:
        """Get the current model name."""
        pass
    
    @abstractmethod
    def count_tokens_accurate(self, text: str) -> int:
        """Count tokens using provider's accurate method."""
        pass
    
    @abstractmethod
    async def generate_response(self, prompt: str, max_output_tokens: int, 
                              thinking_budget: Optional[int] = None) -> Tuple[float, float, int, Optional[str], Optional[Tuple[int, float]], Optional[str], Optional[str]]:
        """
        Generate response and measure performance metrics.
        
        Args:
            prompt: The input prompt
            max_output_tokens: Maximum output tokens
            thinking_budget: Optional thinking budget for reasoning
        
        Returns:
            Tuple of (ttft, output_speed, output_tokens, error, thinking_info, response_content, thinking_content)
            thinking_info is (thinking_tokens, thinking_time) if available
        """
        pass
    
    def calculate_metrics(self, start_time: float, first_token_time: Optional[float], 
                         end_time: float, full_response: str) -> Tuple[float, float, int]:
        """Calculate performance metrics from timing data."""
        ttft = first_token_time - start_time if first_token_time else 0
        total_time = end_time - start_time
        output_tokens = self.count_tokens_accurate(full_response)
        
        generation_time = max(total_time - ttft, 0.001)  # Avoid division by zero
        output_speed = output_tokens / generation_time if output_tokens > 0 else 0
        
        return ttft, output_speed, output_tokens


def setup_logging(log_file: str = "benchmark.log") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    ) 