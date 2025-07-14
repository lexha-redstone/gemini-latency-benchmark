"""
Unified Google GenAI client for performance benchmarking.
Supports both Gemini Developer API and Vertex AI via unified google.genai SDK.
"""

import os
import time
from typing import Optional, Tuple

try:
    from google import genai
    from google.genai.types import HttpOptions
    from google.genai import types
    GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    GOOGLE_GENAI_AVAILABLE = False

from .base import BaseClient
from .config import GEMINI_API_KEY, PROJECT_ID, TEMPERATURE, TOP_P, get_model_display_name, get_model_region


class UnifiedClient(BaseClient):
    """Unified client for both Gemini API and Vertex AI using google.genai SDK."""
    
    def __init__(self, model_name: str = "gemini-1.5-pro", use_vertex: bool = False):
        super().__init__()
        self.model_name = model_name
        self.use_vertex = use_vertex
        self.client = self._initialize_client()
        
        display_name = get_model_display_name(model_name)
        provider = "Vertex AI" if use_vertex else "Gemini API"
        self.logger.info(f"Initialized {provider} client: {display_name} ({model_name})")
    
    def _initialize_client(self) -> Optional[genai.Client]:
        """Initialize the unified Google GenAI client."""
        if not GOOGLE_GENAI_AVAILABLE:
            raise ImportError("google-genai package not available")
        
        try:
            if self.use_vertex:
                # Vertex AI configuration with model-specific region
                if not PROJECT_ID:
                    raise ValueError("PROJECT_ID must be set for Vertex AI")
                
                model_region = get_model_region(self.model_name)
                
                # Set environment variables for Vertex AI
                os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
                os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID
                os.environ["GOOGLE_CLOUD_LOCATION"] = model_region
                
                return genai.Client(
                    vertexai=True,
                    project=PROJECT_ID,
                    location=model_region,
                )
            else:
                # Gemini API configuration
                if not GEMINI_API_KEY:
                    raise ValueError("GEMINI_API_KEY must be set for Gemini API")
                
                return genai.Client(
                    api_key=GEMINI_API_KEY,
                )
        except Exception as e:
            self.logger.error(f"Failed to initialize client: {e}")
            raise
    
    def get_model_name(self) -> str:
        """Get the current model name."""
        return self.model_name
    
    def count_tokens_accurate(self, text: str) -> int:
        """Count tokens using Google GenAI SDK."""
        if self.client:
            try:
                # Use count_tokens method which works for both Gemini API and Vertex AI
                response = self.client.models.count_tokens(
                    model=self.model_name,
                    contents=text
                )
                return response.total_tokens or 0
            except Exception as e:
                self.logger.warning(f"Token counting failed: {e}")
        
        return self.token_counter.count_tokens(text)
    
    async def generate_response(self, prompt: str, max_output_tokens: int, 
                              thinking_budget: Optional[int] = None) -> Tuple[float, float, int, Optional[str], Optional[Tuple[int, float]], Optional[str], Optional[str]]:
        """Generate response and measure performance metrics."""
        try:
            if not self.client:
                raise ValueError("Client not available")
            
            # Build configuration
            config_dict = {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "max_output_tokens": max_output_tokens
            }
            
            # Add thinking configuration if budget specified
            if thinking_budget is not None:
                config_dict["thinking_config"] = types.ThinkingConfig(
                    include_thoughts=True
                )
                self.logger.debug(f"Using thinking mode with budget: {thinking_budget}")
            
            config = types.GenerateContentConfig(**config_dict)
            
            provider = "Vertex AI" if self.use_vertex else "Gemini API"
            self.logger.debug(f"Starting {provider} streaming request with {max_output_tokens} max output tokens")
            start_time = time.time()
            
            # Use streaming API
            response_stream = self.client.models.generate_content_stream(
                model=self.model_name,
                contents=[prompt],
                config=config
            )
            
            first_token_time = None
            first_thought_time = None
            full_response = ""
            thinking_content = ""
            chunk_times = []
            thought_chunk_times = []
            
            for chunk in response_stream:
                chunk_time = time.time()
                chunk_times.append(chunk_time)
                
                # Process each candidate and part
                for candidate in chunk.candidates:
                    if candidate.content is None or candidate.content.parts is None:
                        continue
                    for part in candidate.content.parts:
                        if not part.text:
                            continue
                        
                        if hasattr(part, 'thought') and part.thought:
                            # This is thinking content
                            if first_thought_time is None:
                                first_thought_time = chunk_time
                            thinking_content += part.text
                            thought_chunk_times.append(chunk_time)
                        else:
                            # This is actual response content
                            if first_token_time is None:
                                first_token_time = chunk_time
                            full_response += part.text
            
            end_time = time.time()
            
            # Calculate thinking metrics
            thinking_info = None
            if thinking_budget is not None and thinking_content:
                thinking_tokens = self.count_tokens_accurate(thinking_content)
                thinking_time = (thought_chunk_times[-1] - first_thought_time) if thought_chunk_times and first_thought_time else 0
                thinking_info = (thinking_tokens, thinking_time)
                self.logger.debug(f"Thinking mode - Tokens: {thinking_tokens}, Time: {thinking_time:.3f}s")
            
            # Get accurate token counts
            output_tokens = self.count_tokens_accurate(full_response) if full_response else 0
            
            # Calculate timing metrics
            ttft = first_token_time - start_time if first_token_time else 0
            total_time = end_time - start_time
            
            # Calculate throughput based on actual generation time after first token
            if output_tokens > 0 and len(chunk_times) > 1:
                # Time from first content token to last content token
                generation_time = chunk_times[-1] - (first_token_time or start_time)
                output_speed = output_tokens / max(generation_time, 0.001)
            else:
                output_speed = 0
            
            provider = "Vertex AI" if self.use_vertex else "Gemini API"
            self.logger.debug(f"{provider} response: {output_tokens} tokens, TTFT: {ttft:.3f}s, Speed: {output_speed:.1f} tok/s, Total: {total_time:.3f}s")
            
            # Log the response content
            self.logger.info(f"{provider} response content (first 200 chars): {full_response[:200]}...")
            if thinking_content:
                self.logger.info(f"{provider} thinking content (first 200 chars): {thinking_content[:200]}...")
            
            return ttft, output_speed, output_tokens, None, thinking_info, full_response, thinking_content
            
        except Exception as e:
            provider = "Vertex AI" if self.use_vertex else "Gemini API"
            error_msg = f"{provider} error: {e}"
            self.logger.error(error_msg)
            return 0, 0, 0, error_msg, None, None, None


class GeminiAPIClient(UnifiedClient):
    """Gemini API client - backward compatibility wrapper."""
    
    def __init__(self, model_name: str = "gemini-1.5-pro"):
        super().__init__(model_name=model_name, use_vertex=False)


class VertexAIClient(UnifiedClient):
    """Vertex AI client - backward compatibility wrapper."""
    
    def __init__(self, model_name: str = "gemini-1.5-pro"):
        super().__init__(model_name=model_name, use_vertex=True)