#!/usr/bin/env python3
"""
Test script for thinking mode implementation.
"""

import asyncio
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import get_thinking_budget, is_thinking_mode_supported
from src.gemini_client import GeminiAPIClient
from src.vertex_client import VertexAIClient


async def test_thinking_mode():
    """Test thinking mode with a simple reasoning task."""
    
    # Test prompt that benefits from reasoning
    prompt = """
    Alice, Bob, and Carol each live in a different house on the same street: red, green, and blue.
    The person who lives in the red house owns a cat.
    Bob does not live in the green house.
    Carol owns a dog.
    The green house is to the left of the red house.
    Alice does not own a cat.
    Who lives in each house, and what pet do they own?
    """
    
    print("Testing Thinking Mode Implementation")
    print("=" * 50)
    
    # Test different thinking levels
    thinking_levels = ["none", "low", "medium", "high"]
    
    for level in thinking_levels:
        budget = get_thinking_budget(level)
        print(f"\nTesting thinking level: {level} (budget: {budget})")
        
        # Test model support detection
        test_models = ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite-preview-06-17"]
        
        for model in test_models:
            supported = is_thinking_mode_supported(model)
            print(f"  {model}: {'✓ Supported' if supported else '✗ Not supported'}")
        
        # Test with a supported model if available
        try:
            print(f"\n  Testing Gemini API with {level} thinking...")
            client = GeminiAPIClient("gemini-2.5-flash")
            
            ttft, speed, tokens, error, thinking_info = await client.generate_response(
                prompt, 200, budget
            )
            
            if error:
                print(f"    Error: {error}")
            else:
                print(f"    TTFT: {ttft:.3f}s")
                print(f"    Speed: {speed:.1f} tok/s") 
                print(f"    Output tokens: {tokens}")
                
                if thinking_info:
                    thinking_tokens, thinking_time = thinking_info
                    print(f"    Thinking tokens: {thinking_tokens}")
                    print(f"    Thinking time: {thinking_time:.3f}s")
                
        except Exception as e:
            print(f"    Failed to test: {e}")
        
        print("-" * 30)
    
    print("\nThinking mode test completed!")


if __name__ == "__main__":
    asyncio.run(test_thinking_mode())