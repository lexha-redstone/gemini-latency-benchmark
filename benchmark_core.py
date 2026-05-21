import time
import asyncio
import json
import os
import uuid
from datetime import datetime
from google import genai
from google.genai import types
from anthropic import AsyncAnthropicVertex
import pandas as pd

PROJECT_ID = "my-argolis-prj" # Default from reference

class BenchmarkCore:
    def __init__(self, project_id=PROJECT_ID):
        self.project_id = project_id
        self.gemini_clients = {}
        self.anthropic_clients = {}
        self._init_clients()

    def _init_clients(self):
        # Gemini Clients
        locations = ["global", "us", "eu"]
        base_urls = {
            "global": None,
            "us": "https://aiplatform.us.rep.googleapis.com",
            "eu": "https://aiplatform.eu.rep.googleapis.com"
        }
        
        for loc in locations:
            opts = None
            if base_urls[loc]:
                opts = types.HttpOptions(base_url=base_urls[loc])
            
            self.gemini_clients[loc] = genai.Client(
                vertexai=True,
                project=self.project_id,
                location="us" if loc != "global" else "global", # Reference used 'us' for eu_client too, but varied base_url
                http_options=opts
            )
            
            # Anthropic Clients
            region_map = {
                "global": "global", # Use 'global' as default
                "us": "us",
                "eu": "eu"
            }
            self.anthropic_clients[loc] = AsyncAnthropicVertex(
                region=region_map.get(loc, "us"),
                project_id=self.project_id
            )

    async def run_gemini(self, model, prompt, location, thinking_level):
        client = self.gemini_clients.get(location, self.gemini_clients["global"])
        
        # Mapping thinking_level to generation_config
        config = {"max_output_tokens": 50000}
        if thinking_level and thinking_level != "minimal":
            config["thinking_config"] = {
                "include_thoughts": False,
                "thinking_level": thinking_level
            }
            
        start_time = time.perf_counter()
        ttft = None
        full_content = ""
        status_code = 200
        error_msg = ""
        trace_id = str(uuid.uuid4())
        
        try:
            # We use streaming to measure TTFT
            response_stream = await client.aio.models.generate_content_stream(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(**config)
            )
            
            last_chunk = None
            async for chunk in response_stream:
                if ttft is None:
                    ttft = time.perf_counter() - start_time
                if chunk.text:
                    full_content += chunk.text
                last_chunk = chunk
            
            end_time = time.perf_counter()
            
            # Extract token counts from the last chunk
            usage = getattr(last_chunk, 'usage_metadata', None)
            input_tokens = getattr(usage, 'prompt_token_count', 0)
            output_tokens = getattr(usage, 'candidates_token_count', 0)
            cached_tokens = getattr(usage, 'cached_content_token_count', 0)

        except Exception as e:
            status_code = 500 # Simplified
            error_msg = str(e)
            ttft = None
            end_time = time.perf_counter()
            input_tokens = 0
            output_tokens = 0
            cached_tokens = 0

        e2e_latency = end_time - start_time
        tps = output_tokens / (e2e_latency - (ttft or 0)) if (e2e_latency - (ttft or 0)) > 0 else 0

        return {
            "model": model,
            "location": location,
            "thinking_level": thinking_level,
            "ttft": ttft,
            "e2e_latency": e2e_latency,
            "tps": tps,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "status_code": status_code,
            "error_msg": error_msg,
            "trace_id": trace_id,
            "timestamp": datetime.now().isoformat(),
            "response_text": full_content
        }

    async def run_anthropic(self, model, prompt, location, thinking_level):
        client = self.anthropic_clients.get(location, self.anthropic_clients["global"])
        
        # Anthropic specific thinking level (e.g., thinking budget)
        thinking_params = {}
        if thinking_level and thinking_level != "minimal":
            # Speculative budget mapping
            budget_map = {"low": 1024, "medium": 4096, "high": 16384}
            thinking_params = {
                "thinking": {
                    "type": "enabled",
                    "budget_tokens": budget_map.get(thinking_level, 1024)
                }
            }

        start_time = time.perf_counter()
        ttft = None
        full_content = ""
        status_code = 200
        error_msg = ""
        trace_id = "" # Will try to get from headers
        
        input_tokens = 0
        output_tokens = 0
        
        try:
            async with client.messages.stream(
                model=model,
                max_tokens=50000,
                messages=[{"role": "user", "content": prompt}],
                **thinking_params
            ) as stream:
                async for event in stream:
                    if ttft is None and event.type == "content_block_start":
                        ttft = time.perf_counter() - start_time
                    
                    if event.type == "message_start":
                        input_tokens = event.message.usage.input_tokens
                        # trace_id could be extracted from headers in a real scenario
                    
                    if event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            full_content += event.delta.text
                    
                    if event.type == "message_delta":
                        output_tokens = event.usage.output_tokens
                
                final_msg = await stream.get_final_message()
                trace_id = getattr(final_msg, 'id', '')
                
            end_time = time.perf_counter()
        except Exception as e:
            status_code = 500
            error_msg = str(e)
            ttft = None
            end_time = time.perf_counter()

        e2e_latency = end_time - start_time
        tps = output_tokens / (e2e_latency - (ttft or 0)) if (e2e_latency - (ttft or 0)) > 0 else 0

        return {
            "model": model,
            "location": location,
            "thinking_level": thinking_level,
            "ttft": ttft,
            "e2e_latency": e2e_latency,
            "tps": tps,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": 0, # Vertex Anthropic might not show this easily in stream
            "status_code": status_code,
            "error_msg": error_msg,
            "trace_id": trace_id,
            "timestamp": datetime.now().isoformat(),
            "response_text": full_content
        }

    async def execute_task(self, config):
        model = config["model"]
        prompt = config["prompt"]
        location = config["location"]
        thinking_level = config["thinking_level"]
        payload_type = config.get("payload_type", "unknown")
        
        if "gemini" in model.lower():
            res = await self.run_gemini(model, prompt, location, thinking_level)
        else:
            res = await self.run_anthropic(model, prompt, location, thinking_level)
        
        res["payload_type"] = payload_type
        res["trial"] = config.get("trial", 1)
        return res

def load_prompt(payload_type):
    # payload_type can be '1k', '2k', '5k', '10k', '50k', '100k'
    path = f"prompts/request_{payload_type}.json"
    if not os.path.exists(path):
        return "Hello, how are you?"
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Try to extract text based on common patterns in the provided samples
    try:
        return data['contents'][0]['parts'][0]['text']
    except:
        return str(data)
