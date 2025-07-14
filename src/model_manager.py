"""
Model manager for handling multiple models across providers.
"""

import logging
from typing import List, Dict, Any, Union
from dataclasses import dataclass

from .config import MODELS, get_available_models, get_model_display_name
from .client import UnifiedClient, GeminiAPIClient, VertexAIClient


@dataclass
class ModelConfig:
    """Configuration for a specific model."""
    provider: str
    model_id: str
    display_name: str
    client: Union[UnifiedClient, GeminiAPIClient, VertexAIClient]


class ModelManager:
    """Manages multiple models across different providers."""
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.model_configs: Dict[str, ModelConfig] = {}
        self.initialized = False
    
    def initialize_models(self, providers: List[str] = None, models: Dict[str, List[str]] = None) -> None:
        """
        Initialize models for specified providers.
        
        Args:
            providers: List of providers to initialize. If None, initialize all.
            models: Override models dict. If None, use default from config.
        """
        providers = providers or ["gemini", "vertex"]
        models = models or MODELS
        
        self.logger.info(f"Initializing models for providers: {providers}")
        
        for provider in providers:
            self._initialize_provider_models(provider, models)
        
        self.initialized = True
        self.logger.info(f"Model manager initialized with {len(self.model_configs)} models")
    
    def _initialize_provider_models(self, provider: str, models: Dict[str, List[str]]) -> None:
        """Initialize models for a specific provider."""
        if provider not in models:
            self.logger.warning(f"No models configured for provider: {provider}")
            return
        
        provider_models = models[provider]
        self.logger.info(f"Initializing {len(provider_models)} models for {provider}")
        
        for model_id in provider_models:
            self._initialize_single_model(provider, model_id)
    
    def _initialize_single_model(self, provider: str, model_id: str) -> None:
        """Initialize a single model."""
        try:
            client = self._create_client(provider, model_id)
            config_key = f"{provider}:{model_id}"
            
            self.model_configs[config_key] = ModelConfig(
                provider=provider,
                model_id=model_id,
                display_name=get_model_display_name(model_id),
                client=client
            )
            
            status = "✓" if client else "✗"
            self.logger.info(f"{status} {provider}:{model_id}")
            
        except Exception as e:
            self.logger.error(f"Error initializing {provider}:{model_id}: {e}")
    
    def _create_client(self, provider: str, model_id: str) -> Union[UnifiedClient, None]:
        """Create a client for the specified provider and model."""
        try:
            if provider == "gemini":
                return UnifiedClient(model_id, use_vertex=False)
            elif provider == "vertex":
                return UnifiedClient(model_id, use_vertex=True)
            else:
                self.logger.error(f"Unknown provider: {provider}")
                return None
        except Exception as e:
            self.logger.error(f"Failed to create {provider} client for {model_id}: {e}")
            return None
    
    def get_model_configs(self, provider: str = None) -> Dict[str, ModelConfig]:
        """Get model configurations, optionally filtered by provider."""
        if not self.initialized:
            raise RuntimeError("Model manager not initialized. Call initialize_models() first.")
        
        if provider is None:
            return self.model_configs
        
        return {
            key: config for key, config in self.model_configs.items()
            if config.provider == provider
        }
    
    def get_model_config(self, provider: str, model_id: str) -> ModelConfig:
        """Get a specific model configuration."""
        config_key = f"{provider}:{model_id}"
        if config_key not in self.model_configs:
            raise ValueError(f"Model not found: {config_key}")
        return self.model_configs[config_key]
    
    def get_available_providers(self) -> List[str]:
        """Get list of available providers."""
        if not self.initialized:
            return []
        return list(set(config.provider for config in self.model_configs.values()))
    
    def get_models_for_provider(self, provider: str) -> List[str]:
        """Get list of model IDs for a specific provider."""
        if not self.initialized:
            return []
        return [
            config.model_id for config in self.model_configs.values()
            if config.provider == provider
        ]
    
    def print_available_models(self) -> None:
        """Print all available models."""
        if not self.initialized:
            print("Model manager not initialized.")
            return
        
        print("\n" + "=" * 50)
        print("AVAILABLE MODELS")
        print("=" * 50)
        
        for provider in self.get_available_providers():
            self._print_provider_models(provider)
        
        total_models = len(self.model_configs)
        total_providers = len(self.get_available_providers())
        print(f"\nTotal: {total_models} models across {total_providers} providers")
        print("=" * 50 + "\n")
    
    def _print_provider_models(self, provider: str) -> None:
        """Print models for a specific provider."""
        print(f"\n{provider.upper()}:")
        configs = self.get_model_configs(provider)
        
        for config in configs.values():
            status = "✓" if config.client else "✗"
            print(f"  {status} {config.display_name} ({config.model_id})")
    
    def filter_working_models(self) -> Dict[str, ModelConfig]:
        """Filter to only models with working clients."""
        return {
            key: config for key, config in self.model_configs.items()
            if config.client is not None
        }
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get a summary of all models."""
        if not self.initialized:
            return {"error": "Not initialized"}
        
        working_models = self.filter_working_models()
        
        summary = {
            "total_models": len(self.model_configs),
            "working_models": len(working_models),
            "failed_models": len(self.model_configs) - len(working_models),
            "providers": {},
            "by_provider": {}
        }
        
        for provider in self.get_available_providers():
            summary["providers"][provider], summary["by_provider"][provider] = self._get_provider_summary(provider)
        
        return summary
    
    def _get_provider_summary(self, provider: str) -> tuple[Dict[str, int], List[Dict[str, str]]]:
        """Get summary for a specific provider."""
        provider_configs = self.get_model_configs(provider)
        working_configs = {k: v for k, v in provider_configs.items() if v.client is not None}
        
        provider_stats = {
            "total": len(provider_configs),
            "working": len(working_configs),
            "failed": len(provider_configs) - len(working_configs)
        }
        
        provider_models = [
            {
                "model_id": config.model_id,
                "display_name": config.display_name,
                "status": "working" if config.client else "failed"
            }
            for config in provider_configs.values()
        ]
        
        return provider_stats, provider_models 