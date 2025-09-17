"""
Configuration router for AI model settings
Based on study-material-platform architecture
"""

from fastapi import APIRouter, HTTPException
from typing import Dict, Any, Optional
from app.models.schemas import ModelConfig, ModelProvider
from app.services.model_factory import ModelFactory
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/config", tags=["configuration"])

@router.get("/providers")
async def get_providers():
    """Get available AI providers and their configuration"""
    try:
        providers = ModelFactory.get_provider_models()
        
        # Add API key status to each provider
        for provider_name, provider_info in providers.items():
            provider_info["has_api_key"] = ModelFactory.check_api_key_available(provider_name)
            
            # For Ollama, fetch available models
            if provider_name == "ollama":
                models = await ModelFactory.get_ollama_models()
                provider_info["chat_models"] = models
                provider_info["default_models"] = models
        
        return {"providers": providers}
    
    except Exception as e:
        logger.error(f"Error getting providers: {e}")
        raise HTTPException(status_code=500, detail="Failed to get providers")

@router.get("/models/{provider}")
async def get_provider_models(provider: str):
    """Get available models for a specific provider"""
    try:
        providers = ModelFactory.get_provider_models()
        
        if provider not in providers:
            raise HTTPException(status_code=404, detail=f"Provider '{provider}' not found")
        
        provider_info = providers[provider]
        
        # For Ollama, fetch dynamic models
        if provider == "ollama":
            models = await ModelFactory.get_ollama_models()
            provider_info["chat_models"] = models
            provider_info["default_models"] = models
        
        return {
            "provider": provider,
            "models": provider_info
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting models for {provider}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get models for {provider}")

@router.post("/test-connection/{provider}")
async def test_provider_connection(
    provider: str, 
    base_url: Optional[str] = None
):
    """Test connection to an AI provider"""
    try:
        if provider not in [p.value for p in ModelProvider]:
            raise HTTPException(status_code=400, detail=f"Unsupported provider: {provider}")
        
        result = await ModelFactory.test_provider_connection(provider, base_url)
        
        return result
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error testing connection for {provider}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to test connection for {provider}")

@router.get("/status")
async def get_configuration_status():
    """Get overall configuration and provider status"""
    try:
        providers = ModelFactory.get_provider_models()
        status = {}
        
        for provider_name in providers.keys():
            try:
                test_result = await ModelFactory.test_provider_connection(provider_name)
                status[provider_name] = {
                    "available": test_result["success"],
                    "message": test_result["message"],
                    "has_api_key": ModelFactory.check_api_key_available(provider_name)
                }
            except Exception as e:
                status[provider_name] = {
                    "available": False,
                    "message": f"Error: {str(e)}",
                    "has_api_key": ModelFactory.check_api_key_available(provider_name)
                }
        
        return {
            "status": "ok",
            "providers": status
        }
    
    except Exception as e:
        logger.error(f"Error getting configuration status: {e}")
        raise HTTPException(status_code=500, detail="Failed to get configuration status")

@router.get("/ollama/models")
async def get_ollama_models(base_url: Optional[str] = None):
    """Get available Ollama models from the local instance"""
    try:
        models = await ModelFactory.get_ollama_models(base_url)
        
        return {
            "models": models,
            "count": len(models),
            "base_url": base_url or "http://localhost:11434"
        }
    
    except Exception as e:
        logger.error(f"Error getting Ollama models: {e}")
        raise HTTPException(status_code=500, detail="Failed to get Ollama models")

@router.post("/validate")
async def validate_model_config(config: ModelConfig):
    """Validate a model configuration"""
    try:
        # Check if provider is supported
        if config.provider not in [p.value for p in ModelProvider]:
            return {
                "valid": False,
                "message": f"Unsupported provider: {config.provider}"
            }
        
        # Check if API key is available for providers that require it
        providers = ModelFactory.get_provider_models()
        provider_info = providers.get(config.provider.value, {})
        
        if provider_info.get("requires_api_key", False):
            if not ModelFactory.check_api_key_available(config.provider.value):
                return {
                    "valid": False,
                    "message": f"API key not configured for {config.provider.value}"
                }
        
        # For Ollama, check if the model exists
        if config.provider == ModelProvider.OLLAMA:
            available_models = await ModelFactory.get_ollama_models(config.base_url)
            if config.model_name not in available_models:
                return {
                    "valid": False,
                    "message": f"Model '{config.model_name}' not found in Ollama"
                }
        
        # Try to create the model instance
        try:
            ModelFactory.create_chat_model(
                provider=config.provider.value,
                model_name=config.model_name,
                temperature=config.temperature,
                base_url=config.base_url,
                max_tokens=config.max_tokens
            )
            
            return {
                "valid": True,
                "message": "Configuration is valid"
            }
        
        except Exception as e:
            return {
                "valid": False,
                "message": f"Failed to create model: {str(e)}"
            }
    
    except Exception as e:
        logger.error(f"Error validating model config: {e}")
        raise HTTPException(status_code=500, detail="Failed to validate configuration")