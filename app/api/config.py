from fastapi import APIRouter, HTTPException, Depends
from typing import Dict, Any, List
from app.models.schemas import (
    ModelConfig, HealthConfigRequest, HealthConfigResponse,
    ProviderInfo, ProvidersResponse, ProviderModel
)
from app.services import HealthConfigService, ModelFactory

router = APIRouter(prefix="/api/config", tags=["Configuration"])

# Dependency to get config service - will be set in main.py
config_service = None

def get_config_service() -> HealthConfigService:
    if config_service is None:
        raise HTTPException(status_code=503, detail="Config service not available")
    return config_service

def set_config_service(service: HealthConfigService):
    global config_service
    config_service = service

@router.post("/models", response_model=HealthConfigResponse)
async def update_model_configuration(
    request: HealthConfigRequest,
    service: HealthConfigService = Depends(get_config_service)
):
    """
    Update AI model configuration for health chatbot.
    
    This will update:
    - Chat model (for generating responses)
    - Embedding model (for vector search)
    - Translation model (for multilingual support)
    
    Changes take effect immediately and will be persisted.
    """
    try:
        # Validate model configurations
        for model_config in [request.chat_model, request.embedding_model]:
            if not ModelFactory.validate_provider_config(
                model_config.provider.value,
                model_config.model_name
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid configuration for {model_config.provider}/{model_config.model_name}"
                )
        
        # Update configuration
        await service.update_configuration(
            chat_model=request.chat_model,
            embedding_model=request.embedding_model,
            translation_model=request.translation_model
        )
        
        # Get updated configuration
        current_config = await service.get_current_config()
        
        return HealthConfigResponse(
            message="Model configuration updated successfully",
            current_config=current_config
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to update configuration: {str(e)}"
        )

@router.get("/models", response_model=Dict[str, Any])
async def get_current_configuration(
    service: HealthConfigService = Depends(get_config_service)
):
    """Get current AI model configuration."""
    try:
        config = await service.get_current_config()
        return {
            "current_config": config,
            "health_settings": service.get_health_settings(),
            "safety_settings": service.get_safety_settings()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get configuration: {str(e)}"
        )

@router.get("/providers", response_model=ProvidersResponse)
async def get_available_providers():
    """
    Get all available AI model providers and their supported models.
    
    Returns information about:
    - Supported providers (Ollama, Groq, OpenRouter, etc.)
    - Available models for each provider
    - API key requirements
    - Capabilities (chat, embeddings)
    """
    try:
        provider_data = ModelFactory.get_provider_models()
        providers = []
        
        for provider_name, provider_info in provider_data.items():
            # Get chat models
            chat_models = [
                ProviderModel(
                    name=model,
                    display_name=model,
                    supports_chat=True,
                    supports_embedding=False
                )
                for model in provider_info.get("chat_models", [])
            ]
            
            # Get embedding models
            embedding_models = [
                ProviderModel(
                    name=model,
                    display_name=model,
                    supports_chat=False,
                    supports_embedding=True
                )
                for model in provider_info.get("embedding_models", [])
            ]
            
            all_models = chat_models + embedding_models
            
            # Create provider display name
            display_names = {
                "ollama": "Ollama (Local)",
                "groq": "Groq",
                "openrouter": "OpenRouter",
                "openai": "OpenAI",
                "gemini": "Google Gemini"
            }
            
            provider = ProviderInfo(
                name=provider_name,
                display_name=display_names.get(provider_name, provider_name.title()),
                requires_api_key=provider_info.get("requires_api_key", False),
                models=all_models
            )
            providers.append(provider)
        
        return ProvidersResponse(providers=providers)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get providers: {str(e)}"
        )

@router.put("/health-settings")
async def update_health_settings(
    settings: Dict[str, Any],
    service: HealthConfigService = Depends(get_config_service)
) -> Dict[str, str]:
    """
    Update health-specific settings.
    
    Configurable settings:
    - default_language: Default language for responses
    - supported_languages: List of supported language codes
    - safety_filters_enabled: Enable/disable safety filters
    - chunk_size: Text chunk size for processing
    - similarity_top_k: Number of similar docs to retrieve
    - enable_symptom_checker: Enable/disable symptom checking
    - enable_location_services: Enable/disable location-based features
    """
    try:
        # Validate settings
        allowed_settings = [
            "default_language", "supported_languages", "safety_filters_enabled",
            "chunk_size", "chunk_overlap", "similarity_top_k", 
            "enable_symptom_checker", "enable_location_services"
        ]
        
        invalid_settings = [key for key in settings.keys() if key not in allowed_settings]
        if invalid_settings:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid settings: {invalid_settings}. Allowed: {allowed_settings}"
            )
        
        service.update_health_settings(settings)
        return {"message": "Health settings updated successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to update health settings: {str(e)}"
        )

@router.get("/health-settings")
async def get_health_settings(
    service: HealthConfigService = Depends(get_config_service)
) -> Dict[str, Any]:
    """Get current health-specific settings."""
    try:
        return service.get_health_settings()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get health settings: {str(e)}"
        )

@router.get("/languages")
async def get_supported_languages() -> Dict[str, Any]:
    """Get supported languages for the health chatbot."""
    return {
        "supported_languages": {
            "en": "English",
            "hi": "Hindi (हिंदी)",
            "es": "Spanish (Español)", 
            "fr": "French (Français)",
            "pt": "Portuguese (Português)",
            "ar": "Arabic (العربية)",
            "zh": "Chinese (中文)",
            "ja": "Japanese (日本語)",
            "ko": "Korean (한국어)"
        },
        "default_language": "en",
        "auto_detection": True
    }

@router.get("/ollama/models")
async def get_ollama_models(base_url: str = None) -> Dict[str, Any]:
    """Get available Ollama models from local instance."""
    try:
        models = await ModelFactory.get_ollama_models(base_url)
        return {
            "models": models,
            "count": len(models),
            "base_url": base_url or "http://localhost:11434"
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get Ollama models: {str(e)}"
        )

@router.post("/test-connection/{provider}")
async def test_provider_connection(provider: str, base_url: str = None) -> Dict[str, Any]:
    """Test connection to an AI provider."""
    try:
        result = await ModelFactory.test_provider_connection(provider, base_url)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to test connection: {str(e)}"
        )

@router.get("/status")
async def get_config_status(
    service: HealthConfigService = Depends(get_config_service)
) -> Dict[str, Any]:
    """Get configuration service status."""
    try:
        current_config = await service.get_current_config()
        health_settings = service.get_health_settings()
        
        # Check API key availability
        api_key_status = {}
        for provider in ["groq", "openrouter", "openai", "gemini"]:
            api_key_status[provider] = ModelFactory.check_api_key_available(provider)
        
        return {
            "service": "Configuration",
            "status": "healthy",
            "current_models": {
                "chat": {
                    "provider": current_config.get("chat_model", {}).get("provider"),
                    "model": current_config.get("chat_model", {}).get("model_name")
                },
                "embedding": {
                    "provider": current_config.get("embedding_model", {}).get("provider"),
                    "model": current_config.get("embedding_model", {}).get("model_name")
                }
            },
            "api_keys": api_key_status,
            "health_settings": health_settings,
            "total_providers": len(ModelFactory.get_provider_models())
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get config status: {str(e)}"
        )