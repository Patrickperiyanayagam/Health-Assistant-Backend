import json
import os
from typing import Dict, Any
from app.models.schemas import ModelConfig, ModelProvider

class HealthConfigService:
    """Configuration service for health chatbot models and settings."""
    
    def __init__(self):
        config_dir = os.getenv("UPLOAD_DIR", "./data/documents")
        config_dir = os.path.dirname(config_dir)
        self.config_file = os.path.join(config_dir, "health_model_config.json")
        self.current_config = self._load_config()
        
        print(f"⚙️ HEALTH CONFIG SERVICE - Initializing")
        print(f"   Config file: {self.config_file}")
        
        # Service references for updating models
        self.chat_service = None
        self.vector_service = None
        self.translation_service = None
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file or return defaults."""
        ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        
        default_config = {
            "chat_model": {
                "provider": "ollama",
                "model_name": "llama3.2",
                "temperature": 0.7,
                "base_url": ollama_base_url,
                "max_tokens": 2048
            },
            "embedding_model": {
                "provider": "ollama",
                "model_name": "mxbai-embed-large:335m",
                "base_url": ollama_base_url
            },
            "translation_model": {
                "provider": "google",
                "model_name": "translate",
                "enabled": True
            },
            "health_settings": {
                "default_language": "en",
                "supported_languages": ["en", "hi", "es", "fr", "pt", "ar"],
                "safety_filters_enabled": True,
                "chunk_size": 500,
                "chunk_overlap": 50,
                "similarity_top_k": 3,
                "enable_symptom_checker": True,
                "enable_location_services": False
            }
        }
        
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r') as f:
                    loaded_config = json.load(f)
                # Merge with defaults to ensure all keys exist
                for key, value in default_config.items():
                    if key not in loaded_config:
                        loaded_config[key] = value
                return loaded_config
            else:
                return default_config
        except Exception as e:
            print(f"⚠️ Failed to load config: {e}, using defaults")
            return default_config
    
    def _save_config(self):
        """Save current configuration to file."""
        try:
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            with open(self.config_file, 'w') as f:
                json.dump(self.current_config, f, indent=2)
            print("✅ Configuration saved successfully")
        except Exception as e:
            raise Exception(f"Failed to save configuration: {str(e)}")
    
    async def update_configuration(
        self, 
        chat_model: ModelConfig, 
        embedding_model: ModelConfig,
        translation_model: ModelConfig = None
    ):
        """Update the model configuration and rebuild services."""
        try:
            print("🔄 HEALTH CONFIG - Updating configuration")
            
            # Update configuration
            self.current_config.update({
                "chat_model": {
                    "provider": chat_model.provider.value,
                    "model_name": chat_model.model_name,
                    "temperature": chat_model.temperature,
                    "base_url": chat_model.base_url,
                    "max_tokens": chat_model.max_tokens
                },
                "embedding_model": {
                    "provider": embedding_model.provider.value,
                    "model_name": embedding_model.model_name,
                    "base_url": embedding_model.base_url
                }
            })
            
            if translation_model:
                self.current_config["translation_model"] = {
                    "provider": translation_model.provider.value,
                    "model_name": translation_model.model_name,
                    "base_url": translation_model.base_url,
                    "enabled": True
                }
            
            # Save to file
            self._save_config()
            
            # Update service instances if they exist
            await self._update_service_models()
            
            print("✅ Configuration updated successfully")
            
        except Exception as e:
            raise Exception(f"Failed to update configuration: {str(e)}")
    
    def _get_api_key_for_provider(self, provider: str) -> str:
        """Get API key from environment variables based on provider."""
        provider_keys = {
            "groq": os.getenv("GROQ_API_KEY"),
            "openrouter": os.getenv("OPENROUTER_API_KEY"), 
            "openai": os.getenv("OPENAI_API_KEY"),
            "gemini": os.getenv("GEMINI_API_KEY"),
            "google": os.getenv("GOOGLE_TRANSLATE_API_KEY")
        }
        api_key = provider_keys.get(provider)
        return api_key or ""
    
    async def _update_service_models(self):
        """Update the model configurations in all services."""
        try:
            print("🔄 Updating service models...")
            
            # Update chat service
            if self.chat_service:
                config = self.current_config["chat_model"]
                api_key = self._get_api_key_for_provider(config["provider"])
                await self.chat_service.update_model_config(
                    provider=config["provider"],
                    model_name=config["model_name"],
                    temperature=config["temperature"],
                    base_url=config.get("base_url"),
                    api_key=api_key,
                    max_tokens=config.get("max_tokens")
                )
                print("✅ Chat service updated")
            
            # Update vector service (embeddings)
            if self.vector_service:
                config = self.current_config["embedding_model"]
                api_key = self._get_api_key_for_provider(config["provider"])
                self.vector_service.update_embeddings_model(
                    provider=config["provider"],
                    model_name=config["model_name"],
                    api_key=api_key
                )
                print("✅ Vector service updated")
            
            # Update translation service
            if self.translation_service and self.current_config.get("translation_model", {}).get("enabled"):
                config = self.current_config["translation_model"]
                api_key = self._get_api_key_for_provider(config["provider"])
                self.translation_service.update_model_config(
                    provider=config["provider"],
                    api_key=api_key
                )
                print("✅ Translation service updated")
                
        except Exception as e:
            # Log the error but don't fail the configuration update
            print(f"⚠️ Warning: Failed to update some service models: {str(e)}")
    
    async def get_current_config(self) -> Dict[str, Any]:
        """Get the current model configuration."""
        # Return config without API keys (they are managed via environment)
        safe_config = {}
        for key, value in self.current_config.items():
            if isinstance(value, dict):
                safe_config[key] = {k: v for k, v in value.items()}
                # Indicate if API key is available in environment
                provider = value.get("provider")
                if provider and provider != "ollama":
                    api_key = self._get_api_key_for_provider(provider)
                    safe_config[key]["has_api_key"] = bool(api_key)
            else:
                safe_config[key] = value
        
        return safe_config
    
    def set_service_references(
        self, 
        chat_service=None,
        vector_service=None,
        translation_service=None
    ):
        """Set references to services for model updates."""
        if chat_service:
            self.chat_service = chat_service
        if vector_service:
            self.vector_service = vector_service
        if translation_service:
            self.translation_service = translation_service
        
        print(f"🔗 Service references set - Chat: {bool(chat_service)}, Vector: {bool(vector_service)}, Translation: {bool(translation_service)}")
    
    def get_provider_config(self, provider: str) -> Dict[str, Any]:
        """Get configuration for a specific provider."""
        from app.services.model_factory import ModelFactory
        return ModelFactory.get_provider_models().get(provider, {})
    
    def update_health_settings(self, settings: Dict[str, Any]):
        """Update health-specific settings."""
        try:
            current_health_settings = self.current_config.get("health_settings", {})
            current_health_settings.update(settings)
            self.current_config["health_settings"] = current_health_settings
            self._save_config()
            print("✅ Health settings updated")
        except Exception as e:
            raise Exception(f"Failed to update health settings: {str(e)}")
    
    def get_health_settings(self) -> Dict[str, Any]:
        """Get current health-specific settings."""
        return self.current_config.get("health_settings", {})
    
    def is_language_supported(self, language_code: str) -> bool:
        """Check if a language is supported."""
        supported_languages = self.current_config.get("health_settings", {}).get("supported_languages", ["en"])
        return language_code in supported_languages
    
    def get_safety_settings(self) -> Dict[str, Any]:
        """Get safety and compliance settings."""
        health_settings = self.get_health_settings()
        return {
            "safety_filters_enabled": health_settings.get("safety_filters_enabled", True),
            "enable_symptom_checker": health_settings.get("enable_symptom_checker", True),
            "enable_location_services": health_settings.get("enable_location_services", False),
            "supported_languages": health_settings.get("supported_languages", ["en"]),
            "default_language": health_settings.get("default_language", "en")
        }