import os
import httpx
import logging
from typing import Optional, Any, Dict, List
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.language_models.base import BaseLanguageModel
from langchain_core.embeddings.embeddings import Embeddings

logger = logging.getLogger(__name__)

class ModelFactory:
    """Factory class to create model instances based on provider configuration."""
    
    @staticmethod
    def create_chat_model(
        provider: str,
        model_name: str,
        temperature: float = 0.7,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: Optional[int] = None
    ) -> BaseLanguageModel:
        """Create a chat model instance based on the provider."""
        
        print(f"🤖 MODEL FACTORY - Creating chat model:")
        print(f"   Provider: {provider}")
        print(f"   Model: {model_name}")
        print(f"   Temperature: {temperature}")
        print(f"   Max Tokens: {max_tokens}")
        
        if provider == "ollama":
            base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            print(f"   Ollama URL: {base_url}")
            
            return ChatOllama(
                base_url=base_url,
                model=model_name,
                temperature=temperature,
                num_predict=max_tokens
            )
        
        elif provider == "groq":
            if not api_key:
                api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY is required for Groq models")
            
            return ChatGroq(
                groq_api_key=api_key,
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens
            )
        
        elif provider == "openrouter":
            if not api_key:
                api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError("OPENROUTER_API_KEY is required for OpenRouter models")
            
            return ChatOpenAI(
                openai_api_key=api_key,
                openai_api_base="https://openrouter.ai/api/v1",
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens
            )
        
        elif provider == "openai":
            if not api_key:
                api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI models")
            
            return ChatOpenAI(
                openai_api_key=api_key,
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens
            )
        
        elif provider == "gemini":
            if not api_key:
                api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY is required for Gemini models")
            
            return ChatGoogleGenerativeAI(
                google_api_key=api_key,
                model=model_name,
                temperature=temperature,
                max_output_tokens=max_tokens
            )
        
        else:
            raise ValueError(f"Unsupported chat model provider: {provider}")
    
    @staticmethod
    def create_embedding_model(
        provider: str,
        model_name: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None
    ) -> Embeddings:
        """Create an embedding model instance based on the provider."""
        
        print(f"🔢 MODEL FACTORY - Creating embedding model:")
        print(f"   Provider: {provider}")
        print(f"   Model: {model_name}")
        
        if provider == "ollama":
            base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            print(f"   Ollama URL: {base_url}")
            
            return OllamaEmbeddings(
                base_url=base_url,
                model=model_name
            )
        
        elif provider == "openai":
            if not api_key:
                api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings")
            
            return OpenAIEmbeddings(
                openai_api_key=api_key,
                model=model_name
            )
        
        elif provider == "gemini":
            if not api_key:
                api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY is required for Gemini embeddings")
            
            return GoogleGenerativeAIEmbeddings(
                google_api_key=api_key,
                model=model_name
            )
        
        else:
            raise ValueError(f"Unsupported embedding model provider: {provider}")
    
    @staticmethod
    def get_provider_models() -> Dict[str, Dict[str, Any]]:
        """Get available models for each provider - matching study-material-platform."""
        return {
            "ollama": {
                "requires_api_key": False,
                "supports_base_url": True,
                "default_base_url": "http://localhost:11434",
                "default_models": [],  # Dynamic models from Ollama API
                "chat_models": [],  # Will be populated dynamically
                "embedding_models": [
                    "mxbai-embed-large:335m",
                    "nomic-embed-text",
                    "all-minilm"
                ]
            },
            "groq": {
                "requires_api_key": True,
                "supports_base_url": False,
                "default_models": [
                    "qwen/qwen3-32b",
                    "meta-llama/llama-prompt-guard-2-86m", 
                    "meta-llama/llama-4-maverick-17b-128e-instruct",
                    "llama-3.3-70b-versatile",
                    "llama-3.1-8b-instant"
                ],
                "chat_models": [
                    "qwen/qwen3-32b",
                    "meta-llama/llama-prompt-guard-2-86m", 
                    "meta-llama/llama-4-maverick-17b-128e-instruct",
                    "llama-3.3-70b-versatile",
                    "llama-3.1-8b-instant"
                ],
                "embedding_models": []
            },
            "openrouter": {
                "requires_api_key": True,
                "supports_base_url": False,
                "default_models": [
                    "deepseek/deepseek-chat-v3.1:free",
                    "qwen/qwen3-coder:free",
                    "mistralai/mistral-small-3.2-24b-instruct:free",
                    "meta-llama/llama-3.3-8b-instruct:free",
                    "qwen/qwen3-235b-a22b:free",
                    "deepseek/deepseek-r1-distill-llama-70b:free"
                ],
                "chat_models": [
                    "deepseek/deepseek-chat-v3.1:free",
                    "qwen/qwen3-coder:free",
                    "mistralai/mistral-small-3.2-24b-instruct:free",
                    "meta-llama/llama-3.3-8b-instruct:free",
                    "qwen/qwen3-235b-a22b:free",
                    "deepseek/deepseek-r1-distill-llama-70b:free"
                ],
                "embedding_models": []
            },
            "openai": {
                "requires_api_key": True,
                "supports_base_url": False,
                "default_models": [],  # OpenAI removed from requirements
                "chat_models": [
                    "gpt-4o",
                    "gpt-4o-mini",
                    "gpt-3.5-turbo"
                ],
                "embedding_models": [
                    "text-embedding-3-large",
                    "text-embedding-3-small",
                    "text-embedding-ada-002"
                ]
            },
            "gemini": {
                "requires_api_key": True,
                "supports_base_url": False,
                "default_models": [
                    "gemini-2.5-pro",
                    "gemini-2.5-flash", 
                    "gemini-2.5-flash-lite"
                ],
                "chat_models": [
                    "gemini-2.5-pro",
                    "gemini-2.5-flash", 
                    "gemini-2.5-flash-lite"
                ],
                "embedding_models": [
                    "models/embedding-001",
                    "models/text-embedding-004"
                ]
            }
        }
    
    @staticmethod
    async def get_ollama_models(base_url: Optional[str] = None) -> List[str]:
        """Fetch available models from Ollama API"""
        url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{url}/api/tags")
                response.raise_for_status()
                
                data = response.json()
                models = []
                
                for model in data.get("models", []):
                    name = model.get("name", "")
                    if name:
                        models.append(name)
                
                return sorted(models)
                
        except Exception as e:
            logger.warning(f"Failed to fetch Ollama models: {e}")
            return []
    
    @staticmethod
    def check_api_key_available(provider: str) -> bool:
        """Check if API key is available for the provider"""
        env_keys = {
            "groq": "GROQ_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY"
        }
        
        if provider not in env_keys:
            return True  # Ollama doesn't need API key
            
        key = os.getenv(env_keys[provider])
        return key is not None and key.strip() != "" and key != f"your_{provider}_api_key_here"
    
    @staticmethod
    async def test_provider_connection(provider: str, base_url: Optional[str] = None) -> Dict[str, Any]:
        """Test connection to a provider"""
        try:
            provider_models = ModelFactory.get_provider_models()
            provider_info = provider_models.get(provider, {})
            
            # Check if API key is required and available
            if provider_info.get("requires_api_key", False):
                if not ModelFactory.check_api_key_available(provider):
                    return {
                        "success": False,
                        "message": f"API key not configured for {provider}"
                    }
            
            # For Ollama, test the connection and fetch models
            if provider == "ollama":
                models = await ModelFactory.get_ollama_models(base_url)
                return {
                    "success": len(models) > 0,
                    "message": f"Found {len(models)} models" if models else "No models found or Ollama not running",
                    "available_models": models
                }
            
            # For other providers, return default models if API key is available
            return {
                "success": True,
                "message": f"API key configured for {provider}",
                "available_models": provider_info.get("default_models", [])
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Connection test failed: {str(e)}"
            }
    
    @staticmethod
    def validate_provider_config(provider: str, model_name: str, api_key: Optional[str] = None) -> bool:
        """Validate if the provider configuration is correct."""
        provider_models = ModelFactory.get_provider_models()
        
        if provider not in provider_models:
            return False
        
        provider_info = provider_models[provider]
        
        # Check if API key is required and provided
        if provider_info["requires_api_key"] and not api_key:
            env_key_map = {
                "groq": "GROQ_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
                "openai": "OPENAI_API_KEY",
                "gemini": "GEMINI_API_KEY"
            }
            env_key = env_key_map.get(provider)
            if env_key and not os.getenv(env_key):
                return False
        
        # Check if model is in the supported list (if we have a predefined list)
        all_models = provider_info.get("chat_models", []) + provider_info.get("embedding_models", [])
        if all_models and model_name not in all_models:
            # For some providers like Ollama, we allow custom models
            if provider == "ollama":
                return True
            return False
        
        return True