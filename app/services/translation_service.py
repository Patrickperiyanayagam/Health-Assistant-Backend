import os
from typing import Optional, Dict, Any
import httpx
from googletrans import Translator
from app.models.schemas import LanguageCode

class TranslationService:
    """Service for translating text between different languages."""
    
    def __init__(self):
        print("🌐 TRANSLATION SERVICE - Initializing")
        
        self.google_api_key = os.getenv("GOOGLE_TRANSLATE_API_KEY")
        self.translator = None
        
        # Initialize Google Translator (free version as fallback)
        try:
            self.translator = Translator()
            print("✅ Google Translator initialized (free version)")
        except Exception as e:
            print(f"⚠️ Failed to initialize translator: {e}")
        
        # Language mappings
        self.language_codes = {
            LanguageCode.ENGLISH: 'en',
            LanguageCode.HINDI: 'hi',
            LanguageCode.SPANISH: 'es',
            LanguageCode.FRENCH: 'fr',
            LanguageCode.PORTUGUESE: 'pt',
            LanguageCode.ARABIC: 'ar',
            LanguageCode.CHINESE: 'zh',
            LanguageCode.JAPANESE: 'ja',
            LanguageCode.KOREAN: 'ko'
        }
        
        print("✅ Translation Service initialized")
    
    async def translate_text(
        self,
        text: str,
        target_language: LanguageCode,
        source_language: Optional[LanguageCode] = None
    ) -> Dict[str, Any]:
        """Translate text to target language."""
        try:
            if not text.strip():
                return {
                    "translated_text": text,
                    "source_language": source_language or LanguageCode.ENGLISH,
                    "target_language": target_language,
                    "confidence": 1.0
                }
            
            target_code = self.language_codes[target_language]
            source_code = self.language_codes[source_language] if source_language else None
            
            # If source and target are the same, return original text
            if source_language and source_language == target_language:
                return {
                    "translated_text": text,
                    "source_language": source_language,
                    "target_language": target_language,
                    "confidence": 1.0
                }
            
            # Try Google Translate API first (if API key available)
            if self.google_api_key:
                result = await self._translate_with_api(text, target_code, source_code)
                if result:
                    return result
            
            # Fallback to free Google Translator
            if self.translator:
                result = await self._translate_with_free_service(text, target_code, source_code)
                if result:
                    return result
            
            # If all fails, return original text
            print(f"⚠️ Translation failed, returning original text")
            return {
                "translated_text": text,
                "source_language": source_language or LanguageCode.ENGLISH,
                "target_language": target_language,
                "confidence": 0.0
            }
            
        except Exception as e:
            print(f"❌ Translation error: {str(e)}")
            return {
                "translated_text": text,
                "source_language": source_language or LanguageCode.ENGLISH,
                "target_language": target_language,
                "confidence": 0.0
            }
    
    async def _translate_with_api(
        self, 
        text: str, 
        target_code: str, 
        source_code: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Translate using Google Translate API (paid)."""
        try:
            url = "https://translation.googleapis.com/language/translate/v2"
            
            params = {
                'key': self.google_api_key,
                'q': text,
                'target': target_code
            }
            
            if source_code:
                params['source'] = source_code
            
            async with httpx.AsyncClient() as client:
                response = await client.post(url, params=params)
                response.raise_for_status()
                
                data = response.json()
                
                if 'data' in data and 'translations' in data['data']:
                    translation = data['data']['translations'][0]
                    
                    # Map back to our language codes
                    detected_source = translation.get('detectedSourceLanguage', source_code)
                    source_lang = self._code_to_language(detected_source) if detected_source else LanguageCode.ENGLISH
                    target_lang = self._code_to_language(target_code)
                    
                    return {
                        "translated_text": translation['translatedText'],
                        "source_language": source_lang,
                        "target_language": target_lang,
                        "confidence": 0.9  # High confidence for API
                    }
                    
        except Exception as e:
            print(f"⚠️ Google Translate API failed: {str(e)}")
            return None
    
    async def _translate_with_free_service(
        self, 
        text: str, 
        target_code: str, 
        source_code: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Translate using free Google Translator library."""
        try:
            if source_code:
                result = self.translator.translate(text, src=source_code, dest=target_code)
            else:
                result = self.translator.translate(text, dest=target_code)
            
            # Map back to our language codes
            source_lang = self._code_to_language(result.src)
            target_lang = self._code_to_language(target_code)
            
            return {
                "translated_text": result.text,
                "source_language": source_lang,
                "target_language": target_lang,
                "confidence": 0.7  # Lower confidence for free service
            }
            
        except Exception as e:
            print(f"⚠️ Free translator failed: {str(e)}")
            return None
    
    def _code_to_language(self, code: str) -> LanguageCode:
        """Convert language code to LanguageCode enum."""
        code_to_enum = {v: k for k, v in self.language_codes.items()}
        return code_to_enum.get(code, LanguageCode.ENGLISH)
    
    async def detect_language(self, text: str) -> LanguageCode:
        """Detect the language of the given text."""
        try:
            if not text.strip():
                return LanguageCode.ENGLISH
            
            if self.translator:
                detected = self.translator.detect(text)
                return self._code_to_language(detected.lang)
                
        except Exception as e:
            print(f"⚠️ Language detection failed: {str(e)}")
        
        return LanguageCode.ENGLISH
    
    def is_translation_needed(
        self, 
        source_language: LanguageCode, 
        target_language: LanguageCode
    ) -> bool:
        """Check if translation is needed between two languages."""
        return source_language != target_language
    
    async def translate_if_needed(
        self,
        text: str,
        source_language: LanguageCode,
        target_language: LanguageCode
    ) -> str:
        """Translate text only if source and target languages are different."""
        if not self.is_translation_needed(source_language, target_language):
            return text
        
        result = await self.translate_text(text, target_language, source_language)
        return result["translated_text"]
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get list of supported languages."""
        return {
            'en': 'English',
            'hi': 'Hindi (हिंदी)',
            'es': 'Spanish (Español)',
            'fr': 'French (Français)',
            'pt': 'Portuguese (Português)',
            'ar': 'Arabic (العربية)',
            'zh': 'Chinese (中文)',
            'ja': 'Japanese (日本語)',
            'ko': 'Korean (한국어)'
        }
    
    def update_model_config(self, provider: str, api_key: Optional[str] = None):
        """Update translation service configuration."""
        try:
            if provider == "google" and api_key:
                self.google_api_key = api_key
                print("✅ Google Translate API key updated")
            else:
                print(f"⚠️ Unsupported translation provider: {provider}")
                
        except Exception as e:
            print(f"❌ Failed to update translation config: {str(e)}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Check the health of translation service."""
        try:
            # Test translation with a simple phrase
            test_result = await self.translate_text(
                "Hello", 
                LanguageCode.SPANISH, 
                LanguageCode.ENGLISH
            )
            
            return {
                "status": "healthy",
                "has_api_key": bool(self.google_api_key),
                "has_translator": bool(self.translator),
                "test_translation_success": test_result["confidence"] > 0
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "has_api_key": bool(self.google_api_key),
                "has_translator": bool(self.translator)
            }