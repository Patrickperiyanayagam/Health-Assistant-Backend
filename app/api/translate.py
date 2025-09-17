from fastapi import APIRouter, HTTPException, Depends
from typing import Dict, Any
from app.models.schemas import (
    TranslationRequest, TranslationResponse, LanguageCode
)
from app.services import TranslationService

router = APIRouter(prefix="/api/translate", tags=["Translation"])

# Dependency to get translation service - will be set in main.py
translation_service = None

def get_translation_service() -> TranslationService:
    if translation_service is None:
        raise HTTPException(status_code=503, detail="Translation service not available")
    return translation_service

def set_translation_service(service: TranslationService):
    global translation_service
    translation_service = service

@router.post("/text", response_model=TranslationResponse)
async def translate_text(
    request: TranslationRequest,
    service: TranslationService = Depends(get_translation_service)
):
    """
    Translate text between supported languages.
    
    Supports automatic language detection if source language is not specified.
    Uses Google Translate API (if configured) or falls back to free service.
    """
    try:
        result = await service.translate_text(
            text=request.text,
            target_language=request.target_language,
            source_language=request.source_language
        )
        
        return TranslationResponse(
            translated_text=result["translated_text"],
            source_language=result["source_language"],
            target_language=result["target_language"],
            confidence=result.get("confidence")
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Translation failed: {str(e)}"
        )

@router.post("/detect-language")
async def detect_language(
    text: str,
    service: TranslationService = Depends(get_translation_service)
) -> Dict[str, Any]:
    """
    Detect the language of the provided text.
    
    Returns the detected language code and confidence level.
    """
    try:
        detected_language = await service.detect_language(text)
        
        return {
            "text": text,
            "detected_language": detected_language,
            "language_name": service.get_supported_languages().get(
                detected_language.value, "Unknown"
            )
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Language detection failed: {str(e)}"
        )

@router.get("/languages")
async def get_supported_languages(
    service: TranslationService = Depends(get_translation_service)
) -> Dict[str, Any]:
    """Get list of supported languages for translation."""
    try:
        return {
            "supported_languages": service.get_supported_languages(),
            "total_count": len(service.get_supported_languages())
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get supported languages: {str(e)}"
        )

@router.get("/status")
async def get_translation_status(
    service: TranslationService = Depends(get_translation_service)
) -> Dict[str, Any]:
    """Get translation service status and configuration."""
    try:
        health_check = await service.health_check()
        
        return {
            "service": "Translation",
            "status": health_check["status"],
            "capabilities": {
                "has_api_key": health_check.get("has_api_key", False),
                "has_translator": health_check.get("has_translator", False),
                "test_translation_success": health_check.get("test_translation_success", False)
            },
            "supported_languages": len(service.get_supported_languages()),
            "features": [
                "Text Translation",
                "Language Detection",
                "Automatic Fallback",
                "Multi-provider Support"
            ]
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get translation status: {str(e)}"
        )