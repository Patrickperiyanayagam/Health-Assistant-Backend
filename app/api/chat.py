from fastapi import APIRouter, HTTPException, Depends
from typing import List, Dict, Any
from app.models.schemas import (
    ChatRequest, ChatResponse, IntentExtractionRequest, 
    IntentExtractionResponse, SymptomCheckRequest, SymptomCheckResponse
)
from app.services import HealthChatService

router = APIRouter(prefix="/api/chat", tags=["Health Chat"])

# Dependency to get chat service - will be set in main.py
chat_service = None

def get_chat_service() -> HealthChatService:
    if chat_service is None:
        raise HTTPException(status_code=503, detail="Chat service not available")
    return chat_service

def set_chat_service(service: HealthChatService):
    global chat_service
    chat_service = service

@router.post("/message", response_model=ChatResponse)
async def send_chat_message(
    request: ChatRequest,
    service: HealthChatService = Depends(get_chat_service)
):
    """
    Send a health-related chat message and get AI response.
    
    This endpoint processes health queries with:
    - Intent detection (symptom check, FAQ, etc.)
    - Entity extraction (symptoms, age, duration)
    - Vector database search for medical context
    - Symptom checking if applicable
    - Multilingual support
    """
    try:
        response = await service.process_health_chat_message(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process chat message: {str(e)}"
        )

@router.post("/intent", response_model=IntentExtractionResponse)
async def extract_intent(
    request: IntentExtractionRequest,
    service: HealthChatService = Depends(get_chat_service)
):
    """
    Extract intent and entities from health-related text.
    
    Useful for understanding user queries and routing them appropriately.
    """
    try:
        result = await service.intent_service.detect_intent_and_extract_entities(
            request.text, request.language
        )
        
        return IntentExtractionResponse(
            intent=result["intent"],
            entities=result["entities"],
            confidence=result["confidence"]
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to extract intent: {str(e)}"
        )

@router.post("/symptom-check", response_model=SymptomCheckResponse)
async def check_symptoms(
    request: SymptomCheckRequest,
    service: HealthChatService = Depends(get_chat_service)
):
    """
    Perform symptom checking and get possible conditions.
    
    Returns:
    - Possible matching conditions with confidence scores
    - Urgency assessment
    - General health advice
    - Recommendations for seeking medical care
    """
    try:
        response = await service.symptom_checker.check_symptoms(
            symptoms=request.symptoms,
            age=request.age,
            gender=request.gender,
            duration_days=request.duration_days,
            additional_info=request.additional_info
        )
        
        # Add vector search context for the symptoms
        search_query = f"symptoms: {', '.join(request.symptoms)}"
        if request.age:
            search_query += f", age: {request.age}"
        
        context_sources = await service.vector_service.search_similar_documents(
            search_query, k=5
        )
        
        # Add sources to response
        response.sources = context_sources
        
        return response
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to check symptoms: {str(e)}"
        )

@router.get("/sessions/{session_id}/history")
async def get_conversation_history(
    session_id: str,
    service: HealthChatService = Depends(get_chat_service)
) -> Dict[str, Any]:
    """Get conversation history for a specific session."""
    try:
        history = await service.get_conversation_history(session_id)
        return {
            "session_id": session_id,
            "messages": history,
            "message_count": len(history)
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get conversation history: {str(e)}"
        )

@router.delete("/sessions/{session_id}")
async def clear_session(
    session_id: str,
    service: HealthChatService = Depends(get_chat_service)
) -> Dict[str, str]:
    """Clear conversation history for a session."""
    try:
        await service.clear_session(session_id)
        return {"message": f"Session {session_id} cleared successfully"}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear session: {str(e)}"
        )

@router.get("/status")
async def get_chat_status(
    service: HealthChatService = Depends(get_chat_service)
) -> Dict[str, Any]:
    """Get health chat service status and configuration."""
    try:
        health_check = await service.health_check()
        return {
            "service": "Health Chat",
            "status": health_check["status"],
            "model_info": {
                "provider": health_check.get("model_provider"),
                "model_name": health_check.get("model_name")
            },
            "capabilities": [
                "Intent Detection",
                "Entity Extraction", 
                "Symptom Checking",
                "Multilingual Support",
                "RAG-based Responses",
                "Conversation Memory"
            ],
            "supported_intents": [
                "symptom_check",
                "faq", 
                "vaccination",
                "nearby_center",
                "general_health"
            ]
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get chat status: {str(e)}"
        )