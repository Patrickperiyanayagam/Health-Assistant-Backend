import os
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import services
from app.services import (
    VectorService, HealthConfigService, IntentAndEntityService,
    SymptomChecker, TranslationService, HealthChatService
)

# Import API routers
from app.api import chat, upload, config, translate

# Global service instances
services = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management - startup and shutdown."""
    
    print("🚀 HEALTH CHATBOT - Starting up...")
    print(f"   Environment: {os.getenv('ENVIRONMENT', 'development')}")
    print(f"   Debug Mode: {os.getenv('DEBUG', 'false')}")
    
    try:
        # Initialize services in order of dependencies
        print("\n📋 Initializing services...")
        
        # 1. Vector service (Pinecone + embeddings)
        print("1️⃣ Initializing Vector Service...")
        vector_service = VectorService()
        services['vector'] = vector_service
        
        # 2. Configuration service
        print("2️⃣ Initializing Configuration Service...")
        config_service = HealthConfigService()
        services['config'] = config_service
        
        # 3. Intent and entity service
        print("3️⃣ Initializing Intent & Entity Service...")
        intent_service = IntentAndEntityService()
        services['intent'] = intent_service
        
        # 4. Symptom checker
        print("4️⃣ Initializing Symptom Checker...")
        symptom_checker = SymptomChecker()
        services['symptom'] = symptom_checker
        
        # 5. Translation service
        print("5️⃣ Initializing Translation Service...")
        translation_service = TranslationService()
        services['translation'] = translation_service
        
        # 6. Health chat service (depends on all others)
        print("6️⃣ Initializing Health Chat Service...")
        chat_service = HealthChatService(
            vector_service=vector_service,
            intent_service=intent_service,
            symptom_checker=symptom_checker,
            translation_service=translation_service
        )
        services['chat'] = chat_service
        
        # Set service references for configuration updates
        config_service.set_service_references(
            chat_service=chat_service,
            vector_service=vector_service,
            translation_service=translation_service
        )
        
        # Set service dependencies in API routers
        chat.set_chat_service(chat_service)
        upload.set_vector_service(vector_service)
        config.set_config_service(config_service)
        translate.set_translation_service(translation_service)
        
        print("\n✅ All services initialized successfully!")
        print("🌟 Health Chatbot is ready to serve!")
        
        yield
        
    except Exception as e:
        print(f"\n❌ Failed to initialize services: {str(e)}")
        raise e
    
    finally:
        # Cleanup
        print("\n🛑 Health Chatbot shutting down...")
        services.clear()
        print("✅ Cleanup completed")

# Create FastAPI app with lifespan management
app = FastAPI(
    title="Health Chatbot API",
    description="""
    AI-powered health chatbot providing intelligent health information and symptom checking.
    
    ## Features
    - 🤖 **AI Chat**: Intelligent health conversations with RAG-based responses
    - 🩺 **Symptom Checker**: Rule-based symptom analysis with medical guidance  
    - 🌐 **Multilingual**: Support for 9 languages with auto-translation
    - 📚 **Knowledge Base**: Upload medical documents for enhanced responses
    - 🔧 **Configurable**: Multiple AI providers (Ollama, Groq, OpenRouter, etc.)
    - 🛡️ **Safety**: Built-in safety filters and medical disclaimers
    
    ## Safety Notice
    This chatbot provides educational health information only and is not a substitute 
    for professional medical advice. Always consult qualified healthcare providers 
    for medical concerns.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],  # Frontend URLs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(chat.router)
app.include_router(upload.router)
app.include_router(config.router)
app.include_router(translate.router)

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "service": "Health Chatbot API",
        "version": "1.0.0",
        "status": "healthy",
        "description": "AI-powered health information and symptom checking service",
        "features": [
            "Intelligent health conversations",
            "Symptom checking and assessment", 
            "Multilingual support (9 languages)",
            "Medical document knowledge base",
            "Multiple AI model providers",
            "Safety filters and disclaimers"
        ],
        "endpoints": {
            "chat": "/api/chat/*",
            "upload": "/api/upload/*", 
            "config": "/api/config/*",
            "translate": "/api/translate/*",
            "docs": "/docs",
            "health": "/health"
        },
        "safety_notice": "This service provides educational information only. Always consult healthcare professionals for medical advice."
    }

@app.get("/health")
async def health_check():
    """Comprehensive health check for all services."""
    try:
        health_status = {
            "overall_status": "healthy",
            "timestamp": "",
            "services": {}
        }
        
        # Check each service
        for service_name, service in services.items():
            try:
                if hasattr(service, 'health_check'):
                    service_health = await service.health_check()
                    health_status["services"][service_name] = service_health
                else:
                    health_status["services"][service_name] = {
                        "status": "healthy",
                        "note": "No health check method available"
                    }
            except Exception as e:
                health_status["services"][service_name] = {
                    "status": "unhealthy",
                    "error": str(e)
                }
                health_status["overall_status"] = "degraded"
        
        # Set timestamp
        from datetime import datetime
        health_status["timestamp"] = datetime.utcnow().isoformat()
        
        return health_status
        
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "overall_status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    print(f"❌ Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": "An unexpected error occurred. Please try again later.",
            "type": type(exc).__name__
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions with consistent format."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )

if __name__ == "__main__":
    # Configuration from environment
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    debug = os.getenv("DEBUG", "false").lower() == "true"
    
    print(f"🚀 Starting Health Chatbot API...")
    print(f"   Host: {host}")
    print(f"   Port: {port}")
    print(f"   Debug: {debug}")
    
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info" if debug else "warning"
    )