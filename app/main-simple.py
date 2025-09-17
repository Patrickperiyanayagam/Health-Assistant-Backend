from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import json
import uuid
import os
import httpx
from datetime import datetime
from dotenv import load_dotenv
import PyPDF2
import io
from pinecone import Pinecone
import tempfile
import traceback
import asyncio
from concurrent.futures import ThreadPoolExecutor
import google.generativeai as genai
import re

# Load environment variables from .env file
load_dotenv()

app = FastAPI(title="Health Chatbot API", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5174",
        "http://127.0.0.1:5174"
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# In-memory storage for demo
sessions = {}
uploaded_documents = []

# Provider configurations matching study-material-platform exactly
PROVIDER_CONFIGS = {
    "ollama": {
        "requires_api_key": False,
        "supports_base_url": True,
        "default_base_url": "http://localhost:11434",
        "chat_models": [],  # Dynamic models from Ollama API
        "embedding_models": [],  # Dynamic models from Ollama API
        "default_models": []  # Dynamic models from Ollama API
    },
    "groq": {
        "requires_api_key": True,
        "supports_base_url": False,
        "chat_models": [
            "qwen/qwen3-32b",
            "meta-llama/llama-prompt-guard-2-86m", 
            "meta-llama/llama-4-maverick-17b-128e-instruct",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant"
        ],
        "embedding_models": [],
        "default_models": [
            "qwen/qwen3-32b",
            "meta-llama/llama-prompt-guard-2-86m", 
            "meta-llama/llama-4-maverick-17b-128e-instruct",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant"
        ]
    },
    "openrouter": {
        "requires_api_key": True,
        "supports_base_url": False,
        "chat_models": [
            "deepseek/deepseek-chat-v3.1:free",
            "qwen/qwen3-coder:free",
            "mistralai/mistral-small-3.2-24b-instruct:free",
            "meta-llama/llama-3.3-8b-instruct:free",
            "qwen/qwen3-235b-a22b:free",
            "deepseek/deepseek-r1-distill-llama-70b:free"
        ],
        "embedding_models": [],
        "default_models": [
            "deepseek/deepseek-chat-v3.1:free",
            "qwen/qwen3-coder:free",
            "mistralai/mistral-small-3.2-24b-instruct:free",
            "meta-llama/llama-3.3-8b-instruct:free",
            "qwen/qwen3-235b-a22b:free",
            "deepseek/deepseek-r1-distill-llama-70b:free"
        ]
    },
    "openai": {
        "requires_api_key": True,
        "supports_base_url": False,
        "chat_models": [],  # OpenAI removed from requirements
        "embedding_models": [],
        "default_models": []  # OpenAI removed from requirements
    },
    "gemini": {
        "requires_api_key": True,
        "supports_base_url": False,
        "chat_models": [
            "gemini-2.5-pro",
            "gemini-2.5-flash", 
            "gemini-2.5-flash-lite"
        ],
        "embedding_models": [],
        "default_models": [
            "gemini-2.5-pro",
            "gemini-2.5-flash", 
            "gemini-2.5-flash-lite"
        ]
    }
}

# Initialize Pinecone
pinecone_client = None
pinecone_index = None

def initialize_pinecone():
    """Initialize Pinecone client and index"""
    global pinecone_client, pinecone_index
    
    try:
        api_key = os.getenv("PINECONE_API_KEY")
        environment = os.getenv("PINECONE_ENVIRONMENT", "us-east-1-aws")
        index_name = os.getenv("PINECONE_INDEX_NAME", "new-medbot")
        
        if not api_key:
            print("Warning: PINECONE_API_KEY not found in environment variables")
            return False
            
        pinecone_client = Pinecone(api_key=api_key)
        
        # Check if index exists, create if not
        if index_name not in [index.name for index in pinecone_client.list_indexes()]:
            print(f"Creating Pinecone index: {index_name}")
            pinecone_client.create_index(
                name=index_name,
                dimension=1024,  # Dimension for mxbai-embed-large
                metric="cosine",
                spec={
                    "serverless": {
                        "cloud": "aws",
                        "region": environment
                    }
                }
            )
        
        pinecone_index = pinecone_client.Index(index_name)
        print(f"Pinecone initialized successfully with index: {index_name}")
        return True
        
    except Exception as e:
        print(f"Failed to initialize Pinecone: {e}")
        return False

async def get_embeddings(text: str, embedding_model: dict = None) -> List[float]:
    """Get embeddings from Ollama embedding model"""
    try:
        model_name = embedding_model.get("model_name", os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large:335m"))
        base_url = embedding_model.get("base_url", "http://localhost:11434")
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{base_url}/api/embeddings",
                json={
                    "model": model_name,
                    "prompt": text
                }
            )
            response.raise_for_status()
            
            data = response.json()
            return data.get("embedding", [])
            
    except Exception as e:
        print(f"Failed to get embeddings: {e}")
        return []

def extract_text_from_pdf(pdf_file) -> List[Dict[str, Any]]:
    """Extract text from PDF file and split into optimized chunks"""
    try:
        # Read PDF content
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        chunks = []
        chunk_size = int(os.getenv("CHUNK_SIZE", "300"))  # Smaller chunks for faster processing
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "30"))  # Reduced overlap
        
        for page_num, page in enumerate(pdf_reader.pages):
            try:
                text = page.extract_text()
                
                if not text or len(text.strip()) < 50:
                    continue  # Skip empty or very short pages
                
                # Clean and normalize text
                text = " ".join(text.split())  # Remove extra whitespace
                
                # Split text into sentences first for better semantic chunks
                sentences = text.split('. ')
                current_chunk = ""
                chunk_count = 0
                
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                        
                    # Check if adding this sentence would exceed chunk size
                    test_chunk = current_chunk + ". " + sentence if current_chunk else sentence
                    
                    if len(test_chunk.split()) <= chunk_size or not current_chunk:
                        current_chunk = test_chunk
                    else:
                        # Save current chunk and start new one
                        if len(current_chunk.strip()) > 30:  # Minimum chunk size
                            chunks.append({
                                "text": current_chunk.strip(),
                                "page": page_num + 1,
                                "chunk_id": f"page_{page_num + 1}_chunk_{chunk_count + 1}"
                            })
                            chunk_count += 1
                        
                        # Start new chunk with overlap
                        overlap_words = current_chunk.split()[-chunk_overlap:] if chunk_overlap > 0 else []
                        current_chunk = " ".join(overlap_words + [sentence])
                
                # Don't forget the last chunk
                if len(current_chunk.strip()) > 30:
                    chunks.append({
                        "text": current_chunk.strip(),
                        "page": page_num + 1,
                        "chunk_id": f"page_{page_num + 1}_chunk_{chunk_count + 1}"
                    })
                    
            except Exception as e:
                print(f"Failed to process page {page_num + 1}: {e}")
                continue
        
        print(f"Extracted {len(chunks)} chunks from PDF")
        return chunks
        
    except Exception as e:
        print(f"Failed to extract text from PDF: {e}")
        return []

async def process_chunk_embedding(chunk: Dict[str, Any], filename: str, embedding_model: dict = None):
    """Process a single chunk to get its embedding"""
    try:
        # Get embedding for the chunk
        embedding = await get_embeddings(chunk["text"], embedding_model)
        
        if not embedding:
            return None
            
        # Create unique ID for the chunk
        chunk_id = f"{filename}_{chunk['chunk_id']}"
        
        # Prepare metadata
        metadata = {
            "text": chunk["text"],
            "source": filename,
            "page": chunk["page"],
            "chunk_id": chunk["chunk_id"]
        }
        
        return {
            "id": chunk_id,
            "values": embedding,
            "metadata": metadata
        }
    except Exception as e:
        print(f"Failed to process chunk {chunk.get('chunk_id', 'unknown')}: {e}")
        return None

async def store_embeddings_in_pinecone(chunks: List[Dict[str, Any]], filename: str, embedding_model: dict = None):
    """Store document chunks and their embeddings in Pinecone with concurrent processing"""
    if not pinecone_index:
        raise HTTPException(status_code=500, detail="Pinecone not initialized")
    
    try:
        # Limit concurrent requests to avoid overwhelming Ollama
        max_concurrent = 3
        
        # Process chunks in smaller batches to avoid timeouts
        batch_size = 10
        vectors_to_upsert = []
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            
            # Create semaphore to limit concurrent requests
            semaphore = asyncio.Semaphore(max_concurrent)
            
            async def process_with_semaphore(chunk):
                async with semaphore:
                    return await process_chunk_embedding(chunk, filename, embedding_model)
            
            # Process batch concurrently
            tasks = [process_with_semaphore(chunk) for chunk in batch_chunks]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Collect successful results
            for result in batch_results:
                if result and not isinstance(result, Exception):
                    vectors_to_upsert.append(result)
            
            print(f"Processed batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size} - {len([r for r in batch_results if r and not isinstance(r, Exception)])} successful embeddings")
        
        if not vectors_to_upsert:
            raise HTTPException(status_code=500, detail="No embeddings could be generated")
        
        # Upsert to Pinecone in smaller batches
        pinecone_batch_size = 50
        successful_upserts = 0
        
        for i in range(0, len(vectors_to_upsert), pinecone_batch_size):
            batch = vectors_to_upsert[i:i + pinecone_batch_size]
            try:
                pinecone_index.upsert(vectors=batch)
                successful_upserts += len(batch)
                print(f"Upserted batch {i//pinecone_batch_size + 1} to Pinecone - {len(batch)} vectors")
            except Exception as e:
                print(f"Failed to upsert batch {i//pinecone_batch_size + 1}: {e}")
                # Continue with next batch
                continue
            
        print(f"Successfully stored {successful_upserts} embeddings for {filename}")
        return successful_upserts
        
    except Exception as e:
        print(f"Failed to store embeddings: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to store embeddings: {str(e)}")

async def query_pinecone(query: str, top_k: int = 3, embedding_model: dict = None) -> List[Dict[str, Any]]:
    """Query Pinecone for relevant documents"""
    if not pinecone_index:
        return []
        
    try:
        # Get query embedding
        query_embedding = await get_embeddings(query, embedding_model)
        
        if not query_embedding:
            return []
            
        # Query Pinecone
        results = pinecone_index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        # Format results
        formatted_results = []
        for match in results.matches:
            formatted_results.append({
                "text": match.metadata.get("text", ""),
                "source": match.metadata.get("source", ""),
                "page": match.metadata.get("page", 1),
                "score": match.score
            })
            
        return formatted_results
        
    except Exception as e:
        print(f"Failed to query Pinecone: {e}")
        return []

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
    if not key or key.strip() == "":
        return False
        
    # Check for placeholder values
    placeholder_patterns = [
        f"your_{provider}_api_key_here",
        "your_api_key_here",
        f"your_{provider}_key_here",
        "placeholder",
        "enter_your_key_here",
        "sk-xxx",
        "gsk-xxx"
    ]
    
    key_lower = key.lower().strip()
    for pattern in placeholder_patterns:
        if pattern in key_lower:
            return False
    
    # Additional validation for minimum key length
    if len(key.strip()) < 10:  # Most API keys are longer than 10 characters
        return False
        
    return True

async def get_ollama_models(base_url: str = None) -> List[str]:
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
        print(f"Failed to fetch Ollama models: {e}")
        return []

# Request/Response Models
class ModelConfiguration(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    provider: str
    model_name: str
    temperature: Optional[float] = 0.7
    base_url: Optional[str] = None
    max_tokens: Optional[int] = None

class ChatRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    message: str
    session_id: Optional[str] = None
    model_configuration: Optional[ModelConfiguration] = None
    language: Optional[str] = "en"

class ChatResponse(BaseModel):
    response: str
    sources: Optional[List[str]] = None
    session_id: str

class SymptomCheckRequest(BaseModel):
    symptoms: List[str]
    age: Optional[int] = None
    gender: Optional[str] = None
    duration_days: Optional[int] = None
    additional_info: Optional[str] = None
    language: Optional[str] = "en"
    model_configuration: Optional[ModelConfiguration] = None

class SymptomCheckResponse(BaseModel):
    urgency_assessment: str
    general_advice: str
    should_seek_medical_attention: bool
    emergency_warning: Optional[str] = None
    possible_conditions: Optional[List[Dict[str, Any]]] = None
    patient_condition_summary: Optional[str] = None
    urgency_explanation: Optional[str] = None
    parsed_sections: Optional[Dict[str, str]] = None

class ConfigurationRequest(BaseModel):
    provider: str
    model: str
    temperature: float
    max_tokens: int
    api_keys: Dict[str, str]
    base_urls: Dict[str, str]
    enable_translation: bool
    enable_rag: bool
    enable_symptom_checker: bool
    max_documents: int

@app.get("/")
async def root():
    return {"message": "Health Chatbot API is running", "status": "ok"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

async def call_ai_service(provider: str, model_name: str, message: str, context_docs: List[Dict[str, Any]] = None, **kwargs) -> str:
    """Route to appropriate AI service based on provider and model with RAG context"""
    try:
        # Prepare context from RAG documents
        context_text = ""
        if context_docs:
            context_text = "\n\nRelevant context from documents:\n"
            for i, doc in enumerate(context_docs, 1):
                context_text += f"\n{i}. From '{doc['source']}' (Page {doc['page']}):\n{doc['text']}\n"
        
        # Create enhanced prompt with context
        enhanced_message = message
        if context_text:
            enhanced_message = f"{message}\n{context_text}\n\nPlease provide a comprehensive answer based on both your knowledge and the provided context. If the context is relevant, please cite the source documents."
        
        if provider == "ollama":
            base_url = kwargs.get("base_url", "http://localhost:11434")
            
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{base_url}/api/generate",
                    json={
                        "model": model_name,
                        "prompt": enhanced_message,
                        "stream": False,
                        "options": {
                            "temperature": kwargs.get("temperature", 0.7),
                            "num_ctx": kwargs.get("max_tokens", 2000)
                        }
                    }
                )
                response.raise_for_status()
                data = response.json()
                return data.get("response", "No response from Ollama")
        
        elif provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise HTTPException(status_code=500, detail="Groq API key not configured")
            
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": enhanced_message}],
                        "temperature": kwargs.get("temperature", 0.7),
                        "max_tokens": kwargs.get("max_tokens", 2000)
                    }
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
        
        elif provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise HTTPException(status_code=500, detail="OpenRouter API key not configured")
            
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "HTTP-Referer": "http://localhost:8000",
                        "X-Title": "Health Chatbot"
                    },
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": enhanced_message}],
                        "temperature": kwargs.get("temperature", 0.7),
                        "max_tokens": kwargs.get("max_tokens", 4000)
                    }
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
        
        elif provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise HTTPException(status_code=500, detail="Gemini API key not configured")
            
            try:
                # Configure the Gemini API
                genai.configure(api_key=api_key)
                
                # Create the model
                model = genai.GenerativeModel(model_name)
                
                # Generate content
                response = model.generate_content(
                    enhanced_message,
                    generation_config=genai.types.GenerationConfig(
                        temperature=kwargs.get("temperature", 0.7),
                        max_output_tokens=kwargs.get("max_tokens", 2000)
                    )
                )
                
                return response.text
            except Exception as e:
                print(f"Gemini API error: {e}")
                raise HTTPException(status_code=500, detail=f"Gemini API error: {str(e)}")
        
        elif provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise HTTPException(status_code=500, detail="OpenAI API key not configured")
            
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": enhanced_message}],
                        "temperature": kwargs.get("temperature", 0.7),
                        "max_tokens": kwargs.get("max_tokens", 2000)
                    }
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
        
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported provider: {provider}")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI service error: {str(e)}")

@app.post("/api/chat/message", response_model=ChatResponse)
async def chat_message(request: ChatRequest):
    """Chat endpoint with RAG integration using configured models"""
    
    # Generate session ID if not provided
    if not request.session_id:
        request.session_id = f"health_session_{datetime.now().timestamp()}_{str(uuid.uuid4())[:8]}"
    
    # Initialize session if needed
    if request.session_id not in sessions:
        sessions[request.session_id] = {
            "messages": [],
            "created_at": datetime.now(),
            "language": request.language,
            "model_config": request.model_configuration.model_dump() if request.model_configuration else None
        }
    
    # Add user message to session
    sessions[request.session_id]["messages"].append({
        "role": "user",
        "content": request.message,
        "timestamp": datetime.now().isoformat()
    })
    
    # Get model configuration from request OR current stored config
    chat_model = None
    embedding_model = None
    
    if request.model_configuration:
        # Use the model configuration from the request
        chat_model = {
            "provider": request.model_configuration.provider,
            "model_name": request.model_configuration.model_name,
            "temperature": request.model_configuration.temperature or 0.7,
            "base_url": request.model_configuration.base_url or "http://localhost:11434",
            "max_tokens": request.model_configuration.max_tokens or 2000
        }
    else:
        # Use current stored configuration
        chat_model = current_model_config.get("chat_model", {
            "provider": "ollama",
            "model_name": "llama3.1:8b",
            "temperature": 0.7,
            "base_url": "http://localhost:11434",
            "max_tokens": 2000
        })
    
    # Get embedding model for RAG
    embedding_model = current_model_config.get("embedding_model", {
        "provider": "ollama",
        "model_name": os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large:335m"),
        "base_url": "http://localhost:11434"
    })
    
    try:
        # Check if API key is available for the provider
        if not check_api_key_available(chat_model["provider"]):
            raise HTTPException(
                status_code=400, 
                detail=f"API key not configured for provider: {chat_model['provider']}"
            )
        
        # Query Pinecone for relevant documents using RAG
        context_docs = []
        top_k = int(os.getenv("SIMILARITY_TOP_K", "3"))
        
        try:
            context_docs = await query_pinecone(
                query=request.message,
                top_k=top_k,
                embedding_model=embedding_model
            )
        except Exception as e:
            print(f"RAG query failed: {e}")
            # Continue without RAG context
        
        # Call the appropriate AI service with RAG context
        ai_response = await call_ai_service(
            provider=chat_model["provider"],
            model_name=chat_model["model_name"],
            message=request.message,
            context_docs=context_docs,
            temperature=chat_model["temperature"],
            base_url=chat_model.get("base_url"),
            max_tokens=chat_model["max_tokens"],
            language=request.language
        )
        
        # Prepare sources list
        sources = []
        if context_docs:
            sources = [doc["source"] for doc in context_docs]
        
        # Add health-specific context and sources
        health_context = ""
        message_lower = request.message.lower()
        
        if any(word in message_lower for word in ["fever", "headache", "pain", "sick", "symptoms"]):
            health_context = "\n\n⚠️ **Medical Disclaimer**: This is for informational purposes only. Always consult healthcare professionals for medical advice."
            if "Medical Safety Information" not in sources:
                sources.append("Medical Safety Information")
        elif any(word in message_lower for word in ["hello", "hi", "hey", "hii"]):
            health_context = "\n\nI'm your AI health assistant. I can provide general health information and guidance."
            if "Health Assistant Introduction" not in sources:
                sources.append("Health Assistant Introduction")
        
        if not sources:
            sources = ["General Health Information"]
        
        final_response = ai_response + health_context
        
        # Add assistant response to session
        sessions[request.session_id]["messages"].append({
            "role": "assistant",
            "content": final_response,
            "timestamp": datetime.now().isoformat(),
            "model_config": chat_model,
            "rag_sources": [doc["source"] for doc in context_docs] if context_docs else []
        })
        
        return ChatResponse(
            response=final_response,
            sources=sources,
            session_id=request.session_id
        )
        
    except Exception as e:
        # Error response
        error_message = f"Sorry, I encountered an error: {str(e)}"
        print(f"Chat error: {traceback.format_exc()}")
        
        sessions[request.session_id]["messages"].append({
            "role": "assistant",
            "content": error_message,
            "timestamp": datetime.now().isoformat(),
            "error": True
        })
        
        return ChatResponse(
            response=error_message,
            sources=["Error Response"],
            session_id=request.session_id
        )

def clean_medical_response(text: str) -> str:
    """Clean medical response text by removing markdown formatting and symbols"""
    if not text:
        return text
    
    # Remove markdown formatting
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Remove **bold**
    text = re.sub(r'\*(.*?)\*', r'\1', text)      # Remove *italic*
    text = re.sub(r'#{1,6}\s*', '', text)         # Remove # headers
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)  # Remove code blocks
    text = re.sub(r'`(.*?)`', r'\1', text)        # Remove inline code
    text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)  # Remove links, keep text
    
    # Remove excessive whitespace and newlines
    text = re.sub(r'\n\s*\n', '\n\n', text)       # Normalize multiple newlines
    text = re.sub(r'\s+', ' ', text)              # Normalize multiple spaces
    text = text.strip()
    
    return text

def extract_urgency_level(text: str) -> str:
    """Extract urgency level from the medical response text"""
    if not text:
        return "unknown"
    
    # Look for urgency level patterns
    urgency_patterns = [
        r'Level:\s*(emergency|high|medium|low)',
        r'Urgency.*?:\s*(emergency|high|medium|low)',
        r'urgency.*?level.*?:\s*(emergency|high|medium|low)',
        r'Level\s*-\s*(emergency|high|medium|low)',
        r'URGENCY.*?Level:\s*(emergency|high|medium|low)'
    ]
    
    text_lower = text.lower()
    for pattern in urgency_patterns:
        match = re.search(pattern, text_lower, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).lower()
    
    # Default fallback based on content keywords
    emergency_keywords = ["emergency", "911", "immediate", "urgent", "hospital", "emergency room"]
    high_urgency_keywords = ["serious", "concerning", "medical attention", "doctor", "healthcare provider"]
    
    if any(keyword in text_lower for keyword in emergency_keywords):
        return "emergency"
    elif any(keyword in text_lower for keyword in high_urgency_keywords):
        return "high"
    elif "low" in text_lower:
        return "low"
    
    return "medium"

def parse_medical_sections(text: str) -> dict:
    """Parse medical response into structured sections"""
    if not text:
        return {}
    
    sections = {}
    
    # Define section patterns
    section_patterns = {
        'urgency_assessment': r'URGENCY ASSESSMENT:?\s*(.*?)(?=POSSIBLE CONDITIONS|RECOMMENDATIONS|MEDICAL ADVICE|$)',
        'possible_conditions': r'POSSIBLE CONDITIONS:?\s*(.*?)(?=RECOMMENDATIONS|MEDICAL ADVICE|$)',
        'recommendations': r'RECOMMENDATIONS:?\s*(.*?)(?=MEDICAL ADVICE|$)',
        'medical_advice': r'MEDICAL ADVICE:?\s*(.*?)$'
    }
    
    for section_name, pattern in section_patterns.items():
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip()
            # Clean the content
            content = clean_medical_response(content)
            sections[section_name] = content
    
    return sections

async def create_symptom_description(symptoms: List[str], age: Optional[int], gender: Optional[str], 
                                   duration_days: Optional[int], additional_info: Optional[str]) -> str:
    """Create a comprehensive symptom description for embedding and AI analysis"""
    
    # Base symptom description
    symptom_list = ", ".join(symptoms)
    description = f"Patient presents with the following symptoms: {symptom_list}"
    
    # Add demographic information
    if age is not None:
        description += f". Patient age: {age} years old"
    
    if gender:
        description += f". Patient gender: {gender}"
    
    # Add duration information
    if duration_days is not None:
        if duration_days == 1:
            description += f". Symptoms have been present for 1 day"
        else:
            description += f". Symptoms have been present for {duration_days} days"
    
    # Add additional context
    if additional_info:
        description += f". Additional information: {additional_info}"
    
    # Add context for medical analysis
    description += ". Please provide medical analysis including possible conditions, urgency assessment, and recommendations."
    
    return description

def create_medical_analysis_prompt(symptom_description: str, context_docs: List[Dict[str, Any]] = None) -> str:
    """Create a fine-tuned medical prompt for symptom analysis"""
    
    # Base medical prompt with safety disclaimers
    base_prompt = f"""You are a medical AI assistant helping to analyze symptoms. Please provide a comprehensive medical analysis based on the following patient information:

{symptom_description}

IMPORTANT DISCLAIMERS:
- This is for informational purposes only and not a substitute for professional medical advice
- Always consult with qualified healthcare professionals for medical concerns
- In case of emergency, seek immediate medical attention

FORMATTING REQUIREMENTS:
- Provide your response in PLAIN TEXT format only
- Do NOT use any markdown formatting (**, *, #, etc.)
- Do NOT use bullet points or numbered lists with symbols
- Use simple paragraphs with clear section headings
- Keep your language professional but easy to understand
- CRITICAL: Start each section with the exact heading format shown below

Please provide your analysis in the following EXACT structured format using plain text:

URGENCY ASSESSMENT:
Level: [emergency/high/medium/low]
Explanation: [Brief rationale for urgency level including specific symptoms that support this assessment]

POSSIBLE CONDITIONS:
[List potential medical conditions that could match these symptoms. Include confidence levels and reasoning. Mention any red flags or concerning patterns. Use clear paragraphs without bullets.]

RECOMMENDATIONS:
[Immediate actions to take. When to seek medical care. Lifestyle modifications if applicable. Warning signs to watch for. Use clear paragraphs without bullets.]

MEDICAL ADVICE:
[Additional medical guidance, follow-up recommendations, and general care suggestions. Include when to return for evaluation.]

Be thorough but clear, and always err on the side of caution when assessing urgency. Remember to format your response in plain text without any markdown or special formatting."""

    # Add relevant medical context if available
    if context_docs:
        base_prompt += "\n\nRELEVANT MEDICAL INFORMATION FROM UPLOADED DOCUMENTS:\n"
        for i, doc in enumerate(context_docs, 1):
            base_prompt += f"\n{i}. From '{doc['source']}' (Page {doc['page']}):\n{doc['text']}\n"
        
        base_prompt += "\nPlease incorporate relevant information from these medical documents in your analysis and cite sources when applicable."

    return base_prompt

@app.post("/api/symptoms/check", response_model=SymptomCheckResponse)
async def check_symptoms_old(request: SymptomCheckRequest):
    """Legacy symptom checker endpoint - kept for backward compatibility"""
    return await analyze_symptoms_with_rag(request)

@app.post("/api/chat/symptom-check", response_model=SymptomCheckResponse)
async def analyze_symptoms_with_rag(request: SymptomCheckRequest):
    """Advanced symptom analyzer with RAG integration using configured AI models"""
    
    try:
        print(f"🏥 Starting symptom analysis for: {request.symptoms}")
        
        # Create comprehensive symptom description
        symptom_description = await create_symptom_description(
            request.symptoms, request.age, request.gender, 
            request.duration_days, request.additional_info
        )
        
        print(f"📝 Created symptom description: {symptom_description[:100]}...")
        
        # Get model configuration (use request config or current config)
        if request.model_configuration:
            chat_model = {
                "provider": request.model_configuration.provider,
                "model_name": request.model_configuration.model_name,
                "temperature": request.model_configuration.temperature or 0.7,
                "base_url": request.model_configuration.base_url or "http://localhost:11434",
                "max_tokens": request.model_configuration.max_tokens or 2000
            }
        else:
            chat_model = current_model_config.get("chat_model", {
                "provider": "ollama",
                "model_name": "llama3.2",
                "temperature": 0.7,
                "base_url": "http://localhost:11434",
                "max_tokens": 2000
            })
        
        # Check API key availability
        if not check_api_key_available(chat_model["provider"]):
            raise HTTPException(
                status_code=500,
                detail=f"API key not configured for provider: {chat_model['provider']}"
            )
        
        # Get embedding model for RAG
        embedding_model = current_model_config.get("embedding_model", {
            "provider": "ollama",
            "model_name": os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large:335m"),
            "base_url": "http://localhost:11434"
        })
        
        # Generate embedding for symptom description
        print("🔍 Generating embedding for symptom analysis...")
        embedding = await get_embeddings(symptom_description, embedding_model)
        
        # Query Pinecone for relevant medical documents
        context_docs = []
        if embedding and pinecone_index:
            try:
                print("📚 Querying Pinecone for relevant medical information...")
                query_response = pinecone_index.query(
                    vector=embedding,
                    top_k=3,  # Get top 3 most relevant documents
                    include_metadata=True,
                    namespace=""
                )
                
                context_docs = []
                for match in query_response.matches:
                    if match.score > 0.7:  # Only include highly relevant matches
                        context_docs.append({
                            "text": match.metadata.get("text", ""),
                            "source": match.metadata.get("source", "Unknown"),
                            "page": match.metadata.get("page", 1),
                            "score": match.score
                        })
                
                print(f"📖 Found {len(context_docs)} relevant medical documents")
                
            except Exception as e:
                print(f"⚠️ Pinecone query failed: {e}")
                context_docs = []
        
        # Create medical analysis prompt
        medical_prompt = create_medical_analysis_prompt(symptom_description, context_docs)
        
        # Call AI service for medical analysis
        print(f"🤖 Calling {chat_model['provider']} model: {chat_model['model_name']}")
        ai_response = await call_ai_service(
            provider=chat_model["provider"],
            model_name=chat_model["model_name"],
            message=medical_prompt,
            context_docs=context_docs,
            temperature=chat_model["temperature"],
            base_url=chat_model.get("base_url"),
            max_tokens=chat_model["max_tokens"]
        )
        
        print("✅ AI analysis completed")
        
        # Clean the AI response to remove markdown formatting
        cleaned_response = clean_medical_response(ai_response)
        
        # Parse AI response to extract structured information
        parsed_sections = parse_medical_sections(ai_response)
        
        # Extract urgency level from AI response using improved parsing
        urgency = extract_urgency_level(ai_response)
        
        # Get urgency explanation from parsed sections
        urgency_explanation = parsed_sections.get('urgency_assessment', '')
        
        # Create formatted advice from parsed sections or use cleaned response
        formatted_advice = ""
        if parsed_sections.get('urgency_assessment'):
            formatted_advice += f"URGENCY ASSESSMENT\\n{parsed_sections['urgency_assessment']}\\n\\n"
        if parsed_sections.get('possible_conditions'):
            formatted_advice += f"POSSIBLE CONDITIONS\\n{parsed_sections['possible_conditions']}\\n\\n"
        if parsed_sections.get('recommendations'):
            formatted_advice += f"RECOMMENDATIONS\\n{parsed_sections['recommendations']}\\n\\n"
        if parsed_sections.get('medical_advice'):
            formatted_advice += f"MEDICAL ADVICE\\n{parsed_sections['medical_advice']}"
        
        # Use formatted advice if available, otherwise use cleaned response
        final_advice = formatted_advice if formatted_advice.strip() else cleaned_response
        
        # Determine if medical attention is needed
        seek_attention = urgency in ["emergency", "high", "medium"]
        
        # Extract emergency warning if present
        emergency_warning = None
        if urgency == "emergency":
            emergency_warning = "These symptoms may require immediate medical attention. Please consult healthcare professionals or emergency services if symptoms are severe."
        
        # Create possible conditions based on context docs
        possible_conditions = []
        if context_docs:
            for i, doc in enumerate(context_docs[:2]):  # Include top 2 matches
                possible_conditions.append({
                    "disease_name": f"Condition from {doc['source']}",
                    "confidence_score": min(doc['score'], 0.9),  # Cap confidence
                    "matching_symptoms": request.symptoms,
                    "urgency_level": urgency,
                    "recommendation": cleaned_response[:200] + "..." if len(cleaned_response) > 200 else cleaned_response,
                    "sources": [{"title": doc['source'], "page": doc['page']}]
                })
        
        print(f"🎯 Analysis complete - Urgency: {urgency}, Seek attention: {seek_attention}")
        
        return SymptomCheckResponse(
            urgency_assessment=urgency,
            general_advice=final_advice,
            should_seek_medical_attention=seek_attention,
            emergency_warning=emergency_warning,
            possible_conditions=possible_conditions,
            patient_condition_summary=symptom_description,
            urgency_explanation=urgency_explanation,
            parsed_sections=parsed_sections
        )
        
    except Exception as e:
        print(f"❌ Error in symptom analysis: {e}")
        # Return a safe fallback response
        return SymptomCheckResponse(
            urgency_assessment="medium",
            general_advice="I encountered an error analyzing your symptoms. For your safety, please consult with a healthcare professional for proper medical evaluation of your symptoms.",
            should_seek_medical_attention=True,
            emergency_warning="Unable to complete symptom analysis. Please seek medical advice.",
            possible_conditions=[],
            patient_condition_summary=f"Patient presents with: {', '.join(request.symptoms)}"
        )

@app.post("/api/upload/documents")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload PDF documents and store embeddings in Pinecone with optimized processing"""
    
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    try:
        results = []
        total_chunks = 0
        start_time = datetime.now()
        
        # Get embedding model configuration
        embedding_model = current_model_config.get("embedding_model", {
            "provider": "ollama",
            "model_name": os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large:335m"),
            "base_url": "http://localhost:11434"
        })
        
        print(f"Starting upload processing for {len(files)} file(s)")
        
        for file_idx, file in enumerate(files):
            file_start_time = datetime.now()
            print(f"Processing file {file_idx + 1}/{len(files)}: {file.filename}")
            
            if not file.filename.lower().endswith('.pdf'):
                results.append({
                    "filename": file.filename,
                    "status": "failed",
                    "message": "Only PDF files are supported",
                    "chunks_processed": 0
                })
                continue
            
            try:
                # Check file size (limit to 15MB for performance)
                content = await file.read()
                file_size_mb = len(content) / (1024 * 1024)
                
                if file_size_mb > 15:
                    results.append({
                        "filename": file.filename,
                        "status": "failed",
                        "message": f"File too large ({file_size_mb:.1f}MB). Maximum size is 15MB.",
                        "chunks_processed": 0
                    })
                    continue
                
                print(f"Extracting text from {file.filename} ({file_size_mb:.1f}MB)")
                
                # Extract text from PDF
                chunks = extract_text_from_pdf(io.BytesIO(content))
                
                if not chunks:
                    results.append({
                        "filename": file.filename,
                        "status": "failed",
                        "message": "No text could be extracted from PDF",
                        "chunks_processed": 0
                    })
                    continue
                
                print(f"Extracted {len(chunks)} chunks, starting embedding generation")
                
                # Store embeddings in Pinecone with timeout handling
                try:
                    num_chunks = await asyncio.wait_for(
                        store_embeddings_in_pinecone(chunks, file.filename, embedding_model),
                        timeout=300  # 5 minute timeout per file
                    )
                    
                    # Track uploaded document
                    if file.filename not in uploaded_documents:
                        uploaded_documents.append(file.filename)
                    
                    total_chunks += num_chunks
                    
                    file_duration = (datetime.now() - file_start_time).total_seconds()
                    
                    results.append({
                        "filename": file.filename,
                        "status": "success",
                        "message": f"Successfully processed {num_chunks} chunks in {file_duration:.1f}s",
                        "chunks_processed": num_chunks,
                        "processing_time": f"{file_duration:.1f}s"
                    })
                    
                    print(f"Completed {file.filename}: {num_chunks} chunks in {file_duration:.1f}s")
                    
                except asyncio.TimeoutError:
                    results.append({
                        "filename": file.filename,
                        "status": "failed",
                        "message": "Processing timeout - file is too large or complex",
                        "chunks_processed": 0
                    })
                    print(f"Timeout processing {file.filename}")
                    
            except Exception as e:
                error_msg = f"Failed to process file: {str(e)}"
                print(f"Error processing {file.filename}: {error_msg}")
                
                results.append({
                    "filename": file.filename,
                    "status": "failed",
                    "message": error_msg,
                    "chunks_processed": 0
                })
        
        total_duration = (datetime.now() - start_time).total_seconds()
        
        return {
            "message": f"Processed {len(files)} file(s), {total_chunks} total chunks stored in {total_duration:.1f}s",
            "results": results,
            "total_chunks": total_chunks,
            "total_documents": len(uploaded_documents),
            "processing_time": f"{total_duration:.1f}s",
            "successful_files": len([r for r in results if r["status"] == "success"]),
            "failed_files": len([r for r in results if r["status"] == "failed"])
        }
        
    except Exception as e:
        print(f"Upload error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/api/documents/upload")  
async def upload_documents_legacy(files: List[str]):
    """Legacy endpoint for compatibility"""
    return await upload_documents(files)

@app.get("/api/documents")
async def get_documents():
    """Get list of uploaded documents"""
    return {
        "documents": uploaded_documents,
        "count": len(uploaded_documents)
    }

@app.delete("/api/documents")
async def clear_documents():
    """Clear all uploaded documents"""
    global uploaded_documents
    uploaded_documents = []
    return {"message": "All documents cleared successfully"}

@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session information"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "session_id": session_id,
        "created_at": sessions[session_id]["created_at"].isoformat(),
        "message_count": len(sessions[session_id]["messages"]),
        "language": sessions[session_id].get("language", "en")
    }

@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    """Get session messages"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "session_id": session_id,
        "messages": sessions[session_id]["messages"]
    }

@app.delete("/api/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear session messages"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    sessions[session_id]["messages"] = []
    return {"message": "Session cleared successfully"}

@app.post("/api/configuration")
async def update_configuration(config: ConfigurationRequest):
    """Mock configuration update"""
    return {
        "message": "Configuration updated successfully",
        "provider": config.provider,
        "model": config.model
    }

@app.post("/api/test-connection/{provider}")
async def test_connection(provider: str, credentials: Dict[str, Any]):
    """Mock connection test"""
    if provider == "ollama":
        return {"success": True, "message": "Ollama connection successful"}
    elif credentials.get("apiKey"):
        return {"success": True, "message": f"{provider.title()} connection successful"}
    else:
        return {"success": False, "message": "API key required"}

@app.get("/api/languages")
async def get_supported_languages():
    """Get supported languages"""
    return {
        "languages": [
            {"code": "en", "name": "English", "nativeName": "English"},
            {"code": "es", "name": "Spanish", "nativeName": "Español"},
            {"code": "fr", "name": "French", "nativeName": "Français"},
            {"code": "hi", "name": "Hindi", "nativeName": "हिंदी"},
            {"code": "zh", "name": "Chinese", "nativeName": "中文"},
            {"code": "ar", "name": "Arabic", "nativeName": "العربية"},
            {"code": "pt", "name": "Portuguese", "nativeName": "Português"},
            {"code": "ja", "name": "Japanese", "nativeName": "日本語"},
            {"code": "ko", "name": "Korean", "nativeName": "한국어"}
        ]
    }

# Config API endpoints
@app.get("/api/config/providers")
async def get_providers():
    """Get available AI providers and their configuration - matching study-material-platform"""
    try:
        providers_list = []
        
        for provider_name, provider_info in PROVIDER_CONFIGS.items():
            # For Ollama, fetch dynamic models
            if provider_name == "ollama":
                models = await get_ollama_models()
                chat_models = models
                embedding_models = [model for model in models if "embed" in model.lower()]
            else:
                chat_models = provider_info.get("chat_models", [])
                embedding_models = provider_info.get("embedding_models", [])
            
            # Create provider display names
            display_names = {
                "ollama": "Ollama (Local)",
                "groq": "Groq",
                "openrouter": "OpenRouter", 
                "openai": "OpenAI",
                "gemini": "Google Gemini"
            }
            
            # Create models list with capabilities
            models = []
            for model in chat_models:
                models.append({
                    "name": model,
                    "display_name": model,
                    "supports_chat": True,
                    "supports_embedding": False
                })
            
            for model in embedding_models:
                if model not in chat_models:  # Avoid duplicates
                    models.append({
                        "name": model,
                        "display_name": model,
                        "supports_chat": False,
                        "supports_embedding": True
                    })
            
            provider = {
                "name": provider_name,
                "display_name": display_names.get(provider_name, provider_name.title()),
                "requires_api_key": provider_info.get("requires_api_key", False),
                "models": models,
                "has_api_key": check_api_key_available(provider_name)
            }
            
            providers_list.append(provider)
        
        return {"providers": providers_list}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get providers: {str(e)}")

# Model configuration storage (in-memory for demo)
current_model_config = {
    "chat_model": {
        "provider": "ollama",
        "model_name": "llama3.1:8b",
        "temperature": 0.7,
        "base_url": "http://localhost:11434",
        "max_tokens": 2000
    },
    "embedding_model": {
        "provider": "ollama", 
        "model_name": os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large:335m"),
        "base_url": "http://localhost:11434"
    },
    "translation_model": {
        "provider": "ollama",
        "model_name": "llama3.1:8b",
        "base_url": "http://localhost:11434"
    }
}

@app.get("/api/config/models")
async def get_current_models():
    """Get current model configuration - matching study-material-platform structure"""
    try:
        return {
            "current_config": current_model_config,
            "health_settings": {
                "default_language": "en",
                "supported_languages": ["en", "hi", "es", "fr", "pt", "ar", "zh", "ja", "ko"],
                "safety_filters_enabled": True,
                "chunk_size": 500,
                "chunk_overlap": 50,
                "similarity_top_k": 5,
                "enable_symptom_checker": True,
                "enable_location_services": False
            },
            "safety_settings": {
                "enable_content_filtering": True,
                "enable_safety_checks": True,
                "max_response_length": 2000
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get current models: {str(e)}")

@app.post("/api/config/models")
async def update_model_configuration(config: Dict[str, Any]):
    """Update model configuration - matching study-material-platform structure"""
    try:
        global current_model_config
        
        # Validate the configuration
        if "chat_model" in config:
            chat_model = config["chat_model"]
            if not isinstance(chat_model, dict):
                raise HTTPException(status_code=400, detail="Invalid chat_model format")
            
            # Validate required fields
            required_fields = ["provider", "model_name"]
            for field in required_fields:
                if field not in chat_model:
                    raise HTTPException(status_code=400, detail=f"Missing required field: {field}")
            
            # Check if provider is supported
            if chat_model["provider"] not in PROVIDER_CONFIGS:
                raise HTTPException(status_code=400, detail=f"Unsupported provider: {chat_model['provider']}")
            
            # Check if API key is available for the provider
            if not check_api_key_available(chat_model["provider"]):
                raise HTTPException(status_code=400, detail=f"API key not configured for provider: {chat_model['provider']}")
            
            # Update chat model configuration
            current_model_config["chat_model"] = {
                "provider": chat_model["provider"],
                "model_name": chat_model["model_name"],
                "temperature": chat_model.get("temperature", 0.7),
                "base_url": chat_model.get("base_url", "http://localhost:11434"),
                "max_tokens": chat_model.get("max_tokens", 2000)
            }
        
        if "embedding_model" in config:
            embedding_model = config["embedding_model"]
            if isinstance(embedding_model, dict):
                current_model_config["embedding_model"] = {
                    "provider": embedding_model.get("provider", "ollama"),
                    "model_name": embedding_model.get("model_name", os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large:335m")),
                    "base_url": embedding_model.get("base_url", "http://localhost:11434")
                }
        
        if "translation_model" in config and config["translation_model"]:
            translation_model = config["translation_model"]
            if isinstance(translation_model, dict):
                current_model_config["translation_model"] = translation_model
        
        return {
            "message": "Model configuration updated successfully",
            "current_config": current_model_config
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update model configuration: {str(e)}")

@app.get("/api/config/models/{provider}")
async def get_provider_models(provider: str):
    """Get available models for a specific provider"""
    try:
        if provider not in PROVIDER_CONFIGS:
            raise HTTPException(status_code=404, detail=f"Provider '{provider}' not found")
        
        provider_info = PROVIDER_CONFIGS[provider].copy()
        
        # For Ollama, fetch dynamic models
        if provider == "ollama":
            models = await get_ollama_models()
            provider_info["chat_models"] = models
            provider_info["default_models"] = models
        
        return {
            "provider": provider,
            "models": provider_info
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get models for {provider}: {str(e)}")

@app.post("/api/config/test-connection/{provider}")
async def test_provider_connection(provider: str, base_url: str = None):
    """Test connection to an AI provider"""
    try:
        if provider not in PROVIDER_CONFIGS:
            raise HTTPException(status_code=400, detail=f"Unsupported provider: {provider}")
        
        provider_info = PROVIDER_CONFIGS[provider]
        
        # Check if API key is required and available
        if provider_info.get("requires_api_key", False):
            if not check_api_key_available(provider):
                return {
                    "success": False,
                    "message": f"API key not configured for {provider}"
                }
        
        # For Ollama, test the connection and fetch models
        if provider == "ollama":
            models = await get_ollama_models(base_url)
            return {
                "success": len(models) > 0,
                "message": f"Found {len(models)} models" if models else "No models found or Ollama not running",
                "available_models": models
            }
        
        # For other providers, return success if API key is available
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

@app.get("/api/config/status")
async def get_configuration_status():
    """Get overall configuration and provider status"""
    try:
        status = {}
        
        for provider_name in PROVIDER_CONFIGS.keys():
            try:
                # Simple status check
                has_api_key = check_api_key_available(provider_name)
                
                # Debug info for API key checking
                env_key = {
                    "groq": "GROQ_API_KEY",
                    "openrouter": "OPENROUTER_API_KEY", 
                    "openai": "OPENAI_API_KEY",
                    "gemini": "GEMINI_API_KEY"
                }.get(provider_name)
                
                debug_info = ""
                if env_key:
                    actual_key = os.getenv(env_key)
                    if actual_key:
                        debug_info = f"Key length: {len(actual_key)}, starts with: {actual_key[:8]}..."
                    else:
                        debug_info = "No key found in environment"
                
                status[provider_name] = {
                    "available": has_api_key,
                    "message": "API key configured" if has_api_key else "API key missing",
                    "has_api_key": has_api_key,
                    "debug": debug_info
                }
            except Exception as e:
                status[provider_name] = {
                    "available": False,
                    "message": f"Error: {str(e)}",
                    "has_api_key": False,
                    "debug": f"Exception: {str(e)}"
                }
        
        return {
            "status": "ok",
            "providers": status
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get configuration status: {str(e)}")

@app.get("/api/config/ollama/models")
async def get_ollama_models_endpoint(base_url: str = None):
    """Get available Ollama models from the local instance"""
    try:
        models = await get_ollama_models(base_url)
        
        return {
            "models": models,
            "count": len(models),
            "base_url": base_url or "http://localhost:11434"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get Ollama models: {str(e)}")

# Upload API status endpoints
@app.get("/api/upload/status")
async def get_upload_status():
    """Get upload service status"""
    return {
        "service": "Document Upload", 
        "status": "healthy",
        "total_documents": len(uploaded_documents)
    }

@app.get("/api/upload/sources")
async def get_upload_sources():
    """Get upload sources"""
    return {
        "sources": uploaded_documents,
        "total_count": len(uploaded_documents)
    }

# Chat API status endpoints  
@app.get("/api/chat/status")
async def get_chat_status():
    """Get chat service status"""
    return {
        "service": "Health Chat",
        "status": "healthy", 
        "total_sessions": len(sessions)
    }

# Translate API status endpoints
@app.get("/api/translate/status")
async def get_translate_status():
    """Get translation service status"""
    return {
        "service": "Translation",
        "status": "healthy",
        "supported_languages": 9
    }

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    print("🚀 Starting Health Chatbot API...")
    
    # Initialize Pinecone
    if initialize_pinecone():
        print("✅ Pinecone initialized successfully")
    else:
        print("⚠️ Pinecone initialization failed - RAG features will be limited")
    
    print("🔥 Health Chatbot API is ready!")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)