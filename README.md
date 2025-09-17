# Health Chatbot Backend API

A comprehensive **FastAPI-based backend** for an AI-powered health chatbot with multi-provider AI support, RAG (Retrieval-Augmented Generation), and advanced symptom analysis capabilities.

## 🏗️ Architecture Overview

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (React)                          │
├─────────────────────────────────────────────────────────────┤
│                  FastAPI Backend                            │
├─────────────┬─────────────┬─────────────┬─────────────────┤
│   Chat API  │  Upload API │ Config API  │  Symptom API     │
├─────────────┼─────────────┼─────────────┼─────────────────┤
│           Multi-Provider AI Engine                         │
├─────────────┬─────────────┬─────────────┬─────────────────┤
│   Ollama    │    Groq     │ OpenRouter  │  Gemini/OpenAI  │
├─────────────┴─────────────┴─────────────┴─────────────────┤
│                Vector Database (Pinecone)                   │
├─────────────────────────────────────────────────────────────┤
│              Document Processing & RAG                      │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

1. **FastAPI Application** - High-performance async web framework
2. **Multi-Provider AI Engine** - Support for 5+ AI providers  
3. **RAG System** - Document-based context enhancement
4. **Vector Database** - Pinecone for semantic search
5. **Document Processing** - PDF, DOC, DOCX, TXT support
6. **Symptom Analysis** - Advanced medical AI analysis

## 🛠️ Setup Instructions

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install SpaCy model for entity extraction
python -m spacy download en_core_web_sm
```

### 2. Environment Configuration

Create `.env` file from template:
```bash
cp .env.example .env
```

**Required Environment Variables:**
```env
# Pinecone Configuration (Required)
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=us-east-1-aws
PINECONE_INDEX_NAME=health-chatbot-index

# AI Model Provider Keys (Choose your providers)
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
OPENAI_API_KEY=your_openai_api_key
GEMINI_API_KEY=your_gemini_api_key

# Ollama Configuration (for local AI)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=mxbai-embed-large:335m
OLLAMA_CHAT_MODEL=llama3.2

# Optional: Translation Service
GOOGLE_TRANSLATE_API_KEY=your_google_translate_api_key

# Server Configuration
HOST=0.0.0.0
PORT=8000
DEBUG=true
```

### 3. Pinecone Setup

1. **Create Pinecone Account**: Sign up at [pinecone.io](https://pinecone.io)
2. **Create Index**: 
   - Name: `health-chatbot-index`
   - Dimension: `1024` (for mxbai-embed-large) or `1536` (for OpenAI embeddings)
   - Metric: `cosine`
   - Cloud: `AWS`
   - Region: `us-east-1`

3. **Get API Key**: Copy from Pinecone dashboard to `.env`

### 4. Ollama Setup (Recommended)

```bash
# Install Ollama
brew install ollama  # macOS
# or visit https://ollama.ai for other platforms

# Start Ollama service
ollama serve

# Pull required models
ollama pull llama3.2              # Chat model
ollama pull mxbai-embed-large:335m # Embedding model
```

### 5. Alternative AI Providers

Instead of or in addition to Ollama, configure other providers:

**Groq (Fast inference)**
```bash
# Get API key from https://console.groq.com
export GROQ_API_KEY="your_groq_key"
```

**OpenRouter (Multiple models)**
```bash
# Get API key from https://openrouter.ai
export OPENROUTER_API_KEY="your_openrouter_key"
```

**Google Gemini**
```bash
# Get API key from https://makersuite.google.com
export GEMINI_API_KEY="your_gemini_key"
```

## 🚀 Running the Server

### Development Mode

**Option 1: Simple single-file application (Recommended for development)**
```bash
# Activate virtual environment
source venv/bin/activate

# Run the simplified application
python app/main-simple.py

# Server will be available at:
# - API: http://localhost:8000
# - Docs: http://localhost:8000/docs
# - Health Check: http://localhost:8000/health
```

**Option 2: Modular application**
```bash
# Activate virtual environment
source venv/bin/activate

# Start server with auto-reload
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Server will be available at:
# - API: http://localhost:8000
# - Docs: http://localhost:8000/docs
# - ReDoc: http://localhost:8000/redoc
```

### Production Mode
```bash
# Install production server
pip install gunicorn

# Run with Gunicorn
gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## 📚 Service Components

### Health Chat Service
**File**: `app/services/health_chat_service.py`

Main orchestrator for health conversations using LangGraph:
- Intent detection and entity extraction
- Context retrieval from vector database
- Symptom checking when applicable
- Response generation with safety disclaimers
- Multilingual support with translation

**Key Methods**:
- `process_health_chat_message()` - Main conversation pipeline
- `update_model_config()` - Change AI models dynamically
- `get_conversation_history()` - Retrieve chat history

### Vector Service
**File**: `app/services/vector_service.py`

Manages Pinecone vector database operations:
- Document processing and chunking
- Embedding generation and storage
- Semantic similarity search
- Knowledge base management

**Key Methods**:
- `process_document()` - Add documents to knowledge base
- `search_similar_documents()` - RAG context retrieval
- `clear_vector_store()` - Reset knowledge base

### Intent & Entity Service
**File**: `app/services/intent_service.py`

Natural language understanding for health queries:
- Intent classification (symptom_check, faq, vaccination, etc.)
- Health entity extraction (symptoms, age, duration)
- Emergency keyword detection
- Language detection

**Supported Intents**:
- `symptom_check` - User describing symptoms
- `faq` - General health questions
- `vaccination` - Vaccine inquiries
- `nearby_center` - Location-based health services
- `general_health` - Health and wellness topics

### Symptom Checker
**File**: `app/services/symptom_checker.py`

Rule-based medical symptom analysis:
- Disease-symptom mapping database
- Confidence scoring algorithms
- Urgency assessment (low/medium/high/emergency)
- Age and duration-based adjustments

**Disease Database Includes**:
- Dengue fever, Malaria, Typhoid
- Influenza, Gastroenteritis
- Migraine, Hypertension
- Extensible for additional conditions

### Translation Service
**File**: `app/services/translation_service.py`

Multilingual support with automatic translation:
- Google Translate API integration
- Fallback to free translation service
- Language detection
- 9 supported languages

### Model Factory
**File**: `app/services/model_factory.py`

Multi-provider AI model management:
- Dynamic model creation for different providers
- Configuration validation
- Provider-specific parameter handling

**Supported Providers**:
- **Ollama** - Local models (no API key needed)
- **Groq** - Fast cloud inference
- **OpenRouter** - Multiple model access
- **OpenAI** - GPT models and embeddings
- **Google Gemini** - Google's AI models

### Configuration Service
**File**: `app/services/config_service.py`

Centralized configuration management:
- Model configuration persistence
- Health-specific settings
- Service coordination for config updates
- API key management

## 🧪 API Reference

### Health Chat Endpoints

**POST /api/chat/message**
```json
{
  "message": "I have fever and headache for 2 days",
  "language": "en",
  "session_id": "optional_session_id",
  "location": {"lat": 12.97, "lon": 77.59}
}
```

**POST /api/chat/symptom-check**
```json
{
  "symptoms": ["fever", "headache", "fatigue"],
  "age": 25,
  "duration_days": 3,
  "additional_info": "High fever at night"
}
```

### Document Upload Endpoints

**POST /api/upload/documents**
- Upload PDF, DOC, DOCX, or TXT files
- Automatic processing and indexing
- Supports multiple files

**DELETE /api/upload/documents**
- Clear entire knowledge base
- Removes all uploaded documents

### Configuration Endpoints

**POST /api/config/models**
```json
{
  "chat_model": {
    "provider": "ollama",
    "model_name": "llama3.2",
    "temperature": 0.7
  },
  "embedding_model": {
    "provider": "ollama", 
    "model_name": "mxbai-embed-large:335m"
  }
}
```

**GET /api/config/providers**
- List all available AI providers
- Show supported models for each provider
- API key requirements

### Translation Endpoints

**POST /api/translate/text**
```json
{
  "text": "Hello, how are you?",
  "target_language": "hi",
  "source_language": "en"
}
```

## 🔧 Customization

### Adding New Diseases to Symptom Checker

Edit `app/services/symptom_checker.py`:

```python
def _initialize_disease_database(self):
    return {
        "your_disease": {
            "name": "Disease Name",
            "symptoms": ["symptom1", "symptom2"],
            "severity_weights": {"symptom1": 0.9, "symptom2": 0.7},
            "description": "Disease description",
            "urgency_factors": ["severe symptom"],
            "recommendations": ["advice1", "advice2"],
            "warning_signs": ["emergency sign"]
        }
    }
```

### Adding New AI Providers

Edit `app/services/model_factory.py`:

```python
elif provider == "your_provider":
    return YourProviderChat(
        api_key=api_key,
        model_name=model_name,
        temperature=temperature
    )
```

### Custom Health Prompts

Edit `app/services/health_chat_service.py` to modify prompt templates:

```python
def _initialize_health_prompts(self):
    return {
        "custom_prompt": ChatPromptTemplate.from_messages([
            ("system", "Your custom system prompt..."),
            ("human", "{input}")
        ])
    }
```

## 🧪 Testing

### Run Tests
```bash
# Install test dependencies
pip install pytest pytest-asyncio

# Run all tests
pytest

# Run with coverage
pytest --cov=app tests/

# Run specific test file
pytest tests/test_health_chat.py
```

### Manual Testing

1. **Health Check**: `GET /health`
2. **Model Configuration**: `GET /api/config/providers`
3. **Chat Test**: `POST /api/chat/message`
4. **Document Upload**: `POST /api/upload/documents`

## 🔍 Monitoring and Debugging

### Logging

The application uses structured logging:
```python
import logging
logging.basicConfig(level=logging.INFO)
```

### Health Checks

- **Service Health**: `GET /health`
- **Individual Services**: Each service has a `health_check()` method
- **Vector Database**: Check Pinecone connection status
- **AI Models**: Validate model accessibility

### Common Issues

1. **Pinecone Connection Errors**
   - Verify API key and index name
   - Check internet connectivity
   - Ensure index dimension matches embedding model

2. **Ollama Model Not Found**
   ```bash
   ollama pull llama3.2
   ollama pull mxbai-embed-large:335m
   ```

3. **SpaCy Model Missing**
   ```bash
   python -m spacy download en_core_web_sm
   ```

4. **Memory Issues**
   - Monitor embedding model memory usage
   - Consider smaller models for limited resources

## 🚀 Deployment

### Docker Deployment
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ app/
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Environment Variables for Production
```env
ENVIRONMENT=production
DEBUG=false
LOG_LEVEL=warning
```

### Scaling Considerations

- Use Redis for session storage in multi-instance deployments
- Consider async processing for document uploads
- Implement caching for frequent vector searches
- Monitor Pinecone usage and costs

---

**🏥 Ready to serve health information with AI precision!**