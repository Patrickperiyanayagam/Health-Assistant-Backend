import asyncio
import os
import uuid
from typing import List, Dict, Any, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict
from app.services.vector_service import VectorService
from app.services.model_factory import ModelFactory
from app.services.intent_service import IntentAndEntityService
from app.services.symptom_checker import SymptomChecker
from app.services.translation_service import TranslationService
from app.models.schemas import (
    ChatRequest, ChatResponse, IntentType, LanguageCode, SourceDocument
)

class HealthChatState(TypedDict):
    messages: List[BaseMessage]
    context: str
    intent: str
    entities: Dict[str, Any]
    language: str
    session_id: str

class HealthChatService:
    """
    Health-focused chat service with intent detection, symptom checking, 
    and multilingual support using LangGraph for memory management.
    """
    
    def __init__(
        self,
        vector_service: VectorService,
        intent_service: IntentAndEntityService,
        symptom_checker: SymptomChecker,
        translation_service: TranslationService
    ):
        print("💬 HEALTH CHAT SERVICE - Initializing")
        
        self.vector_service = vector_service
        self.intent_service = intent_service
        self.symptom_checker = symptom_checker
        self.translation_service = translation_service
        
        # LangGraph setup
        self.memory = SqliteSaver.from_conn_string(":memory:")
        self.graph = None
        
        # Model configuration
        self.current_config = None
        self.llm = None
        
        # Health-specific prompts
        self.prompts = self._initialize_health_prompts()
        
        # Initialize with default configuration
        self._initialize_default_config()
        self._create_health_graph()
        
        print("✅ Health Chat Service initialized successfully")
    
    def _initialize_default_config(self):
        """Initialize with default model configuration."""
        self.current_config = {
            "provider": "ollama",
            "model_name": "llama3.2",
            "temperature": 0.7,
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            "max_tokens": 2048
        }
        
        # Create LLM instance
        self.llm = ModelFactory.create_chat_model(
            provider=self.current_config["provider"],
            model_name=self.current_config["model_name"],
            temperature=self.current_config["temperature"],
            base_url=self.current_config.get("base_url"),
            max_tokens=self.current_config.get("max_tokens")
        )
        
        print(f"🤖 Chat model initialized: {self.current_config['provider']}/{self.current_config['model_name']}")
    
    def _initialize_health_prompts(self) -> Dict[str, ChatPromptTemplate]:
        """Initialize health-specific prompt templates."""
        return {
            "general_health": ChatPromptTemplate.from_messages([
                ("system", """You are a helpful AI health assistant providing accurate, empathetic health information. 

CRITICAL SAFETY GUIDELINES:
- Always recommend consulting healthcare professionals for medical concerns
- Never provide specific medical diagnoses or treatment prescriptions
- Include appropriate disclaimers about AI limitations
- Encourage seeking emergency care for serious symptoms
- Be culturally sensitive and respectful

Based on the provided context from medical documents, answer health questions clearly and safely.

Context from medical documents:
{context}

User's detected intent: {intent}
Extracted health entities: {entities}
User's language: {language}

Provide a helpful, accurate response while being clear about limitations. If the context doesn't contain relevant information, state this clearly and provide general guidance to consult healthcare providers."""),
                ("human", "{input}")
            ]),
            
            "symptom_assessment": ChatPromptTemplate.from_messages([
                ("system", """You are an AI health assistant helping with symptom assessment. You have access to symptom checking results and medical document context.

IMPORTANT SAFETY NOTES:
- This is NOT a medical diagnosis - emphasize this clearly
- Always recommend professional medical evaluation
- Provide supportive information based on medical literature
- Be empathetic and non-alarming while being appropriately cautious

Symptom Analysis Results:
{symptom_results}

Supporting Medical Context:
{context}

User Information:
- Intent: {intent}
- Language: {language}
- Entities: {entities}

Provide a helpful response that:
1. Acknowledges their symptoms with empathy
2. Shares general information from medical literature
3. Explains the symptom analysis (if available)
4. Clearly states this is not a diagnosis
5. Recommends appropriate next steps
6. Includes urgency guidance if relevant"""),
                ("human", "{input}")
            ]),
            
            "emergency_response": ChatPromptTemplate.from_messages([
                ("system", """⚠️ EMERGENCY HEALTH RESPONSE PROTOCOL ⚠️

The user has described symptoms that may require immediate medical attention.

Your response must:
1. Clearly recommend seeking immediate emergency medical care
2. Provide emergency contact guidance
3. Give brief first aid information if appropriate
4. Remain calm and supportive
5. Avoid detailed medical advice

Context: {context}
User Intent: {intent}
Emergency Indicators: {entities}
Language: {language}

Respond with urgent but calm guidance."""),
                ("human", "{input}")
            ])
        }
    
    def _create_health_graph(self):
        """Create the LangGraph for health conversation management."""
        print("🕸️ Creating health conversation graph")
        
        def health_chatbot_node(state: HealthChatState):
            """Main health chatbot processing node."""
            try:
                messages = state["messages"]
                latest_message = messages[-1].content if messages else ""
                
                # Get context, intent, and entities from state
                context = state.get("context", "")
                intent = state.get("intent", "unknown")
                entities = state.get("entities", {})
                language = state.get("language", "en")
                
                # Select appropriate prompt based on intent and urgency
                prompt_template = self._select_prompt_template(intent, entities)
                
                # Format the prompt
                formatted_prompt = prompt_template.format(
                    context=context,
                    intent=intent,
                    entities=entities,
                    language=language,
                    input=latest_message,
                    symptom_results=entities.get("symptom_results", "")
                )
                
                # Generate response
                response = self.llm.invoke(formatted_prompt)
                response_content = response.content if hasattr(response, 'content') else str(response)
                
                # Add safety disclaimer if needed
                if intent in ["symptom_check", "emergency"]:
                    response_content = self._add_safety_disclaimer(response_content, language)
                
                # Add assistant message to conversation
                assistant_message = AIMessage(content=response_content)
                
                return {
                    "messages": state["messages"] + [assistant_message],
                    "context": context,
                    "intent": intent,
                    "entities": entities,
                    "language": language,
                    "session_id": state["session_id"]
                }
                
            except Exception as e:
                print(f"❌ Health chatbot node error: {str(e)}")
                # Return safe fallback response
                fallback_msg = "I apologize, but I'm experiencing technical difficulties. Please consult a healthcare professional for medical concerns."
                return {
                    "messages": state["messages"] + [AIMessage(content=fallback_msg)],
                    "context": state.get("context", ""),
                    "intent": state.get("intent", "unknown"),
                    "entities": state.get("entities", {}),
                    "language": state.get("language", "en"),
                    "session_id": state["session_id"]
                }
        
        # Create state graph
        graph_builder = StateGraph(HealthChatState)
        
        # Add nodes and edges
        graph_builder.add_node("chatbot", health_chatbot_node)
        graph_builder.set_entry_point("chatbot")
        graph_builder.add_edge("chatbot", END)
        
        # Compile graph
        self.graph = graph_builder.compile(checkpointer=self.memory)
        print("✅ Health conversation graph created")
    
    def _select_prompt_template(self, intent: str, entities: Dict[str, Any]) -> ChatPromptTemplate:
        """Select appropriate prompt template based on intent and entities."""
        # Check for emergency indicators
        if entities.get("emergency_keywords") or intent == "emergency":
            return self.prompts["emergency_response"]
        
        # Check for symptom-related queries
        if intent == "symptom_check" or entities.get("symptoms"):
            return self.prompts["symptom_assessment"]
        
        # Default to general health assistant
        return self.prompts["general_health"]
    
    def _add_safety_disclaimer(self, response: str, language: str) -> str:
        """Add appropriate safety disclaimer to health responses."""
        disclaimers = {
            "en": "\n\n⚠️ **Important Disclaimer**: This information is for educational purposes only and is not a substitute for professional medical advice. Please consult a qualified healthcare provider for proper diagnosis and treatment.",
            "hi": "\n\n⚠️ **महत्वपूर्ण अस्वीकरण**: यह जानकारी केवल शैक्षिक उद्देश्यों के लिए है और पेशेवर चिकित्सा सलाह का विकल्प नहीं है। उचित निदान और उपचार के लिए कृपया एक योग्य स्वास्थ्य सेवा प्रदाता से सलाह लें।",
            "es": "\n\n⚠️ **Descargo de Responsabilidad Importante**: Esta información es solo para fines educativos y no sustituye el consejo médico profesional. Consulte a un proveedor de atención médica calificado para un diagnóstico y tratamiento adecuados."
        }
        
        disclaimer = disclaimers.get(language, disclaimers["en"])
        return response + disclaimer
    
    async def process_health_chat_message(self, request: ChatRequest) -> ChatResponse:
        """Process a health chat message with full pipeline."""
        try:
            session_id = request.session_id or str(uuid.uuid4())
            user_message = request.message
            user_language = request.language or LanguageCode.ENGLISH
            
            print(f"💬 Processing health chat message: '{user_message[:50]}...'")
            print(f"   Session: {session_id}")
            print(f"   Language: {user_language}")
            
            # Step 1: Language detection and translation to English for processing
            detected_language = await self.translation_service.detect_language(user_message)
            working_message = user_message
            
            if detected_language != LanguageCode.ENGLISH:
                translation_result = await self.translation_service.translate_text(
                    user_message, LanguageCode.ENGLISH, detected_language
                )
                working_message = translation_result["translated_text"]
                print(f"🌐 Translated to English: '{working_message[:50]}...'")
            
            # Step 2: Intent detection and entity extraction
            intent_result = await self.intent_service.detect_intent_and_extract_entities(
                working_message, LanguageCode.ENGLISH
            )
            
            intent = intent_result["intent"]
            entities = intent_result["entities"]
            confidence = intent_result["confidence"]
            
            print(f"🧠 Intent: {intent}, Confidence: {confidence:.2f}")
            print(f"📊 Entities: {len(entities.symptoms)} symptoms, Age: {entities.age}")
            
            # Step 3: Context retrieval from vector database
            context_sources = await self.vector_service.search_similar_documents(
                working_message, k=3
            )
            context = self._format_context_for_prompt(context_sources)
            
            # Step 4: Symptom checking if applicable
            symptom_results = None
            if intent == IntentType.SYMPTOM_CHECK and entities.symptoms:
                symptom_names = [s.name for s in entities.symptoms]
                symptom_check_response = await self.symptom_checker.check_symptoms(
                    symptoms=symptom_names,
                    age=entities.age,
                    duration_days=entities.duration_days
                )
                
                # Add vector search sources to symptom matches
                self.symptom_checker.add_source_documents(
                    symptom_check_response.possible_conditions,
                    context_sources
                )
                
                symptom_results = symptom_check_response
                print(f"🩺 Symptom check: {len(symptom_check_response.possible_conditions)} conditions found")
            
            # Step 5: Generate response using LangGraph
            config = {"configurable": {"thread_id": session_id}}
            
            # Prepare state
            initial_state = {
                "messages": [HumanMessage(content=working_message)],
                "context": context,
                "intent": intent.value,
                "entities": {
                    "symptoms": [s.dict() for s in entities.symptoms],
                    "age": entities.age,
                    "duration_days": entities.duration_days,
                    "emergency_keywords": entities.emergency_keywords,
                    "symptom_results": symptom_results.dict() if symptom_results else None
                },
                "language": user_language.value,
                "session_id": session_id
            }
            
            # Process through graph
            result = self.graph.invoke(initial_state, config)
            
            response_text = result["messages"][-1].content
            
            # Step 6: Translate response back to user's language if needed
            if detected_language != LanguageCode.ENGLISH:
                translation_result = await self.translation_service.translate_text(
                    response_text, detected_language, LanguageCode.ENGLISH
                )
                response_text = translation_result["translated_text"]
                print(f"🌐 Translated response back to {detected_language}")
            
            # Step 7: Prepare final response
            return ChatResponse(
                response=response_text,
                sources=context_sources,
                session_id=session_id,
                intent=intent,
                entities=entities.dict(),
                confidence=confidence,
                language=detected_language
            )
            
        except Exception as e:
            print(f"❌ Health chat processing failed: {str(e)}")
            # Return safe fallback response
            return ChatResponse(
                response="I apologize, but I'm experiencing technical difficulties. Please consult a healthcare professional for any medical concerns.",
                sources=[],
                session_id=request.session_id or str(uuid.uuid4()),
                intent=IntentType.UNKNOWN,
                entities={},
                confidence=0.0,
                language=request.language or LanguageCode.ENGLISH
            )
    
    def _format_context_for_prompt(self, sources: List[SourceDocument]) -> str:
        """Format vector search results as context for the prompt."""
        if not sources:
            return "No specific medical documentation found for this query."
        
        context_parts = []
        for i, source in enumerate(sources, 1):
            context_parts.append(
                f"Source {i} ({source.title}):\n{source.snippet}"
            )
        
        return "\n\n".join(context_parts)
    
    async def update_model_config(
        self,
        provider: str,
        model_name: str,
        temperature: float = 0.7,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: Optional[int] = None
    ):
        """Update the chat model configuration."""
        try:
            print(f"🔄 HEALTH CHAT - Updating model config:")
            print(f"   Provider: {provider}, Model: {model_name}")
            
            # Update configuration
            self.current_config = {
                "provider": provider,
                "model_name": model_name,
                "temperature": temperature,
                "base_url": base_url,
                "max_tokens": max_tokens
            }
            
            # Create new LLM instance
            self.llm = ModelFactory.create_chat_model(
                provider=provider,
                model_name=model_name,
                temperature=temperature,
                base_url=base_url,
                api_key=api_key,
                max_tokens=max_tokens
            )
            
            # Recreate the graph with new model
            self._create_health_graph()
            
            print("✅ Health chat model updated successfully")
            
        except Exception as e:
            print(f"❌ Failed to update health chat model: {str(e)}")
            raise Exception(f"Failed to update chat model: {str(e)}")
    
    async def get_conversation_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Get conversation history for a session."""
        try:
            config = {"configurable": {"thread_id": session_id}}
            state = self.graph.get_state(config)
            
            if state and state.values.get("messages"):
                messages = []
                for msg in state.values["messages"]:
                    messages.append({
                        "role": "user" if isinstance(msg, HumanMessage) else "assistant",
                        "content": msg.content,
                        "timestamp": getattr(msg, 'timestamp', None)
                    })
                return messages
            
            return []
            
        except Exception as e:
            print(f"❌ Failed to get conversation history: {str(e)}")
            return []
    
    async def clear_session(self, session_id: str):
        """Clear conversation history for a session."""
        try:
            print(f"🧹 Clearing session: {session_id}")
            # For SQLite saver, we can't easily clear individual sessions
            # This would need to be implemented based on the checkpointer capabilities
            
        except Exception as e:
            print(f"❌ Failed to clear session: {str(e)}")
            raise Exception(f"Failed to clear session: {str(e)}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Check the health of the chat service."""
        try:
            # Test basic model functionality
            test_response = self.llm.invoke("Hello")
            
            return {
                "status": "healthy",
                "model_provider": self.current_config["provider"],
                "model_name": self.current_config["model_name"],
                "graph_initialized": bool(self.graph),
                "can_generate": bool(test_response)
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "model_provider": self.current_config.get("provider"),
                "model_name": self.current_config.get("model_name"),
                "graph_initialized": bool(self.graph)
            }