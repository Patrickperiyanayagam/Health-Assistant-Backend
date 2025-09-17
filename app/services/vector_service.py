import os
import asyncio
import uuid
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from app.services.model_factory import ModelFactory
from app.models.schemas import SourceDocument

class VectorService:
    """Service for managing vector database operations with Pinecone."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
            length_function=len,
        )
        
        # Initialize Pinecone
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.pinecone_environment = os.getenv("PINECONE_ENVIRONMENT", "us-east-1-aws")
        self.index_name = os.getenv("PINECONE_INDEX_NAME", "health-chatbot-index")
        
        if not self.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY environment variable is required")
        
        print(f"🔗 VECTOR SERVICE - Initializing Pinecone:")
        print(f"   Environment: {self.pinecone_environment}")
        print(f"   Index Name: {self.index_name}")
        
        # Initialize Pinecone client
        self.pc = Pinecone(api_key=self.pinecone_api_key)
        
        # Initialize embeddings model
        self.embeddings = None
        self.vector_store = None
        self._initialize_default_embeddings()
        self._initialize_vector_store()
    
    def _initialize_default_embeddings(self):
        """Initialize default embedding model."""
        embedding_provider = os.getenv("DEFAULT_EMBED_PROVIDER", "ollama")
        embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large:335m")
        
        print(f"🔢 VECTOR SERVICE - Initializing embeddings:")
        print(f"   Provider: {embedding_provider}")
        print(f"   Model: {embedding_model}")
        
        try:
            self.embeddings = ModelFactory.create_embedding_model(
                provider=embedding_provider,
                model_name=embedding_model
            )
            print("✅ Embeddings initialized successfully")
        except Exception as e:
            print(f"❌ Failed to initialize embeddings: {e}")
            raise
    
    def _initialize_vector_store(self):
        """Initialize or create Pinecone index and vector store."""
        try:
            # Check if index exists
            existing_indexes = [index.name for index in self.pc.list_indexes()]
            
            if self.index_name not in existing_indexes:
                print(f"📋 Creating new Pinecone index: {self.index_name}")
                
                # Create index with appropriate dimensions (1536 for text-embedding-3-small, 1024 for mxbai-embed-large)
                # We'll use a default dimension and update if needed
                self.pc.create_index(
                    name=self.index_name,
                    dimension=1024,  # Default dimension for mxbai-embed-large
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region=self.pinecone_environment.split("-")[0] + "-" + self.pinecone_environment.split("-")[1] + "-" + self.pinecone_environment.split("-")[2]
                    )
                )
                print(f"✅ Index '{self.index_name}' created successfully")
            else:
                print(f"📋 Using existing Pinecone index: {self.index_name}")
            
            # Initialize vector store
            self.vector_store = PineconeVectorStore(
                index_name=self.index_name,
                embedding=self.embeddings,
                pinecone_api_key=self.pinecone_api_key
            )
            print("✅ Vector store initialized successfully")
            
        except Exception as e:
            print(f"❌ Error initializing vector store: {e}")
            raise Exception(f"Failed to initialize vector store: {str(e)}")
    
    async def process_document(self, file_path: str, original_filename: str) -> List[Document]:
        """Process a document and add it to the vector store."""
        try:
            print(f"📄 Processing document: {original_filename}")
            
            # Load document based on file type
            documents = await self._load_document(file_path, original_filename)
            
            # Split documents into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            # Add metadata to chunks
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "source": original_filename,
                    "file_path": file_path,
                    "chunk_id": str(uuid.uuid4()),
                    "chunk_index": i,
                    "document_type": "health_info",
                    "language": "en"  # Default to English, can be detected later
                })
            
            # Add to vector store
            if chunks:
                print(f"📝 Adding {len(chunks)} chunks to vector store")
                await asyncio.to_thread(
                    self.vector_store.add_documents,
                    chunks
                )
                print(f"✅ Document processed: {len(chunks)} chunks added")
            
            return chunks
            
        except Exception as e:
            print(f"❌ Document processing failed: {str(e)}")
            raise Exception(f"Document processing failed: {str(e)}")
    
    async def _load_document(self, file_path: str, original_filename: str) -> List[Document]:
        """Load document based on file extension."""
        file_extension = os.path.splitext(original_filename)[1].lower()
        
        try:
            if file_extension == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_extension == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
            elif file_extension in ['.docx', '.doc']:
                loader = UnstructuredWordDocumentLoader(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
            
            # Load documents in a separate thread
            documents = await asyncio.to_thread(loader.load)
            return documents
            
        except Exception as e:
            raise Exception(f"Failed to load document {original_filename}: {str(e)}")
    
    async def search_similar_documents(
        self, 
        query: str, 
        k: int = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SourceDocument]:
        """Search for similar documents in the vector store."""
        try:
            if not self.vector_store:
                return []
            
            k = k or int(os.getenv("SIMILARITY_TOP_K", "3"))
            
            print(f"🔍 Searching for similar documents: '{query[:50]}...'")
            print(f"   Top K: {k}")
            
            # Perform similarity search with scores
            results = await asyncio.to_thread(
                self.vector_store.similarity_search_with_score,
                query, 
                k=k,
                filter=filters
            )
            
            # Format results as SourceDocument objects
            formatted_results = []
            for doc, score in results:
                source_doc = SourceDocument(
                    id=doc.metadata.get("chunk_id", str(uuid.uuid4())),
                    title=doc.metadata.get("source", "Unknown Document"),
                    page=doc.metadata.get("page", None),
                    snippet=doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                    similarity_score=float(1 - score)  # Convert distance to similarity
                )
                formatted_results.append(source_doc)
            
            print(f"✅ Found {len(formatted_results)} relevant documents")
            return formatted_results
            
        except Exception as e:
            print(f"❌ Document search failed: {str(e)}")
            return []
    
    async def get_all_sources(self) -> List[str]:
        """Get list of all document sources in the vector store."""
        try:
            if not self.vector_store:
                return []
            
            # Query for documents to get metadata
            # Note: This is a simplified approach. In production, you'd want to maintain
            # a separate metadata store for efficiency
            results = await asyncio.to_thread(
                self.vector_store.similarity_search,
                "", k=100  # Get a sample to find sources
            )
            
            sources = set()
            for doc in results:
                if "source" in doc.metadata:
                    sources.add(doc.metadata["source"])
            
            return list(sources)
            
        except Exception as e:
            print(f"❌ Failed to get sources: {str(e)}")
            return []
    
    async def clear_vector_store(self):
        """Clear all documents from the vector store."""
        try:
            print("🧹 VECTOR SERVICE - Clearing vector store")
            
            # Delete and recreate the index
            if self.index_name in [index.name for index in self.pc.list_indexes()]:
                self.pc.delete_index(self.index_name)
                print(f"   Deleted index: {self.index_name}")
            
            # Recreate the index
            print("   Recreating index...")
            self._initialize_vector_store()
            print("✅ Vector store cleared successfully")
            
        except Exception as e:
            print(f"❌ Failed to clear vector store: {str(e)}")
            raise Exception(f"Failed to clear vector store: {str(e)}")
    
    def update_embeddings_model(
        self,
        provider: str,
        model_name: str,
        api_key: Optional[str] = None
    ):
        """Update the embeddings model configuration."""
        try:
            print(f"🔄 VECTOR SERVICE - Updating embeddings model:")
            print(f"   Provider: {provider}")
            print(f"   Model: {model_name}")
            
            # Create new embeddings instance
            self.embeddings = ModelFactory.create_embedding_model(
                provider=provider,
                model_name=model_name,
                api_key=api_key
            )
            
            # Reinitialize vector store with new embeddings
            self.vector_store = PineconeVectorStore(
                index_name=self.index_name,
                embedding=self.embeddings,
                pinecone_api_key=self.pinecone_api_key
            )
            
            print("✅ Embeddings model updated successfully")
            
        except Exception as e:
            print(f"❌ Failed to update embeddings model: {str(e)}")
            raise Exception(f"Failed to update embeddings model: {str(e)}")
    
    def get_vector_store(self):
        """Get the vector store instance."""
        return self.vector_store
    
    async def health_check(self) -> Dict[str, Any]:
        """Check the health of the vector service."""
        try:
            # Check if we can access the index
            index_info = self.pc.describe_index(self.index_name)
            
            # Try a simple search
            test_results = await asyncio.to_thread(
                self.vector_store.similarity_search,
                "test", k=1
            )
            
            return {
                "status": "healthy",
                "index_name": self.index_name,
                "index_dimension": index_info.dimension,
                "total_vectors": index_info.total_vector_count,
                "can_search": True
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "index_name": self.index_name,
                "can_search": False
            }