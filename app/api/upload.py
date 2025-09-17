from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from typing import List, Dict, Any
import os
import aiofiles
import uuid
from app.models.schemas import DocumentUploadResponse
from app.services import VectorService

router = APIRouter(prefix="/api/upload", tags=["Document Upload"])

# Dependency to get vector service - will be set in main.py
vector_service = None

def get_vector_service() -> VectorService:
    if vector_service is None:
        raise HTTPException(status_code=503, detail="Vector service not available")
    return vector_service

def set_vector_service(service: VectorService):
    global vector_service
    vector_service = service

@router.post("/documents", response_model=DocumentUploadResponse)
async def upload_health_documents(
    files: List[UploadFile] = File(...),
    service: VectorService = Depends(get_vector_service)
):
    """
    Upload health information documents (PDFs, DOCs, TXT) to the knowledge base.
    
    The documents will be:
    1. Processed and chunked
    2. Embedded using the configured embedding model
    3. Stored in Pinecone vector database
    4. Made available for RAG-based health queries
    
    Supported formats: PDF, DOC, DOCX, TXT
    """
    try:
        upload_dir = os.getenv("UPLOAD_DIR", "./data/documents")
        os.makedirs(upload_dir, exist_ok=True)
        
        processed_files = []
        total_chunks = 0
        file_names = []
        
        # Validate file types
        allowed_extensions = {'.pdf', '.doc', '.docx', '.txt'}
        
        for file in files:
            file_extension = os.path.splitext(file.filename)[1].lower()
            if file_extension not in allowed_extensions:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {file_extension}. Supported: {', '.join(allowed_extensions)}"
                )
        
        # Check file size limits
        max_size_mb = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
        max_size_bytes = max_size_mb * 1024 * 1024
        
        for file in files:
            # Read file to check size
            content = await file.read()
            if len(content) > max_size_bytes:
                raise HTTPException(
                    status_code=400,
                    detail=f"File {file.filename} is too large. Maximum size: {max_size_mb}MB"
                )
            
            # Reset file position
            await file.seek(0)
        
        # Process each file
        for file in files:
            # Generate unique filename
            unique_filename = f"{uuid.uuid4()}_{file.filename}"
            file_path = os.path.join(upload_dir, unique_filename)
            
            # Save file
            async with aiofiles.open(file_path, 'wb') as f:
                content = await file.read()
                await f.write(content)
            
            try:
                # Process document and add to vector store
                chunks = await service.process_document(file_path, file.filename)
                
                processed_files.append({
                    "filename": file.filename,
                    "path": file_path,
                    "chunks": len(chunks)
                })
                
                total_chunks += len(chunks)
                file_names.append(file.filename)
                
                print(f"✅ Processed {file.filename}: {len(chunks)} chunks")
                
            except Exception as e:
                # Clean up file if processing failed
                if os.path.exists(file_path):
                    os.remove(file_path)
                print(f"❌ Failed to process {file.filename}: {str(e)}")
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to process {file.filename}: {str(e)}"
                )
        
        return DocumentUploadResponse(
            message=f"Successfully uploaded and processed {len(files)} document(s)",
            file_count=len(files),
            processed_chunks=total_chunks,
            file_names=file_names,
            index_updated=True
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Upload failed: {str(e)}"
        )

@router.delete("/documents")
async def clear_all_documents(
    service: VectorService = Depends(get_vector_service)
) -> Dict[str, str]:
    """
    Clear all documents from the knowledge base.
    
    This will:
    1. Remove all documents from the vector database
    2. Delete uploaded files from storage
    3. Reset the knowledge base
    
    ⚠️ This action cannot be undone!
    """
    try:
        # Clear vector store
        await service.clear_vector_store()
        
        # Clear uploaded files
        upload_dir = os.getenv("UPLOAD_DIR", "./data/documents")
        if os.path.exists(upload_dir):
            import shutil
            shutil.rmtree(upload_dir)
            os.makedirs(upload_dir, exist_ok=True)
        
        return {"message": "All documents cleared successfully"}
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear documents: {str(e)}"
        )

@router.get("/sources")
async def get_document_sources(
    service: VectorService = Depends(get_vector_service)
) -> Dict[str, Any]:
    """Get list of all document sources in the knowledge base."""
    try:
        sources = await service.get_all_sources()
        return {
            "sources": sources,
            "total_count": len(sources)
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get document sources: {str(e)}"
        )

@router.get("/status")
async def get_upload_status(
    service: VectorService = Depends(get_vector_service)
) -> Dict[str, Any]:
    """Get upload service status and configuration."""
    try:
        health_check = await service.health_check()
        
        # Get upload directory info
        upload_dir = os.getenv("UPLOAD_DIR", "./data/documents")
        file_count = 0
        if os.path.exists(upload_dir):
            file_count = len([f for f in os.listdir(upload_dir) if os.path.isfile(os.path.join(upload_dir, f))])
        
        return {
            "service": "Document Upload",
            "status": health_check["status"],
            "vector_db": {
                "provider": "Pinecone",
                "index_name": health_check.get("index_name"),
                "total_vectors": health_check.get("total_vectors", 0),
                "can_search": health_check.get("can_search", False)
            },
            "storage": {
                "upload_directory": upload_dir,
                "stored_files": file_count,
                "max_file_size_mb": int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
            },
            "supported_formats": [".pdf", ".doc", ".docx", ".txt"],
            "processing": {
                "chunk_size": int(os.getenv("CHUNK_SIZE", "500")),
                "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "50"))
            }
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get upload status: {str(e)}"
        )