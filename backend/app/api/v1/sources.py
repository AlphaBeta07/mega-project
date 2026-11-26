import os
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List
from datetime import datetime

from app.schemas.source import SourceOut, SourceCreate
from app.services.source import SourceService
from app.services.notebook import NotebookService
from app.services.storage import LocalStorageProvider
from app.services.document import DocumentProcessorFactory
from app.services.chunking import ChunkingService
from app.services.embedding import EmbeddingProviderFactory
from app.repositories.source import source_repo
from app.repositories.chunk import chunk_repo
from app.models.chunk import Chunk
from app.api.dependencies import get_current_user
from app.core.database import get_db, SessionLocal
from app.core.config import settings

router = APIRouter()

# Instantiate storage provider
storage_provider = LocalStorageProvider()

def process_document_in_background(source_id: str, file_path: str, filename: str, db_session_factory):
    """
    Background task to extract text page-by-page, chunk it, generate embeddings, and save chunks in DB.
    """
    db = db_session_factory()
    try:
        source = source_repo.get(db, id=source_id)
        if not source:
            return

        source.status = "PROCESSING"
        db.add(source)
        db.commit()

        # 1. Extract text with location metadata
        processor = DocumentProcessorFactory.get_processor(filename)
        blocks = processor.extract_text_with_metadata(file_path)

        # 2. Chunk text segment sequences
        chunks_data = ChunkingService.chunk_document(blocks)

        # 3. Generate embeddings in batches
        embed_provider = EmbeddingProviderFactory.get_provider()
        batch_size = settings.EMBEDDING_BATCH_SIZE
        
        for i in range(0, len(chunks_data), batch_size):
            batch_chunks = chunks_data[i:i+batch_size]
            texts = [c["text"] for c in batch_chunks]
            vectors = embed_provider.get_embeddings(texts)
            
            for idx, vec in enumerate(vectors):
                batch_chunks[idx]["embedding"] = vec

        # 4. Batch insert chunk records containing embeddings
        db_chunks = []
        for chunk in chunks_data:
            db_chunks.append({
                "source_id": source_id,
                "text": chunk["text"],
                "chunk_index": chunk["chunk_index"],
                "page_number": chunk["page_number"],
                "location_metadata": chunk["location_metadata"],
                "embedding": chunk.get("embedding")
            })
            
        chunk_repo.create_batch(db, chunks_in=db_chunks)

        # 5. Mark status READY and update metadata
        source.status = "READY"
        source.metadata_json = {
            **(source.metadata_json or {}),
            "chunk_count": len(chunks_data),
            "embedded_count": len(chunks_data),
            "processed_at": datetime.utcnow().isoformat() + "Z"
        }
        db.add(source)
        db.commit()

    except Exception as e:
        print(f"Error background processing document {source_id}: {e}")
        db.rollback()
        source = source_repo.get(db, id=source_id)
        if source:
            source.status = "FAILED"
            source.metadata_json = {
                **(source.metadata_json or {}),
                "error_message": f"Processing failure: {str(e)[:150]}"
            }
            db.add(source)
            db.commit()
    finally:
        db.close()


@router.get("/notebooks/{notebook_id}/sources", response_model=List[SourceOut])
async def list_sources(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    List all documents/sources inside a specific notebook.
    """
    return SourceService.list_notebook_sources(db, notebook_id=notebook_id, user_id=current_user["id"])


@router.get("/sources/{source_id}", response_model=SourceOut)
async def get_source(
    source_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieve details of a specific source.
    """
    return SourceService.get_source_by_id(db, source_id=source_id, user_id=current_user["id"])


@router.delete("/sources/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_source(
    source_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Delete a source and remove its physical file from storage.
    """
    source = SourceService.get_source_by_id(db, source_id=source_id, user_id=current_user["id"])
    
    # 1. Remove physical file
    if source.file_path:
        storage_provider.delete_file(source.file_path)
        
    # 2. Remove DB records (Cascades and deletes chunks table as well)
    SourceService.delete_source(db, source_id=source_id, user_id=current_user["id"])
    return


@router.post("/sources/upload", response_model=SourceOut, status_code=status.HTTP_201_CREATED)
async def upload_source(
    background_tasks: BackgroundTasks,
    notebook_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Upload and process a document (PDF, DOCX, PPTX).
    Saves file to storage, creates Source record, and executes parsing in the background.
    """
    # 1. Validate extension
    _, ext = os.path.splitext(file.filename.lower())
    valid_extensions = {".pdf", ".docx", ".pptx"}
    if ext not in valid_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File extension {ext} not supported. Only PDF, DOCX, and PPTX are allowed."
        )

    # 2. Validate MIME type where practical
    valid_mimes = {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/octet-stream"  # browser fallback
    }
    if file.content_type not in valid_mimes:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Content-Type {file.content_type} is invalid."
        )

    # 3. Validate file size and empty files (seek end of stream)
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)  # restore stream position

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File is empty."
        )
    if file_size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds maximum {settings.MAX_FILE_SIZE_MB}MB limit."
        )

    # 4. Verify user owns target notebook
    NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=current_user["id"])

    # 5. Read binary content
    contents = await file.read()

    # 6. Store file physically via storage provider
    saved_path = storage_provider.save_file(contents, file.filename)

    # 7. Create Source database record in UPLOADING status
    source_type_map = {
        ".pdf": "PDF",
        ".docx": "DOCX",
        ".pptx": "PPTX"
    }
    
    source_in = SourceCreate(
        notebook_id=notebook_id,
        name=file.filename,
        source_type=source_type_map[ext],
        file_path=saved_path,
        status="UPLOADING",
        metadata_json={"size_bytes": file_size}
    )
    
    new_source = SourceService.create_source(db, source_in=source_in, user_id=current_user["id"])

    # 8. Trigger asynchronous parser background task
    background_tasks.add_task(
        process_document_in_background,
        new_source.id,
        saved_path,
        file.filename,
        SessionLocal
    )

    return new_source


@router.get("/sources/{source_id}/chunks", tags=["Debug"])
async def get_source_chunks(
    source_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Developer debug route to inspect extracted text chunks for a source.
    """
    # Verify user ownership of the parent notebook
    SourceService.get_source_by_id(db, source_id=source_id, user_id=current_user["id"])
    
    chunks = chunk_repo.get_by_source(db, source_id=source_id)
    return [
        {
            "chunk_index": c.chunk_index,
            "page_number": c.page_number,
            "text_preview": c.text[:200] + "..." if len(c.text) > 200 else c.text,
            "location_metadata": c.location_metadata
        }
        for c in chunks
    ]


@router.post("/sources/{source_id}/embed")
async def generate_missing_embeddings(
    source_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Generate missing embeddings for chunks within an owned source.
    """
    # 1. Verify notebook/source ownership
    source = SourceService.get_source_by_id(db, source_id=source_id, user_id=current_user["id"])
    
    # 2. Query chunks lacking embeddings
    chunks_without = (
        db.query(Chunk)
        .filter(Chunk.source_id == source_id, Chunk.embedding == None)
        .order_by(Chunk.chunk_index.asc())
        .all()
    )
    
    if not chunks_without:
        return {
            "source_id": source_id,
            "chunks_processed": 0,
            "status": source.status,
            "message": "All chunks already have embeddings."
        }

    # 3. Generate embeddings in batches
    embed_provider = EmbeddingProviderFactory.get_provider()
    batch_size = settings.EMBEDDING_BATCH_SIZE
    processed_count = 0
    
    try:
        for i in range(0, len(chunks_without), batch_size):
            batch_chunks = chunks_without[i:i+batch_size]
            texts = [c.text for c in batch_chunks]
            vectors = embed_provider.get_embeddings(texts)
            
            for idx, vec in enumerate(vectors):
                batch_chunks[idx].embedding = vec
                db.add(batch_chunks[idx])
                processed_count += 1
                
            db.commit()
            
        # Update source metadata
        source.status = "READY"
        source.metadata_json = {
            **(source.metadata_json or {}),
            "embedded_count": (source.metadata_json or {}).get("embedded_count", 0) + processed_count,
            "embedded_at": datetime.utcnow().isoformat() + "Z"
        }
        db.add(source)
        db.commit()
        
    except Exception as e:
        print(f"Error re-embedding chunks for source {source_id}: {e}")
        db.rollback()
        from app.core.security import sanitize_error_message
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Re-embedding operation failed: {sanitize_error_message(e)}"
        )
        
    return {
        "source_id": source_id,
        "chunks_processed": processed_count,
        "status": "READY"
    }
