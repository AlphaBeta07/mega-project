from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List

from app.schemas.search import SemanticSearchRequest, SemanticSearchResult
from app.repositories.chunk import chunk_repo
from app.services.notebook import NotebookService
from app.services.embedding import EmbeddingProviderFactory
from app.api.dependencies import get_current_user
from app.core.database import get_db

router = APIRouter()

@router.post("/semantic", response_model=List[SemanticSearchResult])
async def semantic_search(
    req: SemanticSearchRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Search notebook document chunks by semantic similarity context.
    Queries are restricted strictly to sources owned by the authenticated student.
    """
    # 1. Enforce user access permission boundaries (checks ownership of target notebook)
    NotebookService.get_notebook_by_id(db, notebook_id=req.notebook_id, user_id=current_user["id"])
    
    # 2. Acquire embedding provider and vectorize text query
    embed_provider = EmbeddingProviderFactory.get_provider()
    try:
        query_vector = embed_provider.get_embedding(req.query)
    except Exception as e:
        print(f"Error querying embedding provider for search: {e}")
        from app.core.security import sanitize_error_message
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to generate embedding: {sanitize_error_message(e)}"
        )
        
    # 3. Request matched results from the repository (SQLite fallback aware)
    matches = chunk_repo.search_similarity(
        db,
        notebook_id=req.notebook_id,
        query_vector=query_vector,
        top_k=req.top_k
    )
    
    # 4. Serialize to response Pydantic classes
    return [
        SemanticSearchResult(
            chunk_id=chunk.id,
            source_id=chunk.source_id,
            source_name=chunk.source.name if chunk.source else "Unknown",
            text=chunk.text,
            page_number=chunk.page_number,
            location_metadata=chunk.location_metadata,
            similarity_score=round(score, 4)
        )
        for chunk, score in matches
    ]
