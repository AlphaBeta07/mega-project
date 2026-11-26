from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class SemanticSearchRequest(BaseModel):
    notebook_id: str
    query: str = Field(..., min_length=1, description="Search text query")
    top_k: int = Field(5, ge=1, le=50)

class SemanticSearchResult(BaseModel):
    chunk_id: str
    source_id: str
    source_name: str
    text: str
    page_number: Optional[int] = None
    location_metadata: Optional[Dict[str, Any]] = None
    similarity_score: float
