from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime

class TopicSchema(BaseModel):
    title: str
    explanation: str
    important_points: List[str]
    examples: List[str]

class NoteGenerationSchema(BaseModel):
    title: str
    summary: str
    topics: List[TopicSchema]
    key_terms: List[str]
    important_concepts: List[str]
    exam_points: List[str]
    quick_revision: List[str]

class NoteOut(BaseModel):
    id: str
    notebook_id: str
    lecture_id: Optional[str] = None
    source_id: Optional[str] = None
    title: str
    language_code: str
    structured_content: NoteGenerationSchema
    status: str
    processing_error: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
