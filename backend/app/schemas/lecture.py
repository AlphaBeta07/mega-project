from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime

class TranscriptOut(BaseModel):
    id: str
    lecture_id: str
    source_id: Optional[str] = None
    text: str
    language: Optional[str] = None
    duration: Optional[float] = None
    segments: Optional[List[Dict[str, Any]]] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

class LectureOut(BaseModel):
    id: str
    notebook_id: str
    title: str
    audio_source_id: Optional[str] = None
    status: str
    duration: Optional[float] = None
    processing_error: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
