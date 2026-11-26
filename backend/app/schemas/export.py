from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class ExportRequest(BaseModel):
    export_type: str = Field(..., description="NOTE, STUDY_GUIDE, QUIZ, QUIZ_RESULT, FLASHCARDS, PYQ_ANALYSIS, DIAGRAM")
    format: str = Field(..., description="PDF, MD, TXT")
    resource_id: Optional[str] = None
    include_answers: Optional[bool] = False
    content_json: Optional[Dict[str, Any]] = None
