from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime

class QuestionOut(BaseModel):
    id: str
    pyq_id: str
    question_number: str
    question_text: str
    marks: Optional[int] = None
    question_type: Optional[str] = None
    year: Optional[int] = None
    page_number: Optional[int] = None
    created_at: datetime

    class Config:
        from_attributes = True


class PYQOut(BaseModel):
    id: str
    notebook_id: str
    source_id: Optional[str] = None
    title: str
    year: Optional[int] = None
    subject: Optional[str] = None
    status: str
    processing_error: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class PYQAnalysisTopic(BaseModel):
    topic: str
    frequency: int
    years: List[int]


class PYQAnalysisQuestion(BaseModel):
    question_text: str
    frequency: int
    years: List[int]
    similarity_type: str # EXACT, SIMILAR, RELATED


class PYQAnalysisOut(BaseModel):
    pyq_id: str
    total_questions: int
    years: List[int]
    important_topics: List[PYQAnalysisTopic]
    repeated_questions: List[PYQAnalysisQuestion]


# Schemas used for LLM-assisted question & topic extraction
class LLMQuestion(BaseModel):
    question_number: str
    question_text: str
    marks: Optional[int] = None
    question_type: Optional[str] = None
    subquestions: List[str] = []


class LLMQuestionExtractionSchema(BaseModel):
    questions: List[LLMQuestion]
