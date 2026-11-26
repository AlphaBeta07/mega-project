from pydantic import BaseModel, ConfigDict, model_validator
from typing import List, Optional, Dict, Any
from datetime import datetime

class QuizAttemptAnswerCreate(BaseModel):
    question_text: str
    selected_answer: str
    correct_answer: str
    is_correct: bool
    topic_name: Optional[str] = None


class QuizAttemptCreate(BaseModel):
    notebook_id: str
    score: int
    total_questions: int
    quiz_mode: Optional[str] = None
    adaptive_topic: Optional[str] = None
    difficulty: Optional[str] = None
    answers: List[QuizAttemptAnswerCreate]


class QuizAttemptOut(BaseModel):
    id: str
    notebook_id: str
    score: int
    total_questions: int
    percentage: float
    quiz_mode: Optional[str] = None
    adaptive_topic: Optional[str] = None
    difficulty: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class LearningOverviewOut(BaseModel):
    quizzes_attempted: int
    questions_attempted: int
    overall_accuracy: float
    topics_assessed: int


class TopicPerformanceOut(BaseModel):
    topic_name: str
    attempts: int
    correct: int
    accuracy: float
    classification: str # WEAK, MODERATE, STRONG
    confidence: str # LOW, MEDIUM, HIGH
    pyq_frequency: int


class RecommendationOut(BaseModel):
    title: str
    category: str # HIGH_PRIORITY_WEAK, HIGH_PRIORITY_STRONG, WEAK, MODERATE, STRONG
    description: str
    actions: List[str]


class TopicDetailPerformanceOut(BaseModel):
    topic_name: str
    accuracy: float
    attempts: int
    correct: int
    incorrect: int
    pyq_frequency: int
    years_asked: List[int]
    related_questions: List[str]
    related_sources: List[Dict[str, str]]


class AdaptiveQuizGenerateRequest(BaseModel):
    notebook_id: str
    mode: str  # SMART, FOCUS, PYQ_PRACTICE
    count: int  # 5, 10, 15, 20
    difficulty: str  # Adaptive, Easy, Medium, Hard
    topic_name: Optional[str] = None
    language: Optional[str] = "en"

    @model_validator(mode="after")
    def validate_request_bounds(self) -> "AdaptiveQuizGenerateRequest":
        if self.count < 1 or self.count > 15:
            raise ValueError("Quiz question count must be between 1 and 15.")
        if self.topic_name and len(self.topic_name) > 100:
            raise ValueError("Topic name must be under 100 characters.")
        return self


class RevisionPriorityOut(BaseModel):
    topic_name: str
    accuracy: float
    classification: str
    confidence: str
    pyq_frequency: int
    revision_score: float
    recent_incorrect: int
