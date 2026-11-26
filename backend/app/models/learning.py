from sqlalchemy import Column, String, DateTime, ForeignKey, Integer, Float, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid
from app.core.database import Base

class QuizAttempt(Base):
    __tablename__ = "quiz_attempts"

    id = Column(String, primary_key=True, default=lambda: f"attempt-{uuid.uuid4().hex[:6]}")
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    notebook_id = Column(String, ForeignKey("notebooks.id", ondelete="CASCADE"), nullable=False)
    score = Column(Integer, nullable=False)
    total_questions = Column(Integer, nullable=False)
    percentage = Column(Float, nullable=False)
    quiz_mode = Column(String, nullable=True)
    adaptive_topic = Column(String, nullable=True)
    difficulty = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    answers = relationship("QuizAttemptAnswer", back_populates="attempt", cascade="all, delete-orphan")


class QuizAttemptAnswer(Base):
    __tablename__ = "quiz_attempt_answers"

    id = Column(String, primary_key=True, default=lambda: f"answer-{uuid.uuid4().hex[:6]}")
    attempt_id = Column(String, ForeignKey("quiz_attempts.id", ondelete="CASCADE"), nullable=False)
    question_text = Column(String, nullable=False)
    selected_answer = Column(String, nullable=False)
    correct_answer = Column(String, nullable=False)
    is_correct = Column(Boolean, nullable=False)
    topic_name = Column(String, nullable=True)

    # Relationships
    attempt = relationship("QuizAttempt", back_populates="answers")
