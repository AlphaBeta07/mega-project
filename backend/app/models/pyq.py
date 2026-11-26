from sqlalchemy import Column, String, DateTime, ForeignKey, Integer, Float, Table
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid
from app.core.database import Base
from app.models.chunk import SafeVector
from app.core.config import settings

# Many-to-many relationship map linking questions and topics
QuestionTopic = Table(
    "question_topics",
    Base.metadata,
    Column("question_id", String, ForeignKey("questions.id", ondelete="CASCADE"), primary_key=True),
    Column("topic_id", String, ForeignKey("topics.id", ondelete="CASCADE"), primary_key=True)
)


class PYQ(Base):
    __tablename__ = "pyqs"

    id = Column(String, primary_key=True, default=lambda: f"pyq-{uuid.uuid4().hex[:6]}")
    notebook_id = Column(String, ForeignKey("notebooks.id", ondelete="CASCADE"), nullable=False)
    source_id = Column(String, ForeignKey("sources.id", ondelete="SET NULL"), nullable=True)
    title = Column(String, nullable=False)
    year = Column(Integer, nullable=True)
    subject = Column(String, nullable=True)
    status = Column(String, default="UPLOADING") # UPLOADING, PROCESSING, EXTRACTING_QUESTIONS, ANALYZING, READY, FAILED
    processing_error = Column(String, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    notebook = relationship("Notebook", back_populates="pyqs")
    questions = relationship("Question", back_populates="pyq", cascade="all, delete-orphan")


class Question(Base):
    __tablename__ = "questions"

    id = Column(String, primary_key=True, default=lambda: f"question-{uuid.uuid4().hex[:6]}")
    pyq_id = Column(String, ForeignKey("pyqs.id", ondelete="CASCADE"), nullable=False)
    question_number = Column(String, nullable=False)
    question_text = Column(String, nullable=False)
    normalized_text = Column(String, nullable=True)
    marks = Column(Integer, nullable=True)
    question_type = Column(String, nullable=True)
    year = Column(Integer, nullable=True)
    page_number = Column(Integer, nullable=True)
    
    # Cosine distance vector storage matching embedding dimension
    embedding = Column(SafeVector(settings.EMBEDDING_DIMENSION), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    pyq = relationship("PYQ", back_populates="questions")
    topics = relationship("Topic", secondary=QuestionTopic, back_populates="questions")


class Topic(Base):
    __tablename__ = "topics"

    id = Column(String, primary_key=True, default=lambda: f"topic-{uuid.uuid4().hex[:6]}")
    name = Column(String, unique=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    questions = relationship("Question", secondary=QuestionTopic, back_populates="topics")


class QuestionSimilarity(Base):
    __tablename__ = "question_similarities"

    id = Column(String, primary_key=True, default=lambda: f"similarity-{uuid.uuid4().hex[:6]}")
    question_id = Column(String, ForeignKey("questions.id", ondelete="CASCADE"), nullable=False)
    similar_question_id = Column(String, ForeignKey("questions.id", ondelete="CASCADE"), nullable=False)
    similarity_score = Column(Float, nullable=False)
    similarity_type = Column(String, nullable=False) # EXACT, SIMILAR, RELATED
