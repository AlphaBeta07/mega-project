from sqlalchemy import Column, String, DateTime, ForeignKey, Float, JSON
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid
from app.core.database import Base

class Lecture(Base):
    __tablename__ = "lectures"

    id = Column(String, primary_key=True, default=lambda: f"lecture-{uuid.uuid4().hex[:6]}")
    notebook_id = Column(String, ForeignKey("notebooks.id", ondelete="CASCADE"), nullable=False)
    title = Column(String, nullable=False)
    audio_source_id = Column(String, ForeignKey("sources.id", ondelete="SET NULL"), nullable=True)
    status = Column(String, default="UPLOADING") # UPLOADING, PROCESSING, TRANSCRIBING, CHUNKING, EMBEDDING, READY, FAILED
    duration = Column(Float, nullable=True)
    processing_error = Column(String, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    notebook = relationship("Notebook", back_populates="lectures")
    transcript = relationship("Transcript", back_populates="lecture", uselist=False, cascade="all, delete-orphan")


class Transcript(Base):
    __tablename__ = "transcripts"

    id = Column(String, primary_key=True, default=lambda: f"transcript-{uuid.uuid4().hex[:6]}")
    lecture_id = Column(String, ForeignKey("lectures.id", ondelete="CASCADE"), nullable=False)
    source_id = Column(String, ForeignKey("sources.id", ondelete="SET NULL"), nullable=True)
    text = Column(String, nullable=False)
    language = Column(String, nullable=True)
    duration = Column(Float, nullable=True)
    segments = Column(JSON, nullable=True) # stores Whisper JSON segments array

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    lecture = relationship("Lecture", back_populates="transcript")
