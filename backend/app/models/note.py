from sqlalchemy import Column, String, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid
from app.core.database import Base

class Note(Base):
    __tablename__ = "notes"

    id = Column(String, primary_key=True, default=lambda: f"note-{uuid.uuid4().hex[:6]}")
    notebook_id = Column(String, ForeignKey("notebooks.id", ondelete="CASCADE"), nullable=False)
    lecture_id = Column(String, ForeignKey("lectures.id", ondelete="SET NULL"), nullable=True)
    source_id = Column(String, ForeignKey("sources.id", ondelete="SET NULL"), nullable=True)
    
    title = Column(String, nullable=False)
    language_code = Column(String, default="en", nullable=False)
    structured_content = Column(JSON, nullable=False) # Stores NoteGenerationSchema serialized JSON dict
    status = Column(String, default="PENDING") # PENDING, GENERATING, INDEXING, READY, FAILED
    processing_error = Column(String, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    notebook = relationship("Notebook", back_populates="notes")
    lecture = relationship("Lecture")
