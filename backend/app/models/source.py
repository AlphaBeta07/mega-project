from sqlalchemy import Column, String, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid
from app.core.database import Base

class Source(Base):
    __tablename__ = "sources"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    notebook_id = Column(String, ForeignKey("notebooks.id", ondelete="CASCADE"), nullable=False)
    name = Column(String, nullable=False)
    source_type = Column(String, nullable=False)  # PDF, DOCX, PPTX, AUDIO, TRANSCRIPT, NOTE, PYQ
    status = Column(String, default="READY")       # UPLOADING, PROCESSING, READY, FAILED
    file_path = Column(String, nullable=True)      # file path or storage reference
    
    # Store dynamic metadata (e.g. word count, number of pages, timestamps)
    metadata_json = Column(JSON, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    notebook = relationship("Notebook", back_populates="sources")
    chunks = relationship("Chunk", back_populates="source", cascade="all, delete-orphan")
