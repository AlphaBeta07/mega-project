import json
from sqlalchemy import Column, String, DateTime, ForeignKey, Integer, Text, JSON
from sqlalchemy.types import TypeDecorator
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid
from app.core.database import Base
from app.core.config import settings

# Gracefully import pgvector Vector type if installed
try:
    from pgvector.sqlalchemy import Vector
    HAS_PGVECTOR = True
except ImportError:
    HAS_PGVECTOR = False

class SafeVector(TypeDecorator):
    """
    Custom SQLAlchemy type that resolves to pgvector Vector in PostgreSQL,
    and falls back to standard text-serialized JSON float arrays in SQLite.
    """
    impl = Text
    cache_ok = True

    def __init__(self, dim: int):
        self.dim = dim
        super().__init__()

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql" and HAS_PGVECTOR:
            return dialect.type_descriptor(Vector(self.dim))
        else:
            return dialect.type_descriptor(Text())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql" and HAS_PGVECTOR:
            return value  # Returns list of floats
        else:
            # SQLite fallback: write float list as JSON string
            return json.dumps(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql" and HAS_PGVECTOR:
            return value  # Returns list of floats
        else:
            # SQLite fallback: read float list from JSON string
            if isinstance(value, str):
                try:
                    return json.loads(value)
                except ValueError:
                    return []
            return value


class Chunk(Base):
    __tablename__ = "chunks"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    source_id = Column(String, ForeignKey("sources.id", ondelete="CASCADE"), nullable=False)
    text = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    page_number = Column(Integer, nullable=True)
    location_metadata = Column(JSON, nullable=True)
    
    # Store embedding representation (dimensions configured by embedding provider settings)
    embedding = Column(SafeVector(settings.EMBEDDING_DIMENSION), nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    source = relationship("Source", back_populates="chunks")
