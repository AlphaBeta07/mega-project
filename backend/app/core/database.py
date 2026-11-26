from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from app.core.config import settings

# Determine connection arguments based on database type (e.g. check_same_thread for SQLite)
connect_args = {}
if settings.DATABASE_URL and settings.DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

# Create engine
engine = create_engine(
    settings.DATABASE_URL or "sqlite:///./studysnap_dev.db",
    connect_args=connect_args
)

# Create sessionmaker
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Declarative base for SQLAlchemy models
Base = declarative_base()

def get_db():
    """
    Dependency helper to acquire a DB session and release it after requests complete.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
