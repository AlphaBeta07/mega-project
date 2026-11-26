from typing import Optional, List
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "StudySnap AI"
    API_V1_STR: str = "/api/v1"
    
    # Environment
    ENV: str = "development"
    BACKEND_CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:8000"]
    LLM_PROVIDER: str = "gemini"
    LM_STUDIO_BASE_URL: str = "http://localhost:1234/v1"
    LM_STUDIO_MODEL: str = "qwen3-8b-q4_k_m"
    
    # Database
    # Fallback to in-memory SQLite if no PostgreSQL URL is provided
    DATABASE_URL: Optional[str] = "sqlite:///./studysnap_dev.db"
    
    # Third-party AI Services (Placeholders for later phases)
    LLM_API_KEY: Optional[str] = None
    EMBEDDING_API_KEY: Optional[str] = None
    STORAGE_URL: Optional[str] = None
    LLM_API_TIMEOUT_SECONDS: int = 30
    LLM_MAX_RETRY_COUNT: int = 2

    # Storage and Ingestion Configs
    STORAGE_DIR: str = "storage"
    MAX_FILE_SIZE_MB: int = 10
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    EMBEDDING_MODEL: str = "models/text-embedding-004"
    EMBEDDING_DIMENSION: int = 768
    EMBEDDING_BATCH_SIZE: int = 50
    LLM_MODEL: str = "gemini-1.5-flash"
    RAG_SIMILARITY_THRESHOLD: float = 0.35
    RAG_TOP_K: int = 5
    RAG_HISTORY_LIMIT: int = 6
    OPENAI_API_KEY: Optional[str] = None
    AUDIO_MAX_SIZE_MB: int = 25
    AUDIO_SUPPORTED_FORMATS: List[str] = [".mp3", ".wav", ".m4a", ".webm"]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

settings = Settings()
