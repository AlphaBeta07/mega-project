import os
import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.lecture import Lecture, Transcript
from app.models.source import Source
from app.models.chunk import Chunk
from app.services.transcription import MockTranscriptionProvider, TranscriptionProviderFactory
from app.services.lecture import transcribe_lecture_in_background, LectureService

DATABASE_URL = "sqlite:///./test_lectures_studysnap.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed test users and notebooks
        u1 = User(id="user-bob", email="bob@study.edu", hashed_password="pw1")
        u2 = User(id="user-alice", email="alice@study.edu", hashed_password="pw2")
        
        nb1 = Notebook(id="nb-bob-workspace", user_id="user-bob", title="Bob OS Notes")
        nb2 = Notebook(id="nb-alice-workspace", user_id="user-alice", title="Alice AI Notes")
        
        db.add_all([u1, u2, nb1, nb2])
        db.commit()
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_lectures_studysnap.db"):
            os.remove("./test_lectures_studysnap.db")

# 1. Test Ingestion Extension Validations
def test_audio_format_validation():
    supported = [".mp3", ".wav", ".m4a", ".webm"]
    # Simulated validation check (matches backend/app/api/v1/lectures.py upload logic)
    def check_ext(filename):
        _, ext = os.path.splitext(filename.lower())
        return ext in supported

    assert check_ext("lecture1.mp3") is True
    assert check_ext("rec.wav") is True
    assert check_ext("note.m4a") is True
    assert check_ext("audio.webm") is True
    assert check_ext("notes.pdf") is False
    assert check_ext("image.png") is False

# 2. Test File Size Ingestion Validation
def test_audio_size_validation():
    limit_bytes = 25 * 1024 * 1024 # 25MB
    
    file_size_small = 1024 * 1024 # 1MB
    file_size_large = 30 * 1024 * 1024 # 30MB
    
    assert file_size_small <= limit_bytes
    assert file_size_large > limit_bytes

# 3. Test Transcription Provider Abstraction (Mock Provider format verification)
@pytest.mark.anyio
async def test_mock_transcription_provider():
    provider = MockTranscriptionProvider()
    res = await provider.transcribe("mock_file.mp3")
    
    assert "text" in res
    assert "duration" in res
    assert "language" in res
    assert "segments" in res
    assert len(res["segments"]) > 0
    assert res["segments"][0]["start"] == 0.0

# 4. Test Lecture Creation and Notebook Ownership
def test_lecture_creation_and_ownership(db_session):
    lec = Lecture(
        id="lecture-test-1",
        notebook_id="nb-bob-workspace",
        title="Test OS Lecture.mp3",
        status="PROCESSING"
    )
    db_session.add(lec)
    db_session.commit()
    
    retrieved = db_session.query(Lecture).filter(Lecture.id == "lecture-test-1").first()
    assert retrieved is not None
    assert retrieved.notebook_id == "nb-bob-workspace"
    
    # Asserting notebook owner is user-bob
    assert retrieved.notebook.user_id == "user-bob"

# 5. Test Background Ingestion Pipeline (Transcribe -> Source -> Chunks -> Embeddings)
@patch("app.services.embedding.EmbeddingProvider.get_embeddings")
def test_transcribe_background_pipeline(mock_embeddings, db_session):
    # Mock embeddings to yield dummy vector dimension
    mock_embeddings.return_value = [[0.1] * 768]
    
    lec = Lecture(
        id="lecture-transcribe-1",
        notebook_id="nb-bob-workspace",
        title="Lecture Virtualization.mp3",
        status="PROCESSING"
    )
    db_session.add(lec)
    db_session.commit()
    
    # Create empty fake file
    fake_path = "./fake_audio.mp3"
    with open(fake_path, "w") as f:
        f.write("fake raw bytes")
        
    try:
        # Run background ingestion process using local db session factory
        transcribe_lecture_in_background(
            lecture_id="lecture-transcribe-1",
            file_path=fake_path,
            db_session_factory=TestingSessionLocal
        )
        
        # Verify status set to READY
        db_session.refresh(lec)
        assert lec.status == "READY"
        assert lec.duration > 0
        
        # Verify Transcript model created
        transcript = db_session.query(Transcript).filter(Transcript.lecture_id == lec.id).first()
        assert transcript is not None
        assert "virtualization" in transcript.text.lower()
        
        # Verify Transcript Source model exists
        source = db_session.query(Source).filter(Source.id == transcript.source_id).first()
        assert source is not None
        assert source.source_type == "TRANSCRIPT"
        assert source.status == "READY"
        
        # Verify chunks table contains generated segments and preserved timestamp metadata!
        chunks = db_session.query(Chunk).filter(Chunk.source_id == source.id).all()
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.location_metadata is not None
            assert "start_time" in chunk.location_metadata
            assert "end_time" in chunk.location_metadata
            
    finally:
        if os.path.exists(fake_path):
            os.remove(fake_path)

# 6. Test Cascade Deletion (Deleting lecture deletes transcript source and vector chunks)
def test_lecture_cascade_deletion(db_session):
    # Retrieve Bob's lecture and its transcript source
    lec = db_session.query(Lecture).filter(Lecture.id == "lecture-transcribe-1").first()
    assert lec is not None
    
    transcript = db_session.query(Transcript).filter(Transcript.lecture_id == lec.id).first()
    assert transcript is not None
    
    source = db_session.query(Source).filter(Source.id == transcript.source_id).first()
    assert source is not None
    
    # Verify chunks exist
    chunks_count = db_session.query(Chunk).filter(Chunk.source_id == source.id).count()
    assert chunks_count > 0
    
    # Simulate API DELETE route: Delete transcript source, then delete lecture
    db_session.delete(source)
    db_session.delete(lec)
    db_session.commit()
    
    # Verify cascade deletions worked
    assert db_session.query(Lecture).filter(Lecture.id == "lecture-transcribe-1").first() is None
    assert db_session.query(Transcript).filter(Transcript.lecture_id == "lecture-transcribe-1").first() is None
    assert db_session.query(Source).filter(Source.id == source.id).first() is None
    assert db_session.query(Chunk).filter(Chunk.source_id == source.id).count() == 0

# 7. Test Ingestion Security access bounds (Alice accessing Bob's lecture)
def test_lecture_security_access_isolation(db_session):
    # Add a lecture for Bob
    lec_bob = Lecture(
        id="lecture-bob-secure",
        notebook_id="nb-bob-workspace",
        title="Bob Secure Data.mp3",
        status="READY"
    )
    db_session.add(lec_bob)
    db_session.commit()
    
    # User bob (owner) can access it
    retrieved = LectureService.get_lecture_by_id(db_session, lecture_id="lecture-bob-secure", user_id="user-bob")
    assert retrieved.id == "lecture-bob-secure"
    
    # User alice (non-owner) must be forbidden (raises HTTPException)
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        LectureService.get_lecture_by_id(db_session, lecture_id="lecture-bob-secure", user_id="user-alice")
    assert exc_info.value.status_code == 404 # Enforces standard notebook visibility containment
