import os
import json
import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from pydantic import ValidationError

from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.lecture import Lecture, Transcript
from app.models.note import Note
from app.models.source import Source
from app.models.chunk import Chunk
from app.schemas.note import NoteGenerationSchema, TopicSchema
from app.services.note_generation import (
    clean_json_response,
    compile_to_markdown,
    generate_notes_in_background,
    NoteGenerationService
)
from app.services.rag import RAGService

DATABASE_URL = "sqlite:///./test_notes_studysnap.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed users and notebooks
        u1 = User(id="user-tom", email="tom@study.edu", hashed_password="pw1")
        u2 = User(id="user-jerry", email="jerry@study.edu", hashed_password="pw2")
        
        nb1 = Notebook(id="nb-tom-os", user_id="user-tom", title="Tom Workspace")
        nb2 = Notebook(id="nb-jerry-os", user_id="user-jerry", title="Jerry Workspace")
        
        db.add_all([u1, u2, nb1, nb2])
        db.commit()
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_notes_studysnap.db"):
            os.remove("./test_notes_studysnap.db")

# 1. Test Clean JSON helper
def test_clean_json_response():
    raw_md_json = "```json\n{\n  \"title\": \"Hypervisors\"\n}\n```"
    assert clean_json_response(raw_md_json) == "{\n  \"title\": \"Hypervisors\"\n}"
    
    raw_fenced = "```\n{\n  \"summary\": \"Virtualization\"\n}\n```"
    assert clean_json_response(raw_fenced) == "{\n  \"summary\": \"Virtualization\"\n}"
    
    clean_str = "{\"key\": \"val\"}"
    assert clean_json_response(clean_str) == clean_str

# 2. Test Note Schema Validation
def test_note_schema_validation():
    valid_data = {
        "title": "Hypervisors Guide",
        "summary": "Introduction to Type-1 and Type-2 virtualization software layers.",
        "topics": [
            {
                "title": "Hypervisors",
                "explanation": "Software partitioning hardware structures.",
                "important_points": ["Point A"],
                "examples": ["VirtualBox"]
            }
        ],
        "key_terms": ["Hypervisor: emulation manager"],
        "important_concepts": ["Bare metal vs hosted"],
        "exam_points": ["State the differences"],
        "quick_revision": ["Type-1 is direct, Type-2 is hosted"]
    }
    
    # Must validate successfully
    validated = NoteGenerationSchema(**valid_data)
    assert validated.title == "Hypervisors Guide"
    assert validated.topics[0].title == "Hypervisors"
    
    # Must raise ValidationError for incomplete properties
    invalid_data = {
        "title": "Incomplete schema"
    }
    with pytest.raises(ValidationError):
        NoteGenerationSchema(**invalid_data)

# 3. Test Markdown Compiling Builder
def test_compile_notes_to_markdown():
    note_dict = {
        "title": "OS Kernels",
        "summary": "Monolithic vs microkernel design structures.",
        "topics": [
            {
                "title": "Monolithic",
                "explanation": "Runs all services inside kernel space.",
                "important_points": ["Performance advantage"],
                "examples": ["Linux"]
            }
        ],
        "key_terms": ["Kernel: Core operating system layer"],
        "important_concepts": ["IPC cost in microkernels"],
        "exam_points": ["Compare design differences"],
        "quick_revision": ["Linux is monolithic, Minix is microkernel"]
    }
    
    md_output = compile_to_markdown(note_dict)
    
    assert "# OS Kernels" in md_output
    assert "## Overview" in md_output
    assert "### Monolithic" in md_output
    assert "## Key Terms" in md_output
    assert "## Exam-Oriented Points" in md_output

# 4. Test Note Creation and Lecture Scoping
def test_note_creation_scoping(db_session):
    lec = Lecture(
        id="lec-notes-test",
        notebook_id="nb-tom-os",
        title="Lec OS Kernels.mp3",
        status="READY"
    )
    db_session.add(lec)
    db_session.commit()
    
    note = Note(
        id="note-test-1",
        notebook_id="nb-tom-os",
        lecture_id="lec-notes-test",
        title="Smart Notes - Lec OS Kernels.mp3",
        structured_content={
            "title": "OS Kernels",
            "summary": "Overview",
            "topics": [],
            "key_terms": [],
            "important_concepts": [],
            "exam_points": [],
            "quick_revision": []
        },
        status="PENDING"
    )
    db_session.add(note)
    db_session.commit()
    
    retrieved = db_session.query(Note).filter(Note.id == "note-test-1").first()
    assert retrieved is not None
    assert retrieved.lecture_id == "lec-notes-test"
    assert retrieved.notebook_id == "nb-tom-os"

# 5. Test Background Ingestion & Structured Notes Generation (Mock LLM response)
@patch("app.services.embedding.EmbeddingProvider.get_embeddings")
@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_generate_notes_pipeline(mock_llm, mock_embeddings, db_session):
    # Mock LLM to return valid JSON matching Pydantic expectations
    mock_response_dict = {
        "title": "Hypervisors and VMs",
        "summary": "This lecture explains the virtualization layer.",
        "topics": [
            {
                "title": "Virtualization",
                "explanation": "Partitions hardware to create VM blocks.",
                "important_points": ["Supports multi-tenancy"],
                "examples": ["VMware ESXi"]
            }
        ],
        "key_terms": ["VM: Virtual Machine"],
        "important_concepts": ["Bare metal speeds"],
        "exam_points": ["State VMware ESXi classification"],
        "quick_revision": ["Type-1 executes directly on hardware"]
    }
    mock_llm.return_value = json.dumps(mock_response_dict)
    mock_embeddings.return_value = [[0.1] * 768]
    
    # Create Transcript
    trans = Transcript(
        id="trans-test-1",
        lecture_id="lec-notes-test",
        text="This is a virtualization lecture covering hypervisors and VMs.",
        language="english",
        duration=50.0
    )
    db_session.add(trans)
    db_session.commit()
    
    # Trigger background compilation
    generate_notes_in_background(
        note_id="note-test-1",
        transcript_id="trans-test-1",
        db_session_factory=TestingSessionLocal
    )
    
    # Verify DB Note status
    note = db_session.query(Note).filter(Note.id == "note-test-1").first()
    assert note.status == "READY"
    assert note.structured_content["title"] == "Hypervisors and VMs"
    
    # Verify Source and Chunks created
    source = db_session.query(Source).filter(Source.id == note.source_id).first()
    assert source is not None
    assert source.source_type == "NOTE"
    assert source.status == "READY"
    
    chunks_count = db_session.query(Chunk).filter(Chunk.source_id == source.id).count()
    assert chunks_count > 0

# 6. Test RAG Retrieval from Generated Notes (Verifies RAG similarity searches find note chunks)
@patch("app.services.embedding.EmbeddingProvider.get_embeddings")
def test_rag_notes_retrieval(mock_embeddings, db_session):
    # Mock search query embedding
    mock_embeddings.return_value = [[0.1] * 768]
    
    # Active search using RAG similarity fetch (Step 5/6 engines)
    # This queries database chunks using pgvector cosine distance
    note = db_session.query(Note).filter(Note.id == "note-test-1").first()
    assert note is not None
    
    results = RAGService.retrieve(
        db=db_session,
        notebook_id="nb-tom-os",
        query_text="Type-1 virtual machines VMware ESXi"
    )
    
    # Results must return note source segments since they are indexed with mock matching vectors
    assert len(results) > 0
    assert any(res[0].source_id == note.source_id for res in results)

# 7. Test Cascade Delete notes (Deleting note clears sources and chunks)
def test_note_cascade_deletion(db_session):
    note = db_session.query(Note).filter(Note.id == "note-test-1").first()
    assert note is not None
    
    source = db_session.query(Source).filter(Source.id == note.source_id).first()
    assert source is not None
    
    chunks_count = db_session.query(Chunk).filter(Chunk.source_id == source.id).count()
    assert chunks_count > 0
    
    # Delete the note source to simulate api endpoint drops
    db_session.delete(source)
    db_session.delete(note)
    db_session.commit()
    
    # Asserts drops cascaded
    assert db_session.query(Note).filter(Note.id == "note-test-1").first() is None
    assert db_session.query(Source).filter(Source.id == source.id).first() is None
    assert db_session.query(Chunk).filter(Chunk.source_id == source.id).count() == 0

# 8. Test Security access boundaries (Jerry querying Tom's notes)
def test_notes_security_access_isolation(db_session):
    # Add a secure note for Tom
    note_tom = Note(
        id="note-tom-secure",
        notebook_id="nb-tom-os",
        title="Tom Secure Guides",
        structured_content={
            "title": "Private",
            "summary": "...",
            "topics": [],
            "key_terms": [],
            "important_concepts": [],
            "exam_points": [],
            "quick_revision": []
        },
        status="READY"
    )
    db_session.add(note_tom)
    db_session.commit()
    
    # Tom (owner) can retrieve it
    retrieved = NoteGenerationService.get_note_by_id(db_session, note_id="note-tom-secure", user_id="user-tom")
    assert retrieved.id == "note-tom-secure"
    
    # Jerry (non-owner) must be forbidden
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
         NoteGenerationService.get_note_by_id(db_session, note_id="note-tom-secure", user_id="user-jerry")
    assert exc_info.value.status_code == 404
