import os
import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException, status
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.core.database import Base, get_db
from app.api.dependencies import get_current_user
from app.models.user import User
from app.models.notebook import Notebook
from app.models.source import Source
from app.models.lecture import Lecture, Transcript
from app.models.note import Note
from app.models.pyq import PYQ
from app.models.chat import ChatSession
from app.services.storage import LocalStorageProvider
from app.core.security import sanitize_error_message

# Test database setup
DATABASE_URL = "sqlite:///./test_security.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Active test user state variable
active_test_user = {"id": "user-tom", "email": "tom@study.edu", "name": "Tom Student"}

def override_get_current_user():
    return active_test_user

def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

# Apply overrides
app.dependency_overrides[get_current_user] = override_get_current_user
app.dependency_overrides[get_db] = override_get_db

client = TestClient(app)

@pytest.fixture(scope="module", autouse=True)
def setup_db():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Create users
        u_tom = User(id="user-tom", email="tom@study.edu", hashed_password="p1")
        u_jerry = User(id="user-jerry", email="jerry@study.edu", hashed_password="p2")
        db.add_all([u_tom, u_jerry])
        db.commit()

        # Create notebooks
        nb_tom = Notebook(id="nb-tom", user_id="user-tom", title="Tom Workspace")
        nb_jerry = Notebook(id="nb-jerry", user_id="user-jerry", title="Jerry Workspace")
        db.add_all([nb_tom, nb_jerry])
        db.commit()

        # Create sources
        src_tom = Source(id="src-tom", notebook_id="nb-tom", name="TomDoc.pdf", source_type="PDF", status="READY", file_path="storage/tom.pdf")
        src_jerry = Source(id="src-jerry", notebook_id="nb-jerry", name="JerryDoc.pdf", source_type="PDF", status="READY", file_path="storage/jerry.pdf")
        db.add_all([src_tom, src_jerry])
        db.commit()

        # Create lectures
        lec_tom = Lecture(id="lec-tom", notebook_id="nb-tom", title="TomLecture.mp3", audio_source_id="src-tom", status="READY")
        lec_jerry = Lecture(id="lec-jerry", notebook_id="nb-jerry", title="JerryLecture.mp3", audio_source_id="src-jerry", status="READY")
        db.add_all([lec_tom, lec_jerry])
        db.commit()

        # Create notes
        note_tom = Note(id="note-tom", notebook_id="nb-tom", lecture_id="lec-tom", title="Tom Notes", status="READY", language_code="en", structured_content={})
        note_jerry = Note(id="note-jerry", notebook_id="nb-jerry", lecture_id="lec-jerry", title="Jerry Notes", status="READY", language_code="en", structured_content={})
        db.add_all([note_tom, note_jerry])
        db.commit()

        # Create PYQs
        pyq_tom = PYQ(id="pyq-tom", notebook_id="nb-tom", source_id="src-tom", title="Tom PYQ", year=2024, subject="OS", status="READY")
        pyq_jerry = PYQ(id="pyq-jerry", notebook_id="nb-jerry", source_id="src-jerry", title="Jerry PYQ", year=2024, subject="OS", status="READY")
        db.add_all([pyq_tom, pyq_jerry])
        db.commit()

        # Create chat sessions
        sess_tom = ChatSession(id="sess-tom", notebook_id="nb-tom", title="Tom Session")
        sess_jerry = ChatSession(id="sess-jerry", notebook_id="nb-jerry", title="Jerry Session")
        db.add_all([sess_tom, sess_jerry])
        db.commit()

        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_security.db"):
            os.remove("./test_security.db")

# 1. Test Cross-Notebook Access Denied (IDOR check)
def test_cross_notebook_access_denied():
    global active_test_user
    active_test_user = {"id": "user-tom", "email": "tom@study.edu", "name": "Tom Student"}
    
    # Tom tries to read Jerry's notebook details
    response = client.get("/api/v1/notebooks/nb-jerry")
    assert response.status_code == 404
    assert "Notebook not found" in response.json()["detail"]

# 2. Test Cross-User Source Access Denied
def test_cross_user_source_access_denied():
    global active_test_user
    active_test_user = {"id": "user-tom", "email": "tom@study.edu", "name": "Tom Student"}

    # Tom tries to read Jerry's source document details
    response = client.get("/api/v1/sources/src-jerry")
    assert response.status_code == 404

# 3. Test Cross-User Chat Session Access Denied
def test_cross_user_chat_session_access_denied():
    global active_test_user
    active_test_user = {"id": "user-tom", "email": "tom@study.edu", "name": "Tom Student"}

    # Tom tries to retrieve messages from Jerry's chat session
    response = client.get("/api/v1/chat/sessions/sess-jerry/messages")
    assert response.status_code == 404

# 4. Test Cross-User Lecture Access Denied
def test_cross_user_lecture_access_denied():
    global active_test_user
    active_test_user = {"id": "user-tom", "email": "tom@study.edu", "name": "Tom Student"}

    # Tom tries to read Jerry's lecture
    response = client.get("/api/v1/lectures/lec-jerry")
    assert response.status_code == 404

# 5. Test Cross-User Note Access Denied
def test_cross_user_note_access_denied():
    global active_test_user
    active_test_user = {"id": "user-tom", "email": "tom@study.edu", "name": "Tom Student"}

    # Tom tries to fetch Jerry's notes
    response = client.get("/api/v1/notes/note-jerry")
    assert response.status_code == 404

# 6. Test Cross-User PYQ Access Denied
def test_cross_user_pyq_access_denied():
    global active_test_user
    active_test_user = {"id": "user-tom", "email": "tom@study.edu", "name": "Tom Student"}

    # Tom tries to fetch Jerry's PYQ paper details
    response = client.get("/api/v1/pyq/pyq-jerry")
    assert response.status_code == 404

# 7. Test Cross-User Export Access Denied
def test_cross_user_export_access_denied():
    global active_test_user
    active_test_user = {"id": "user-tom", "email": "tom@study.edu", "name": "Tom Student"}

    # Tom tries to export Jerry's notes (should fail permission check)
    payload = {
        "export_type": "NOTE",
        "resource_id": "note-jerry",
        "format": "PDF"
    }
    response = client.post("/api/v1/exports/generate", json=payload)
    assert response.status_code == 404

# 8. Test Path Traversal Upload Sanitization
def test_path_traversal_upload_sanitization():
    provider = LocalStorageProvider(base_dir="test_storage")
    
    # Save a file with traversal characters in its name
    saved_path = provider.save_file(b"test data", "../../../evil.txt")
    
    # Verify the physical filename is a secure UUID and stored within base folder
    base_abs = os.path.abspath("test_storage")
    assert os.path.abspath(saved_path).startswith(base_abs)
    assert "evil.txt" not in saved_path
    
    # Cleanup
    provider.delete_file(saved_path)
    if os.path.exists("test_storage"):
        import shutil
        shutil.rmtree("test_storage")

# 9. Test Path Traversal Deletion Blocked
def test_path_traversal_deletion_blocked():
    provider = LocalStorageProvider(base_dir="test_storage")
    
    # Try deleting a file outside target directory (e.g. system files or database files)
    assert provider.delete_file("../../../studysnap_dev.db") is False
    assert provider.delete_file("/etc/passwd") is False

# 10. Test Invalid File Extension Rejection
def test_invalid_file_extension_rejection():
    # Attempt to upload executable file
    files = {"file": ("malicious.exe", b"executable bytes", "application/octet-stream")}
    data = {"notebook_id": "nb-tom"}
    response = client.post("/api/v1/sources/upload", data=data, files=files)
    assert response.status_code == 415
    assert "not supported" in response.json()["detail"]

# 11. Test Error Sanitization (Internal Error details are hidden)
def test_error_sanitization():
    # Division by zero or database errors
    err1 = Exception("sqlite3.OperationalError: no such column: pass")
    err2 = Exception("C:\\Users\\abhay\\SecretFolder\\key.txt not found")
    
    sanitized1 = sanitize_error_message(err1)
    sanitized2 = sanitize_error_message(err2)
    
    assert "column" not in sanitized1
    assert "sqlite" not in sanitized1.lower()
    assert "C:\\Users" not in sanitized2
    assert "key" not in sanitized2
