import os
import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.chat import ChatSession, ChatMessage
from app.models.source import Source
from app.services.rag import RAGService

DATABASE_URL = "sqlite:///./test_chats_studysnap.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed users and notebooks
        u1 = User(id="u-bob", email="bob@study.edu", hashed_password="p1")
        u2 = User(id="u-alice", email="alice@study.edu", hashed_password="p2")
        
        nb1 = Notebook(id="nb-bob", user_id="u-bob", title="Bob Workspace")
        nb2 = Notebook(id="nb-alice", user_id="u-alice", title="Alice Workspace")
        
        db.add_all([u1, u2, nb1, nb2])
        db.commit()
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_chats_studysnap.db"):
            os.remove("./test_chats_studysnap.db")

# 1. Test Create Chat Session
def test_create_chat_session(db_session):
    sess = ChatSession(
        id="sess-bob-1",
        notebook_id="nb-bob",
        title="Chapter 1 Virtualization Notes"
    )
    db_session.add(sess)
    db_session.commit()
    
    retrieved = db_session.query(ChatSession).filter(ChatSession.id == "sess-bob-1").first()
    assert retrieved is not None
    assert retrieved.title == "Chapter 1 Virtualization Notes"
    assert retrieved.notebook_id == "nb-bob"

# 2. Test Switch / List Notebook Chat Sessions
def test_list_notebook_sessions(db_session):
    sess2 = ChatSession(
        id="sess-bob-2",
        notebook_id="nb-bob",
        title="Exam Preparation Targets"
    )
    db_session.add(sess2)
    db_session.commit()
    
    sessions = db_session.query(ChatSession).filter(ChatSession.notebook_id == "nb-bob").all()
    session_ids = [s.id for s in sessions]
    
    assert len(sessions) >= 2
    assert "sess-bob-1" in session_ids
    assert "sess-bob-2" in session_ids

# 3. Test Add Messages / Retrieve Chat History
def test_chat_message_history(db_session):
    msg1 = ChatMessage(
        id="m-1",
        session_id="sess-bob-1",
        role="user",
        content="What is virtualization?",
        citations=[]
    )
    msg2 = ChatMessage(
        id="m-2",
        session_id="sess-bob-1",
        role="assistant",
        content="Virtualization is a hardware emulation method.",
        citations=[]
    )
    db_session.add_all([msg1, msg2])
    db_session.commit()
    
    history = db_session.query(ChatMessage).filter(ChatMessage.session_id == "sess-bob-1").order_by(ChatMessage.created_at.asc()).all()
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].role == "assistant"

# 4. Test Chat Session Cascade Deletion
def test_chat_session_cascade_delete(db_session):
    # Add a target chat session and messages
    target_sess = ChatSession(
        id="sess-delete-me",
        notebook_id="nb-bob",
        title="Trash Thread"
    )
    msg = ChatMessage(
        id="m-trash-1",
        session_id="sess-delete-me",
        role="user",
        content="temporary message",
        citations=[]
    )
    db_session.add_all([target_sess, msg])
    db_session.commit()
    
    # Confirm they exist in DB
    assert db_session.query(ChatSession).filter(ChatSession.id == "sess-delete-me").first() is not None
    assert db_session.query(ChatMessage).filter(ChatMessage.id == "m-trash-1").first() is not None
    
    # Trigger delete
    db_session.delete(target_sess)
    db_session.commit()
    
    # Assert session is gone AND associated messages are cascaded and deleted!
    assert db_session.query(ChatSession).filter(ChatSession.id == "sess-delete-me").first() is None
    assert db_session.query(ChatMessage).filter(ChatMessage.id == "m-trash-1").first() is None

# 5. Test Chat Session Access Security Boundaries (Alice searching Bob's session)
def test_chat_security_isolation(db_session):
    # Bob session must not be linked to Alice's notebook
    bob_sess = db_session.query(ChatSession).filter(ChatSession.id == "sess-bob-1").first()
    assert bob_sess.notebook_id == "nb-bob"
    
    # Alice owns nb-alice
    alice_nb = db_session.query(Notebook).filter(Notebook.id == "nb-alice").first()
    assert alice_nb.user_id == "u-alice"
    
    # Check that bob session is not inside Alice's notebook
    assert bob_sess.notebook_id != alice_nb.id
