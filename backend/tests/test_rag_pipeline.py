import os
import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.source import Source
from app.models.chunk import Chunk
from app.models.chat import ChatSession, ChatMessage

from app.services.rag import RAGService
from app.services.ai_provider import LLMProviderFactory, MockLLMProvider

DATABASE_URL = "sqlite:///./test_rag_studysnap.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed test user and notebooks
        u = User(id="student-1", email="student@college.edu", hashed_password="pwd")
        nb = Notebook(id="notebook-comp", user_id="student-1", title="Computer Science")
        
        sess = ChatSession(id="session-1", notebook_id="notebook-comp", title="RAG Session")
        
        db.add_all([u, nb, sess])
        db.commit()
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_rag_studysnap.db"):
            os.remove("./test_rag_studysnap.db")

# 1. Test Context Builder format
def test_rag_context_builder():
    mock_src = MagicMock()
    mock_src.name = "Chapter1.pdf"
    
    chunk1 = MagicMock(spec=Chunk)
    chunk1.text = "CPU executes code cycles."
    chunk1.page_number = 4
    chunk1.source = mock_src
    
    chunk2 = MagicMock(spec=Chunk)
    chunk2.text = "Memory stores data registers."
    chunk2.page_number = 10
    chunk2.source = mock_src

    context = RAGService.build_context([chunk1, chunk2])
    
    assert "Chapter1.pdf" in context
    assert "Page 4" in context
    assert "Page 10" in context
    assert "CPU executes code cycles." in context

# 2. Test Prompt Builder composition
def test_rag_prompt_builder():
    context = "Document: notes.txt\nContent: 'RAG is powerful'"
    history = [
        {"role": "user", "content": "Explain RAG."},
        {"role": "assistant", "content": "RAG stands for Retrieval-Augmented Generation."}
    ]
    query = "Is it source grounded?"
    
    prompt = RAGService.build_prompt(context, query, history)
    
    assert "RAG is powerful" in prompt
    assert "Explain RAG." in prompt
    assert "RAG stands for Retrieval-Augmented Generation." in prompt
    assert "Is it source grounded?" in prompt

# 3. Test Low Similarity Score threshold handler
@pytest.mark.asyncio
@patch.object(RAGService, "retrieve")
async def test_low_similarity_threshold(mock_retrieve, db_session):
    # Mock retrieval to return score (0.1) below default threshold (0.35)
    mock_chunk = MagicMock(spec=Chunk)
    mock_retrieve.return_value = [(mock_chunk, 0.1)]
    
    result = await RAGService.execute_rag_query(
        db=db_session,
        notebook_id="notebook-comp",
        query_text="unrelated question",
        history_messages=[]
    )
    
    assert result["answer"] == "I couldn't find enough information about this in your selected sources."
    assert len(result["citations"]) == 0

# 4. Test RAG citation list extraction
@pytest.mark.asyncio
@patch.object(RAGService, "retrieve")
@patch.object(LLMProviderFactory, "get_provider")
async def test_citation_generation(mock_get_provider, mock_retrieve, db_session):
    mock_src = MagicMock()
    mock_src.name = "Textbook.pdf"
    
    chunk = MagicMock(spec=Chunk)
    chunk.id = "c-12"
    chunk.source_id = "src-1"
    chunk.text = "Grounding validation rules."
    chunk.page_number = 5
    chunk.source = mock_src
    
    # Mock retrieval to return score above threshold (0.8)
    mock_retrieve.return_value = [(chunk, 0.8)]
    
    # Mock LLM response
    mock_llm = MagicMock(spec=MockLLMProvider)
    mock_llm.generate_response.return_value = "Answer generated using textbook contents."
    mock_get_provider.return_value = mock_llm
    
    result = await RAGService.execute_rag_query(
        db=db_session,
        notebook_id="notebook-comp",
        query_text="grounding",
        history_messages=[]
    )
    
    assert result["answer"] == "Answer generated using textbook contents."
    assert len(result["citations"]) == 1
    assert result["citations"][0]["source_id"] == "src-1"
    assert result["citations"][0]["name"] == "Textbook.pdf"
    assert result["citations"][0]["page"] == 5
    assert result["citations"][0]["text"] == "Grounding validation rules."

# 5. Test History Memory Truncation Limit
def test_history_memory_limit():
    context = "Source material"
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3"},
        {"role": "user", "content": "q4"},
        {"role": "assistant", "content": "a4"},
        {"role": "user", "content": "q5"},
        {"role": "assistant", "content": "a5"}
    ]
    query = "current query"
    
    with patch.object(settings, "RAG_HISTORY_LIMIT", 4):
        prompt = RAGService.build_prompt(context, query, history)
        
        # q1 and q2 should be truncated since history limit is 4 (includes 2 user turns + 2 assistant turns)
        assert "q1" not in prompt
        assert "q2" not in prompt
        # q4 and q5 should be preserved
        assert "q4" in prompt
        assert "q5" in prompt
