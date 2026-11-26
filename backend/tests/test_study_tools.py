import os
import json
import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi import HTTPException

from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.source import Source
from app.models.chunk import Chunk
from app.services.study_tool import StudyToolsService, format_seconds, build_chunk_citation

DATABASE_URL = "sqlite:///./test_study_tools.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed users, notebooks, and source documents
        u1 = User(id="user-mary", email="mary@study.edu", hashed_password="pw1")
        u2 = User(id="user-jack", email="jack@study.edu", hashed_password="pw2")
        
        nb1 = Notebook(id="nb-mary", user_id="user-mary", title="Mary Workspace")
        nb2 = Notebook(id="nb-jack", user_id="user-jack", title="Jack Workspace")
        
        src1 = Source(id="src-doc1", notebook_id="nb-mary", name="Operating_Systems.pdf", source_type="PDF", status="READY")
        src2 = Source(id="src-doc2", notebook_id="nb-jack", name="Private_Notes.pdf", source_type="PDF", status="READY")
        
        # Add chunks for Mary's document
        c1 = Chunk(id="chk1", source_id="src-doc1", chunk_index=0, text="Process scheduling is a core OS technique.", page_number=4)
        c2 = Chunk(id="chk2", source_id="src-doc1", chunk_index=1, text="Virtual memory maps virtual addresses to physical.", page_number=10)
        
        db.add_all([u1, u2, nb1, nb2, src1, src2, c1, c2])
        db.commit()
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_study_tools.db"):
            os.remove("./test_study_tools.db")

# 1. Test Citation Formatting Helpers
def test_format_seconds():
    assert format_seconds(0.0) == "00:00"
    assert format_seconds(65.0) == "01:05"
    assert format_seconds(3605.0) == "60:05"

def test_build_chunk_citation():
    # Regular page number document chunk
    src = Source(name="Cloud.pdf")
    chunk = Chunk(source=src, page_number=12)
    assert build_chunk_citation(chunk) == "Cloud.pdf — Page 12"

    # Transcript chunk with time segment metadata
    src_t = Source(name="Lect1.mp3 Transcript", source_type="TRANSCRIPT")
    chunk_t = Chunk(source=src_t, location_metadata={"start_time": 90.0, "end_time": 125.0})
    assert build_chunk_citation(chunk_t) == "Lect1.mp3 Transcript — 01:30–02:05"

# 2. Test context resolvers security boundaries
def test_resolve_context_chunks_ownership(db_session):
    # Mary resolving her own document
    chunks = StudyToolsService.resolve_context_chunks(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, user_id="user-mary"
    )
    assert len(chunks) == 2

    # Jack trying to access Mary's workspace notebook must throw 404
    with pytest.raises(HTTPException) as exc_info:
        StudyToolsService.resolve_context_chunks(
            db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, user_id="user-jack"
        )
    assert exc_info.value.status_code == 404

    # Mary trying to access Jack's source document inside her own notebook must throw 404
    with pytest.raises(HTTPException) as exc_info:
        StudyToolsService.resolve_context_chunks(
            db_session, notebook_id="nb-mary", source_id="src-doc2", lecture_id=None, user_id="user-mary"
        )
    assert exc_info.value.status_code == 404

# 3. Test Empty workspace grounding block errors
def test_insufficient_source_handling(db_session):
    # Jack's workspace has no chunks. Accessing it must fail with grounding fallback message.
    with pytest.raises(HTTPException) as exc_info:
        # We invoke generate_tool_content synchronously to verify exception bubble
        import asyncio
        asyncio.run(StudyToolsService.generate_tool_content(
            db_session, notebook_id="nb-jack", source_id=None, lecture_id=None, tool="summarize", parameters={}, user_id="user-jack"
        ))
    assert exc_info.value.status_code == 400
    assert "I couldn't find enough information" in exc_info.value.detail

# 4. Test Study Helpers with mock LLM provider
@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_summarize_tool(mock_llm, db_session):
    summary_response = {
        "concise_summary": "OS core includes process scheduling and memory virtualization.",
        "important_points": ["Point A", "Point B"],
        "key_concepts": ["Paging", "Scheduling"]
    }
    mock_llm.return_value = json.dumps(summary_response)

    import asyncio
    res = asyncio.run(StudyToolsService.generate_tool_content(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, tool="summarize", parameters={}, user_id="user-mary"
    ))
    assert res["concise_summary"] == summary_response["concise_summary"]
    assert "Paging" in res["key_concepts"]

@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_explain_simply_tool(mock_llm, db_session):
    mock_llm.return_value = json.dumps({"explanation": "Simple terms explanation."})
    
    import asyncio
    res = asyncio.run(StudyToolsService.generate_tool_content(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, tool="explain_simply", parameters={}, user_id="user-mary"
    ))
    assert res["explanation"] == "Simple terms explanation."

@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_explain_with_example_tool(mock_llm, db_session):
    mock_llm.return_value = json.dumps({
        "explanation": "Virtualization acts like a buffer.",
        "example": "A hypervisor running windows.",
        "example_is_source_provided": False
    })
    
    import asyncio
    res = asyncio.run(StudyToolsService.generate_tool_content(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, tool="explain_with_example", parameters={}, user_id="user-mary"
    ))
    assert res["example_is_source_provided"] is False

@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_generate_quiz_tool(mock_llm, db_session):
    quiz_response = {
        "title": "OS Quiz",
        "questions": [
            {
                "question": "What maps virtual address to physical?",
                "options": ["Paging", "I/O", "Clock", "Bus"],
                "correct_answer": "Paging",
                "explanation": "Explanation line.",
                "citation": "Operating_Systems.pdf — Page 10"
            }
        ]
    }
    mock_llm.return_value = json.dumps(quiz_response)
    
    import asyncio
    res = asyncio.run(StudyToolsService.generate_tool_content(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, tool="quiz", parameters={"count": 1}, user_id="user-mary"
    ))
    assert len(res["questions"]) == 1
    assert res["questions"][0]["correct_answer"] == "Paging"

@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_generate_flashcards_tool(mock_llm, db_session):
    cards_response = {
        "cards": [
            {
                "front": "Paging definition?",
                "back": "Translates pages to frames.",
                "citation": "Operating_Systems.pdf — Page 10"
            }
        ]
    }
    mock_llm.return_value = json.dumps(cards_response)
    
    import asyncio
    res = asyncio.run(StudyToolsService.generate_tool_content(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, tool="flashcards", parameters={"count": 1}, user_id="user-mary"
    ))
    assert len(res["cards"]) == 1

@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_generate_exam_answer_tool(mock_llm, db_session):
    answer_response = {
        "introduction": "Intro paragraph",
        "definition": "Definition text",
        "main_explanation": "Main explanatory text",
        "important_points": ["Point A", "Point B"],
        "example": "Source example if any",
        "conclusion": "Conclusion paragraph"
    }
    mock_llm.return_value = json.dumps(answer_response)
    
    import asyncio
    res = asyncio.run(StudyToolsService.generate_tool_content(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, tool="exam_answer", parameters={"user_instruction": "Paging"}, user_id="user-mary"
    ))
    assert res["introduction"] == "Intro paragraph"

@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_generate_study_guide_tool(mock_llm, db_session):
    guide_response = {
        "suggested_study_order": ["Virtual Memory", "Paging"],
        "topics": [
            {
                "topic_name": "Virtual Memory",
                "importance_level": "HIGH",
                "core_concepts": ["Concept 1"],
                "revision_points": ["Point 1"]
            }
        ]
    }
    mock_llm.return_value = json.dumps(guide_response)
    
    import asyncio
    res = asyncio.run(StudyToolsService.generate_tool_content(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, tool="study_guide", parameters={}, user_id="user-mary"
    ))
    assert "Virtual Memory" in res["suggested_study_order"]

@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_generate_important_questions_tool(mock_llm, db_session):
    questions_response = {
        "important_questions": [
            {
                "question": "What is virtualization?",
                "is_pyq_repeated": True,
                "pyq_frequency": 3,
                "pyq_years": [2024],
                "expected_concept_marks": 10
            }
        ]
    }
    mock_llm.return_value = json.dumps(questions_response)
    
    import asyncio
    res = asyncio.run(StudyToolsService.generate_tool_content(
        db_session, notebook_id="nb-mary", source_id="src-doc1", lecture_id=None, tool="important_questions", parameters={}, user_id="user-mary"
    ))
    assert len(res["important_questions"]) == 1
    assert res["important_questions"][0]["is_pyq_repeated"] is True
