import os
import json
import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from pydantic import ValidationError
from fastapi import HTTPException

from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.source import Source
from app.models.pyq import PYQ, Question, Topic, QuestionSimilarity
from app.services.pyq import (
    calculate_cosine_similarity,
    normalize_question_text,
    process_pyq_in_background,
    PYQService
)
from app.schemas.pyq import LLMQuestionExtractionSchema

DATABASE_URL = "sqlite:///./test_pyq_studysnap.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="module")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed users and notebooks
        u1 = User(id="user-mary", email="mary@study.edu", hashed_password="pw1")
        u2 = User(id="user-jack", email="jack@study.edu", hashed_password="pw2")
        
        nb1 = Notebook(id="nb-mary-networks", user_id="user-mary", title="Mary Networks")
        nb2 = Notebook(id="nb-jack-networks", user_id="user-jack", title="Jack Networks")
        
        db.add_all([u1, u2, nb1, nb2])
        db.commit()
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_pyq_studysnap.db"):
            os.remove("./test_pyq_studysnap.db")

# 1. Test Cosine Similarity Math Helper
def test_calculate_cosine_similarity():
    vec1 = [1.0, 0.0, 0.0]
    vec2 = [1.0, 0.0, 0.0]
    assert abs(calculate_cosine_similarity(vec1, vec2) - 1.0) < 1e-5
    
    vec3 = [0.0, 1.0, 0.0]
    assert calculate_cosine_similarity(vec1, vec3) == 0.0
    
    # Check invalid vectors sizes
    assert calculate_cosine_similarity([0.1], [0.1, 0.2]) == 0.0

# 2. Test Question Text Normalizer
def test_normalize_question_text():
    assert normalize_question_text("Q1. Explain virtualization") == "explain virtualization"
    assert normalize_question_text("1) Differentiate IaaS vs PaaS") == "differentiate iaas vs paas"
    assert normalize_question_text("Q.1 Describe virtualization types.") == "describe virtualization types."
    assert normalize_question_text("Explain virtualization.") == "explain virtualization."

# 3. Test LLM extraction schema validations
def test_llm_extraction_schema_validation():
    valid_payload = {
        "questions": [
            {
                "question_number": "Q1",
                "question_text": "Explain virtualization in detail.",
                "marks": 10,
                "question_type": "Descriptive",
                "subquestions": ["What is type 1?", "What is type 2?"]
            }
        ]
    }
    validated = LLMQuestionExtractionSchema(**valid_payload)
    assert len(validated.questions) == 1
    assert validated.questions[0].question_number == "Q1"
    
    invalid_payload = {
        "questions": [
            {
                "question_number": "Q1"
            }
        ]
    }
    with pytest.raises(ValidationError):
        LLMQuestionExtractionSchema(**invalid_payload)

# 4. Test background PYQ ingestion & analysis (Mocked LLM responses)
@patch("app.services.embedding.MockEmbeddingProvider.get_embedding")
@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_process_pyq_background(mock_llm, mock_embedding, db_session):
    # Set mock LLM return values
    questions_response = {
        "questions": [
            {
                "question_number": "Q1",
                "question_text": "Explain bare metal hypervisors vs hosted hypervisors.",
                "marks": 10,
                "question_type": "Descriptive",
                "subquestions": []
            },
            {
                "question_number": "Q2",
                "question_text": "Differentiate IaaS, PaaS and SaaS service categories.",
                "marks": 5,
                "question_type": "Descriptive",
                "subquestions": []
            }
        ]
    }
    
    topics_response = {
        "topics_mapping": [
            { "question_number": "Q1", "topics": ["Virtualization", "Hypervisors"] },
            { "question_number": "Q2", "topics": ["Cloud Services", "IaaS"] }
        ]
    }
    
    # Setup mock returns
    mock_llm.side_effect = [
        json.dumps(questions_response),
        json.dumps(topics_response)
    ]
    mock_embedding.return_value = [0.1] * 768

    # Create PYQ DB entry
    pyq = PYQ(
        id="pyq-background-test",
        notebook_id="nb-mary-networks",
        title="Networks 2024 Exam.pdf",
        year=2024,
        subject="Networks",
        status="PENDING"
    )
    db_session.add(pyq)
    db_session.commit()

    # Trigger background parse task
    with patch("app.services.document.PDFProcessor.extract_text_with_metadata") as mock_pdf:
        mock_pdf.return_value = [{"text": "Networks Exam Paper 2024. Q1. Explain bare metal hypervisors vs hosted hypervisors. Q2. Differentiate IaaS, PaaS and SaaS."}]
        
        process_pyq_in_background(
            pyq_id="pyq-background-test",
            file_path="mock/path.pdf",
            filename="Networks 2024 Exam.pdf",
            db_session_factory=TestingSessionLocal
        )

    # Assert PYQ status updated to READY
    pyq_db = db_session.query(PYQ).filter(PYQ.id == "pyq-background-test").first()
    assert pyq_db is not None
    assert pyq_db.status == "READY"

    # Assert questions created
    q_list = db_session.query(Question).filter(Question.pyq_id == "pyq-background-test").all()
    assert len(q_list) == 2
    assert q_list[0].question_number == "Q1"
    assert q_list[0].marks == 10
    
    # Assert topics linked
    assert len(q_list[0].topics) > 0
    assert any(t.name == "Virtualization" for t in q_list[0].topics)

# 5. Test semantic similarity comparison check inside notebook
@patch("app.services.embedding.MockEmbeddingProvider.get_embedding")
@patch("app.services.ai_provider.MockLLMProvider.generate_response")
def test_pyq_semantic_similarity_matching(mock_llm, mock_embedding, db_session):
    # Setup a second PYQ for the same notebook (representing year 2025)
    questions_response_2025 = {
        "questions": [
            {
                "question_number": "Q1",
                "question_text": "What are bare metal hypervisors? Define ESXi virtualization.",
                "marks": 10,
                "question_type": "Descriptive",
                "subquestions": []
            }
        ]
    }
    topics_response_2025 = {
        "topics_mapping": [
            { "question_number": "Q1", "topics": ["Virtualization", "Hypervisors"] }
        ]
    }
    
    mock_llm.side_effect = [
        json.dumps(questions_response_2025),
        json.dumps(topics_response_2025)
    ]
    # Return highly matching vectors to trigger SIMILAR match types
    mock_embedding.return_value = [0.1] * 768

    pyq_2025 = PYQ(
        id="pyq-background-test-2",
        notebook_id="nb-mary-networks",
        title="Networks 2025 Exam.pdf",
        year=2025,
        subject="Networks",
        status="PENDING"
    )
    db_session.add(pyq_2025)
    db_session.commit()

    with patch("app.services.document.PDFProcessor.extract_text_with_metadata") as mock_pdf:
        mock_pdf.return_value = [{"text": "Networks Exam 2025. Q1. What are bare metal hypervisors?"}]
        
        process_pyq_in_background(
            pyq_id="pyq-background-test-2",
            file_path="mock/path2.pdf",
            filename="Networks 2025 Exam.pdf",
            db_session_factory=TestingSessionLocal
        )

    # Check that similarity rows were inserted (Q1 in 2024 matched Q1 in 2025!)
    sims = db_session.query(QuestionSimilarity).all()
    assert len(sims) > 0
    assert sims[0].similarity_type in ["EXACT", "SIMILAR", "RELATED"]

# 6. Test Dashboard Analysis aggregates (ranking rankings topics & repeated lists)
def test_pyq_dashboard_analysis(db_session):
    analysis = PYQService.analyze_pyq(db_session, pyq_id="pyq-background-test-2", user_id="user-mary")
    
    assert analysis["total_questions"] == 3 # 2 from 2024, 1 from 2025
    assert 2024 in analysis["years"]
    assert 2025 in analysis["years"]
    
    # Assert Virtualization ranked top as high-frequency topic
    assert len(analysis["important_topics"]) > 0
    assert analysis["important_topics"][0]["topic"] in ["Virtualization", "Hypervisors"]
    
    # Assert similar questions aggregated in repeated list
    assert len(analysis["repeated_questions"]) > 0
    assert "bare metal hypervisors" in analysis["repeated_questions"][0]["question_text"].lower()

# 7. Test PYQ access boundaries security permissions
def test_pyq_permission_isolation(db_session):
    # Jack trying to fetch Mary's PYQ analysis must throw 404
    with pytest.raises(HTTPException) as exc_info:
        PYQService.analyze_pyq(db_session, pyq_id="pyq-background-test-2", user_id="user-jack")
    assert exc_info.value.status_code == 404

# 8. Test Cascade Delete PYQ cascades to drop questions and similarity records
def test_pyq_cascade_deletes(db_session):
    pyq = db_session.query(PYQ).filter(PYQ.id == "pyq-background-test").first()
    assert pyq is not None
    
    # Check related questions exist
    q_count = db_session.query(Question).filter(Question.pyq_id == "pyq-background-test").count()
    assert q_count > 0

    # Delete PYQ
    db_session.delete(pyq)
    db_session.commit()

    # Asserts drops cascaded
    assert db_session.query(PYQ).filter(PYQ.id == "pyq-background-test").first() is None
    assert db_session.query(Question).filter(Question.pyq_id == "pyq-background-test").count() == 0
    
    # Similarity mapping linked to Q1/Q2 must be deleted as well
    assert db_session.query(QuestionSimilarity).filter(QuestionSimilarity.question_id == "question-q1").count() == 0
