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
from app.models.pyq import PYQ, Question, Topic
from app.models.learning import QuizAttempt, QuizAttemptAnswer
from app.schemas.learning import QuizAttemptCreate, QuizAttemptAnswerCreate
from app.services.adaptive_quiz import AdaptiveQuizService
from app.services.personalization import PersonalizationService

DATABASE_URL = "sqlite:///./test_adaptive.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="function")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed user, notebook, sources
        u1 = User(id="user-mary", email="mary@adaptive.edu", hashed_password="pw1")
        u2 = User(id="user-jack", email="jack@adaptive.edu", hashed_password="pw2")
        db.add_all([u1, u2])
        db.commit()

        nb1 = Notebook(id="nb-mary", user_id="user-mary", title="Mary Notebook")
        nb2 = Notebook(id="nb-jack", user_id="user-jack", title="Jack Notebook")
        db.add_all([nb1, nb2])
        db.commit()

        # Seed PYQ, Topics for Mary
        pyq_m = PYQ(id="pyq-mary", notebook_id="nb-mary", title="Mary Exam Paper", status="READY")
        t_vm = Topic(id="topic-vm", name="Virtualization")
        t_sec = Topic(id="topic-sec", name="Cloud Security")
        db.add_all([pyq_m, t_vm, t_sec])
        db.commit()

        # Questions for Mary
        q1 = Question(id="q1", pyq_id="pyq-mary", question_number="1", question_text="Virtualization question 1", year=2024, question_type="MCQ")
        q2 = Question(id="q2", pyq_id="pyq-mary", question_number="2", question_text="Virtualization question 2", year=2024, question_type="MCQ")
        q1.topics.append(t_vm)
        q2.topics.append(t_vm)
        db.add_all([q1, q2])
        db.commit()

        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_adaptive.db"):
            os.remove("./test_adaptive.db")

# 1. Test Topic Priority Weight Calculation
def test_determine_topic_priority_weight():
    # Weak + high PYQ -> 100
    assert AdaptiveQuizService.determine_topic_priority_weight(accuracy=45.0, pyq_freq=3) == 100.0
    # Weak + no PYQ -> 80
    assert AdaptiveQuizService.determine_topic_priority_weight(accuracy=45.0, pyq_freq=0) == 80.0
    # Moderate + high PYQ -> 60
    assert AdaptiveQuizService.determine_topic_priority_weight(accuracy=65.0, pyq_freq=2) == 60.0
    # Moderate + no PYQ -> 40
    assert AdaptiveQuizService.determine_topic_priority_weight(accuracy=65.0, pyq_freq=0) == 40.0
    # Strong + high PYQ -> 20
    assert AdaptiveQuizService.determine_topic_priority_weight(accuracy=90.0, pyq_freq=1) == 20.0
    # Strong + no PYQ -> 10
    assert AdaptiveQuizService.determine_topic_priority_weight(accuracy=90.0, pyq_freq=0) == 10.0

# 2. Test Adaptive Difficulty Scaling rules
def test_resolve_adaptive_difficulty_scaling(db_session):
    # Case A: Less than 3 attempts -> Default to Medium
    assert AdaptiveQuizService.resolve_adaptive_difficulty(db_session, "nb-mary", "Virtualization", "user-mary") == "Medium"

    # Case B: High accuracy in recent attempts (last 5 answers >= 80% correct) -> Hard
    attempt_high = QuizAttemptCreate(
        notebook_id="nb-mary", score=4, total_questions=4,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="B", correct_answer="B", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q3", selected_answer="C", correct_answer="C", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q4", selected_answer="D", correct_answer="D", is_correct=True, topic_name="Virtualization")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt_high, "user-mary")
    assert AdaptiveQuizService.resolve_adaptive_difficulty(db_session, "nb-mary", "Virtualization", "user-mary") == "Hard"

    # Case C: Low accuracy in recent attempts (last 5 answers < 40% correct) -> Easy
    attempt_low = QuizAttemptCreate(
        notebook_id="nb-mary", score=0, total_questions=3,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q5", selected_answer="A", correct_answer="B", is_correct=False, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q6", selected_answer="A", correct_answer="B", is_correct=False, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q7", selected_answer="A", correct_answer="B", is_correct=False, topic_name="Virtualization")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt_low, "user-mary")
    # Last 5 attempts has Q4(correct), Q5(wrong), Q6(wrong), Q7(wrong) + one old Q3(correct) -> 2/5 correct = 40% (Medium)
    # Let's add one more wrong to drop below 40%
    attempt_low2 = QuizAttemptCreate(
        notebook_id="nb-mary", score=0, total_questions=1,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q8", selected_answer="A", correct_answer="B", is_correct=False, topic_name="Virtualization")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt_low2, "user-mary")
    # Last 5 attempts VM: Q8(wrong), Q7(wrong), Q6(wrong), Q5(wrong), Q4(correct) -> 1/5 correct = 20% (< 40%) -> Easy
    assert AdaptiveQuizService.resolve_adaptive_difficulty(db_session, "nb-mary", "Virtualization", "user-mary") == "Easy"

# 3. Test Revision Priority Score calculations
def test_revision_priority_score(db_session):
    # Setup weak topic (Virtualization) with attempts and pyq questions
    attempt = QuizAttemptCreate(
        notebook_id="nb-mary", score=1, total_questions=4,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="B", correct_answer="A", is_correct=False, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q3", selected_answer="C", correct_answer="A", is_correct=False, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q4", selected_answer="D", correct_answer="A", is_correct=False, topic_name="Virtualization")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt, "user-mary")

    priorities = PersonalizationService.get_revision_priorities(db_session, "nb-mary", "user-mary")
    assert len(priorities) == 1
    # Accuracy = 25%. confidence = MEDIUM (4 attempts, value = 1). pyq_freq = 2. recent_incorrect = 3.
    # Score = (100 - 25) * 1.5 + (3 - 1) * 10 + 2 * 5 + 3 * 8
    #       = 75 * 1.5 + 20 + 10 + 24
    #       = 112.5 + 54 = 166.5
    assert priorities[0]["revision_score"] == 166.5

# 4. Test PYQ question selection and repetitions filter
def test_pyq_practice_selector(db_session):
    # User attempts question 1
    attempt = QuizAttemptCreate(
        notebook_id="nb-mary", score=1, total_questions=1,
        answers=[
            QuizAttemptAnswerCreate(question_text="Virtualization question 1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Virtualization")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt, "user-mary")

    # Start PYQ Practice Mode for 1 question. It should select virtualization question 2 (avoiding repeat q1).
    import asyncio
    quiz = asyncio.run(AdaptiveQuizService.generate_adaptive_quiz(
        db_session, "nb-mary", "PYQ_PRACTICE", count=1, requested_diff="Medium", topic_name="Virtualization", user_id="user-mary"
    ))
    assert quiz["questions"][0]["question"] == "Virtualization question 2"

# 5. Test Smart Quiz proportional topic distribution
def test_smart_quiz_distribution(db_session):
    # Mocking get_topic_performance and get_notebook_available_topics
    with patch.object(PersonalizationService, "get_topic_performance", return_value=[
        {"topic_name": "Virtualization", "attempts": 6, "correct": 2, "accuracy": 33.3, "classification": "WEAK", "confidence": "HIGH", "pyq_frequency": 2},
        {"topic_name": "Cloud Security", "attempts": 6, "correct": 5, "accuracy": 83.3, "classification": "STRONG", "confidence": "HIGH", "pyq_frequency": 1}
    ]), patch.object(AdaptiveQuizService, "get_notebook_available_topics", return_value=["Virtualization", "Cloud Security"]):
        
        # Smart quiz with count = 10.
        # Priority weights: VM = 100.0, Sec = 20.0
        # Total weight = 120.0
        # VM count = round((100/120)*10) = 8 questions
        # Sec count = 10 - 8 = 2 questions
        
        # We also mock the Gemini generator method to run without calling google APIs
        async def mock_generator(db, nb, topic, count, diff, *args, **kwargs):
            return [{"question": f"{topic} q", "topic": topic} for _ in range(count)]
        
        with patch.object(AdaptiveQuizService, "_generate_rag_questions_for_topic", side_effect=mock_generator):
            import asyncio
            quiz = asyncio.run(AdaptiveQuizService.generate_adaptive_quiz(
                db_session, "nb-mary", "SMART", count=10, requested_diff="Medium", topic_name=None, user_id="user-mary"
            ))
            questions = quiz["questions"]
            vm_qs = [q for q in questions if q["topic"] == "Virtualization"]
            sec_qs = [q for q in questions if q["topic"] == "Cloud Security"]
            assert len(vm_qs) == 8
            assert len(sec_qs) == 2

# 6. Test Security isolations
def test_security_isolation_boundaries(db_session):
    # Jack trying to generate adaptive quiz using Mary's notebook must throw 404
    import asyncio
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(AdaptiveQuizService.generate_adaptive_quiz(
            db_session, "nb-mary", "SMART", count=5, requested_diff="Medium", topic_name=None, user_id="user-jack"
        ))
    assert exc_info.value.status_code == 404
