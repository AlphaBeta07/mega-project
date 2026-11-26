import os
import json
import pytest
from datetime import datetime
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi import HTTPException

from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.pyq import PYQ, Question, Topic, QuestionTopic
from app.models.learning import QuizAttempt, QuizAttemptAnswer
from app.schemas.learning import QuizAttemptCreate, QuizAttemptAnswerCreate
from app.services.personalization import PersonalizationService

DATABASE_URL = "sqlite:///./test_personalization.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="function")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Create users
        u1 = User(id="user-mary", email="mary@personal.edu", hashed_password="pw1")
        u2 = User(id="user-jack", email="jack@personal.edu", hashed_password="pw2")
        db.add_all([u1, u2])
        db.commit()

        # Create notebooks
        nb1 = Notebook(id="nb-mary", user_id="user-mary", title="Mary Workspace")
        nb2 = Notebook(id="nb-jack", user_id="user-jack", title="Jack Workspace")
        db.add_all([nb1, nb2])
        db.commit()

        # Create PYQ and Topics for Mary
        pyq_m = PYQ(id="pyq-mary", notebook_id="nb-mary", title="Mary Exam Paper", status="READY")
        t_vm = Topic(id="topic-vm", name="Virtualization")
        t_io = Topic(id="topic-io", name="I/O Systems")
        db.add_all([pyq_m, t_vm, t_io])
        db.commit()

        # Add questions linking topics for Mary
        q1 = Question(id="q-vm1", pyq_id="pyq-mary", question_number="1", question_text="Describe virtualization hypervisors.", year=2024)
        q1.topics.append(t_vm)
        db.add(q1)
        db.commit()

        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_personalization.db"):
            os.remove("./test_personalization.db")

# 1. Test Quiz Attempt Recording & Accuracy Calculation
def test_record_quiz_attempt(db_session):
    attempt_in = QuizAttemptCreate(
        notebook_id="nb-mary",
        score=4,
        total_questions=5,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="B", correct_answer="B", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q3", selected_answer="C", correct_answer="C", is_correct=True, topic_name="I/O Systems"),
            QuizAttemptAnswerCreate(question_text="Q4", selected_answer="A", correct_answer="A", is_correct=True, topic_name="I/O Systems"),
            QuizAttemptAnswerCreate(question_text="Q5", selected_answer="A", correct_answer="B", is_correct=False, topic_name="Process Scheduling")
        ]
    )

    res = PersonalizationService.record_quiz_attempt(db_session, attempt_in, "user-mary")
    assert res.score == 4
    assert res.total_questions == 5
    assert res.percentage == 80.0

    # Verify answers saved
    saved_answers = db_session.query(QuizAttemptAnswer).filter_by(attempt_id=res.id).all()
    assert len(saved_answers) == 5
    assert saved_answers[0].topic_name == "Virtualization"
    assert saved_answers[4].is_correct is False

# 2. Test Overview calculations
def test_learning_overview_stats(db_session):
    # Setup multiple attempts
    attempt1 = QuizAttemptCreate(
        notebook_id="nb-mary", score=3, total_questions=5,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="B", correct_answer="B", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q3", selected_answer="C", correct_answer="C", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q4", selected_answer="B", correct_answer="A", is_correct=False, topic_name="I/O Systems"),
            QuizAttemptAnswerCreate(question_text="Q5", selected_answer="A", correct_answer="B", is_correct=False, topic_name="I/O Systems")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt1, "user-mary")

    attempt2 = QuizAttemptCreate(
        notebook_id="nb-mary", score=2, total_questions=3,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q6", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q7", selected_answer="B", correct_answer="B", is_correct=True, topic_name="I/O Systems"),
            QuizAttemptAnswerCreate(question_text="Q8", selected_answer="B", correct_answer="A", is_correct=False, topic_name="I/O Systems")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt2, "user-mary")

    overview = PersonalizationService.get_learning_overview(db_session, "nb-mary", "user-mary")
    assert overview["quizzes_attempted"] == 2
    assert overview["questions_attempted"] == 8
    # 5 correct out of 8 = 62.5%
    assert overview["overall_accuracy"] == 62.5
    assert overview["topics_assessed"] == 2

# 3. Test Empty Performance Data Handlers
def test_empty_learning_overview(db_session):
    overview = PersonalizationService.get_learning_overview(db_session, "nb-mary", "user-mary")
    assert overview["quizzes_attempted"] == 0
    assert overview["questions_attempted"] == 0
    assert overview["overall_accuracy"] == 0.0
    assert overview["topics_assessed"] == 0

    topics = PersonalizationService.get_topic_performance(db_session, "nb-mary", "user-mary")
    assert len(topics) == 0

# 4. Test User & Notebook Isolation boundaries
def test_user_and_notebook_isolation(db_session):
    # Record quiz attempt for Mary in nb-mary
    attempt = QuizAttemptCreate(
        notebook_id="nb-mary", score=2, total_questions=2,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="B", correct_answer="B", is_correct=True, topic_name="Virtualization")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt, "user-mary")

    # Jack trying to fetch Mary's notebook statistics must throw 404
    with pytest.raises(HTTPException) as exc_info:
        PersonalizationService.get_learning_overview(db_session, "nb-mary", "user-jack")
    assert exc_info.value.status_code == 404

    # Mary trying to fetch Jack's empty notebook statistics must return zeros
    overview = PersonalizationService.get_learning_overview(db_session, "nb-jack", "user-jack")
    assert overview["quizzes_attempted"] == 0

# 5. Test Topic Classifications & Heuristics Confidence Levels
def test_topic_performance_classifications(db_session):
    # 1. Test Weak Classification (< 50% accuracy)
    attempt_weak = QuizAttemptCreate(
        notebook_id="nb-mary", score=1, total_questions=3,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="B", correct_answer="A", is_correct=False, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q3", selected_answer="B", correct_answer="A", is_correct=False, topic_name="Virtualization")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt_weak, "user-mary")

    # 2. Test Strong Classification (> 75% accuracy)
    attempt_strong = QuizAttemptCreate(
        notebook_id="nb-mary", score=4, total_questions=4,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="I/O Systems"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="B", correct_answer="B", is_correct=True, topic_name="I/O Systems"),
            QuizAttemptAnswerCreate(question_text="Q3", selected_answer="C", correct_answer="C", is_correct=True, topic_name="I/O Systems"),
            QuizAttemptAnswerCreate(question_text="Q4", selected_answer="D", correct_answer="D", is_correct=True, topic_name="I/O Systems")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt_strong, "user-mary")

    # 3. Test Moderate Classification (50-75% accuracy)
    attempt_mod = QuizAttemptCreate(
        notebook_id="nb-mary", score=2, total_questions=3,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Process Scheduling"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="B", correct_answer="B", is_correct=True, topic_name="Process Scheduling"),
            QuizAttemptAnswerCreate(question_text="Q3", selected_answer="B", correct_answer="A", is_correct=False, topic_name="Process Scheduling")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt_mod, "user-mary")

    topics = PersonalizationService.get_topic_performance(db_session, "nb-mary", "user-mary")
    
    # Virtualization (33.3% accuracy, 3 attempts) -> WEAK, MEDIUM confidence
    t_vm = next(t for t in topics if t["topic_name"] == "Virtualization")
    assert t_vm["classification"] == "WEAK"
    assert t_vm["confidence"] == "MEDIUM"

    # I/O Systems (100% accuracy, 4 attempts) -> STRONG, MEDIUM confidence
    t_io = next(t for t in topics if t["topic_name"] == "I/O Systems")
    assert t_io["classification"] == "STRONG"
    assert t_io["confidence"] == "MEDIUM"

    # Process Scheduling (66.7% accuracy, 3 attempts) -> MODERATE, MEDIUM confidence
    t_sched = next(t for t in topics if t["topic_name"] == "Process Scheduling")
    assert t_sched["classification"] == "MODERATE"
    assert t_sched["confidence"] == "MEDIUM"

# 6. Test Low Sample-Size Heuristic Confidence Rating
def test_low_sample_size_rating(db_session):
    # Only 1 attempt on topic "Paging"
    attempt = QuizAttemptCreate(
        notebook_id="nb-mary", score=1, total_questions=1,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="A", is_correct=True, topic_name="Paging")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt, "user-mary")

    topics = PersonalizationService.get_topic_performance(db_session, "nb-mary", "user-mary")
    t_paging = next(t for t in topics if t["topic_name"] == "Paging")
    assert t_paging["attempts"] == 1
    assert t_paging["classification"] == "STRONG"
    assert t_paging["confidence"] == "LOW"

# 7. Test PYQ Priority Rankings & Recommendations Sorting
def test_recommendation_ranking_rules(db_session):
    # Setup weak topic which is in PYQ (Virtualization)
    attempt1 = QuizAttemptCreate(
        notebook_id="nb-mary", score=0, total_questions=2,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q1", selected_answer="A", correct_answer="B", is_correct=False, topic_name="Virtualization"),
            QuizAttemptAnswerCreate(question_text="Q2", selected_answer="A", correct_answer="B", is_correct=False, topic_name="Virtualization")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt1, "user-mary")

    # Setup weak topic NOT in PYQ (Process Scheduling)
    attempt2 = QuizAttemptCreate(
        notebook_id="nb-mary", score=0, total_questions=1,
        answers=[
            QuizAttemptAnswerCreate(question_text="Q3", selected_answer="A", correct_answer="B", is_correct=False, topic_name="Process Scheduling")
        ]
    )
    PersonalizationService.record_quiz_attempt(db_session, attempt2, "user-mary")

    recs = PersonalizationService.get_recommendations(db_session, "nb-mary", "user-mary")
    
    # Check that Virtualization is categorized as HIGH_PRIORITY_WEAK and ranked FIRST
    assert len(recs) == 2
    assert recs[0]["category"] == "HIGH_PRIORITY_WEAK"
    assert "Virtualization" in recs[0]["title"]

    assert recs[1]["category"] == "WEAK"
    assert "Process Scheduling" in recs[1]["title"]
