import pytest
import os
import io
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.database import Base
from app.models.user import User
from app.models.notebook import Notebook
from app.models.source import Source
from app.models.note import Note
from app.models.learning import QuizAttempt, QuizAttemptAnswer
from app.models.pyq import PYQ
from app.services.export import ExportService

DATABASE_URL = "sqlite:///./test_exports.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(scope="function")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        # Seed users
        u1 = User(id="user-ada", email="ada@exports.edu", hashed_password="pw1")
        u2 = User(id="user-bob", email="bob@exports.edu", hashed_password="pw2")
        db.add_all([u1, u2])
        db.commit()

        # Seed notebooks
        n1 = Notebook(id="nb-ada", user_id="user-ada", title="Ada Notebook")
        n2 = Notebook(id="nb-bob", user_id="user-bob", title="Bob Notebook")
        db.add_all([n1, n2])
        db.commit()

        # Seed notes
        note = Note(
            id="note-1",
            notebook_id="nb-ada",
            title="Cloud Virtualization",
            status="READY",
            language_code="en",
            structured_content={
                "summary": "This is a summary of virtualization.",
                "topics": [
                    {
                        "title": "Hypervisors",
                        "explanation": "Type 1 and Type 2 running operations.",
                        "important_points": ["Point A", "Point B"],
                        "examples": ["ESXi", "VirtualBox"]
                    }
                ],
                "key_terms": ["Hypervisor", "VMM"],
                "important_concepts": ["Hardware virtualization"],
                "exam_points": ["Target A"],
                "quick_revision": ["Summary bullet"]
            }
        )
        db.add(note)
        db.commit()

        # Seed quiz attempt
        attempt = QuizAttempt(
            id="attempt-1",
            user_id="user-ada",
            notebook_id="nb-ada",
            score=2,
            total_questions=2,
            percentage=100.0,
            quiz_mode="ADAPTIVE",
            difficulty="Medium"
        )
        db.add(attempt)
        db.commit()

        ans1 = QuizAttemptAnswer(
            id="ans-1",
            attempt_id="attempt-1",
            question_text="What is virtualization?",
            selected_answer="Splitting physical resources",
            correct_answer="Splitting physical resources",
            is_correct=True,
            topic_name="Virtualization"
        )
        ans2 = QuizAttemptAnswer(
            id="ans-2",
            attempt_id="attempt-1",
            question_text="What is a hypervisor?",
            selected_answer="A VMM manager",
            correct_answer="A VMM manager",
            is_correct=True,
            topic_name="Virtualization"
        )
        db.add_all([ans1, ans2])
        db.commit()

        # Seed PYQ
        pyq = PYQ(
            id="pyq-1",
            notebook_id="nb-ada",
            title="OS Exam 2024",
            year=2024,
            subject="Operating Systems",
            status="READY"
        )
        db.add(pyq)
        db.commit()

        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        if os.path.exists("./test_exports.db"):
            os.remove("./test_exports.db")


# 1. PDF generation test
def test_pdf_generation_format():
    data = {"summary": "Brief summary", "topics": []}
    pdf_stream = ExportService._build_notes_pdf("Test Title", data)
    pdf_bytes = pdf_stream.read()
    
    assert len(pdf_bytes) > 0
    # PDF files must start with the standard PDF header bytes
    assert pdf_bytes.startswith(b"%PDF-")


# 2. Markdown generation test
def test_markdown_generation_format():
    data = {
        "summary": "Brief summary",
        "topics": [{"title": "Subtopic", "explanation": "Brief description"}],
        "key_terms": ["Term A"]
    }
    md_stream = ExportService._build_notes_markdown("Test Title", data)
    md_text = md_stream.read().decode("utf-8")
    
    assert "# Test Title" in md_text
    assert "## Summary" in md_text
    assert "Brief summary" in md_text
    assert "### Subtopic" in md_text
    assert "- Term A" in md_text


# 3. TXT generation test
def test_txt_generation_format():
    data = {
        "summary": "Brief summary",
        "key_terms": ["Term A"]
    }
    txt_stream = ExportService._build_notes_text("Test Title", data)
    txt_text = txt_stream.read().decode("utf-8")
    
    assert "TEST TITLE" in txt_text
    assert "SUMMARY" in txt_text
    assert "Brief summary" in txt_text
    assert "* Term A" in txt_text


# 4. Unicode English output in PDF
def test_unicode_english_pdf():
    data = {"summary": "Normal English sentence."}
    pdf_stream = ExportService._build_notes_pdf("English Title", data)
    pdf_bytes = pdf_stream.read()
    assert pdf_bytes.startswith(b"%PDF-")


# 5. Unicode Hindi output in PDF
def test_unicode_hindi_pdf():
    data = {"summary": "यह एक हिंदी सारांश है।"}
    pdf_stream = ExportService._build_notes_pdf("हिंदी शीर्षक", data)
    pdf_bytes = pdf_stream.read()
    assert pdf_bytes.startswith(b"%PDF-")


# 6. Unicode Marathi output in PDF
def test_unicode_marathi_pdf():
    data = {"summary": "हा एक मराठी सारांश आहे."}
    pdf_stream = ExportService._build_notes_pdf("मराठी शीर्षक", data)
    pdf_bytes = pdf_stream.read()
    assert pdf_bytes.startswith(b"%PDF-")


# 7. Notes export test
def test_notes_export(db_session):
    # PDF Note export
    pdf_stream = ExportService.export_notes(db_session, "note-1", "PDF", "user-ada")
    assert pdf_stream.read().startswith(b"%PDF-")

    # MD Note export
    md_stream = ExportService.export_notes(db_session, "note-1", "MD", "user-ada")
    assert b"# Cloud Virtualization" in md_stream.read()

    # TXT Note export
    txt_stream = ExportService.export_notes(db_session, "note-1", "TXT", "user-ada")
    assert b"CLOUD VIRTUALIZATION" in txt_stream.read()


# 8. Study guide export test
def test_study_guide_export(db_session):
    guide_content = {
        "suggested_study_order": ["Topic A", "Topic B"],
        "topics": [
            {
                "topic_name": "Topic A",
                "importance_level": "HIGH",
                "core_concepts": ["Concept X"],
                "revision_points": ["Point Y"]
            }
        ]
    }
    pdf_stream = ExportService.export_study_guide(db_session, "user-ada", guide_content)
    assert pdf_stream.read().startswith(b"%PDF-")


# 9. Quiz export test
def test_quiz_export(db_session):
    quiz_content = {
        "title": "Practice Quiz A",
        "questions": [
            {
                "question": "What is A?",
                "options": ["A", "B", "C"],
                "correct_answer": "A",
                "explanation": "Exp A",
                "citation": "Source A"
            }
        ]
    }
    # Test practice paper export (answers excluded)
    pdf_stream = ExportService.export_quiz(db_session, None, False, "user-ada", quiz_content)
    assert pdf_stream.read().startswith(b"%PDF-")


# 10. Quiz answer key export test
def test_quiz_answer_key_export(db_session):
    quiz_content = {
        "title": "Practice Quiz A",
        "questions": [
            {
                "question": "What is A?",
                "options": ["A", "B", "C"],
                "correct_answer": "A",
                "explanation": "Exp A",
                "citation": "Source A"
            }
        ]
    }
    # Test answer key export (answers included)
    pdf_stream = ExportService.export_quiz(db_session, None, True, "user-ada", quiz_content)
    assert pdf_stream.read().startswith(b"%PDF-")


# 11. Flashcard export test
def test_flashcard_export(db_session):
    cards_content = {
        "cards": [
            {"front": "Q1", "back": "A1", "citation": "S1"}
        ]
    }
    pdf_stream = ExportService.export_flashcards(db_session, "user-ada", cards_content)
    assert pdf_stream.read().startswith(b"%PDF-")


# 12. Quiz result export test
def test_quiz_result_export(db_session):
    pdf_stream = ExportService.export_quiz_result(db_session, "attempt-1", "user-ada")
    assert pdf_stream.read().startswith(b"%PDF-")


# 13. PYQ export test
def test_pyq_export(db_session):
    pdf_stream = ExportService.export_pyq_analysis(db_session, "pyq-1", "user-ada")
    assert pdf_stream.read().startswith(b"%PDF-")


# 14. Diagram export test
def test_diagram_export(db_session):
    diagram_content = {
        "title": "Topic Map",
        "diagram_type": "FLOWCHART",
        "nodes": [
            {"id": "n1", "label": "Start", "type": "concept", "description": "Start Node"}
        ],
        "edges": []
    }
    pdf_stream = ExportService.export_diagram(db_session, "user-ada", diagram_content)
    assert pdf_stream.read().startswith(b"%PDF-")


# 15. Filename sanitization test
def test_filename_sanitization():
    assert ExportService.sanitize_filename("Cloud Virtualization ../..", "pdf") == "StudySnap_Cloud_Virtualization_.pdf"
    assert ExportService.sanitize_filename("a/b\\c:d?e*f\"g<h>i|j", "txt") == "StudySnap_abcdefghij.txt"
    assert ExportService.sanitize_filename("A" * 100, "md") == "StudySnap_" + ("A" * 50) + ".md"


# 16. Path traversal protection test
def test_path_traversal_protection():
    dirty = "notes/../../hacked_file"
    clean = ExportService.sanitize_filename(dirty, "pdf")
    assert "../" not in clean
    assert ".." not in clean


# 17. User ownership checks
def test_user_ownership_note_rejection(db_session):
    # Bob trying to export Ada's note-1 must raise HTTPException
    with pytest.raises(HTTPException) as exc_info:
        ExportService.export_notes(db_session, "note-1", "PDF", "user-bob")
    assert exc_info.value.status_code == 404


# 18. Notebook ownership boundary checks
def test_notebook_ownership_boundary(db_session):
    # Bob trying to export Ada's attempt-1 must raise HTTPException
    with pytest.raises(HTTPException) as exc_info:
        ExportService.export_quiz_result(db_session, "attempt-1", "user-bob")
    assert exc_info.value.status_code == 404


# 19. Unsupported format test
def test_unsupported_format_note(db_session):
    with pytest.raises(HTTPException) as exc_info:
        ExportService.export_notes(db_session, "note-1", "PNG", "user-ada")
    assert exc_info.value.status_code == 400


# 20. Missing resource test
def test_missing_resource_note(db_session):
    with pytest.raises(HTTPException) as exc_info:
        ExportService.export_notes(db_session, None, "PDF", "user-ada")
    assert exc_info.value.status_code == 400


# 21. Empty content test
def test_empty_content_guide(db_session):
    with pytest.raises(HTTPException) as exc_info:
        ExportService.export_study_guide(db_session, "user-ada", None)
    assert exc_info.value.status_code == 400
