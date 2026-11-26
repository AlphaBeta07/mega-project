import os
from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List

from app.schemas.note import NoteOut
from app.services.note_generation import NoteGenerationService, generate_notes_in_background
from app.services.lecture import LectureService
from app.services.notebook import NotebookService
from app.models.lecture import Lecture, Transcript
from app.models.note import Note
from app.models.source import Source
from app.api.dependencies import get_current_user
from app.core.database import get_db, SessionLocal

router = APIRouter()

@router.post("/lecture/{lecture_id}/generate", response_model=NoteOut, status_code=status.HTTP_201_CREATED)
async def generate_smart_notes(
    lecture_id: str,
    background_tasks: BackgroundTasks,
    language: str = "en",
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Generate structured, exam-oriented study notes from a lecture transcript.
    Wipes previous notes (and their vector chunk indexes) if running regeneration.
    """
    from app.core.languages import validate_language_code
    language = validate_language_code(language)

    # 1. Enforce ownership and verify lecture exists
    lecture = LectureService.get_lecture_by_id(db, lecture_id=lecture_id, user_id=current_user["id"])

    # 2. Verify transcript is ready
    transcript = db.query(Transcript).filter(Transcript.lecture_id == lecture_id).first()
    if not transcript:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot generate notes because transcript has not been created or audio transcribing failed."
        )

    # 3. Clean up existing note version for this lecture & language to enforce single version per language
    existing_note = db.query(Note).filter(Note.lecture_id == lecture_id, Note.language_code == language).first()
    if existing_note:
        # Wipe old Source note document (cascades and deletes vector chunks from database)
        if existing_note.source_id:
            old_src = db.query(Source).filter(Source.id == existing_note.source_id).first()
            if old_src:
                db.delete(old_src)
        db.delete(existing_note)
        db.commit()

    title_suffix = ""
    if language == "hi":
        title_suffix = " (हिन्दी)"
    elif language == "mr":
        title_suffix = " (मराठी)"

    # 4. Create new Note record in PENDING status
    new_note = Note(
        notebook_id=lecture.notebook_id,
        lecture_id=lecture_id,
        title=f"Smart Notes{title_suffix} - {lecture.title}",
        language_code=language,
        structured_content={
            "title": f"Notes{title_suffix} - {lecture.title}",
            "summary": "Generating...",
            "topics": [],
            "key_terms": [],
            "important_concepts": [],
            "exam_points": [],
            "quick_revision": []
        },
        status="PENDING"
    )
    db.add(new_note)
    db.commit()
    db.refresh(new_note)

    # 5. Add background notes compiler worker task
    background_tasks.add_task(
        generate_notes_in_background,
        new_note.id,
        transcript.id,
        SessionLocal
    )

    return new_note


@router.get("/lecture/{lecture_id}", response_model=NoteOut)
async def get_lecture_notes(
    lecture_id: str,
    language: str = "en",
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Fetch study notes associated with a specific lecture.
    """
    from app.core.languages import validate_language_code
    language = validate_language_code(language)

    # Verify ownership
    LectureService.get_lecture_by_id(db, lecture_id=lecture_id, user_id=current_user["id"])

    note = db.query(Note).filter(Note.lecture_id == lecture_id, Note.language_code == language).first()
    if not note:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No study notes generated for this lecture yet."
        )
    return note


@router.get("/{id}", response_model=NoteOut)
async def get_note(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieve details of a specific generated note.
    """
    return NoteGenerationService.get_note_by_id(db, note_id=id, user_id=current_user["id"])


@router.delete("/{id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_note(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Delete study notes and drop associated markdown RAG database vector chunks.
    """
    note = NoteGenerationService.get_note_by_id(db, note_id=id, user_id=current_user["id"])

    # Delete Source representation (cascades and deletes db vector chunks!)
    if note.source_id:
        src = db.query(Source).filter(Source.id == note.source_id).first()
        if src:
            db.delete(src)

    db.delete(note)
    db.commit()
    return
