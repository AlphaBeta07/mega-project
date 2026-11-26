import os
import uuid
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List

from app.schemas.lecture import LectureOut, TranscriptOut
from app.services.lecture import LectureService, transcribe_lecture_in_background
from app.services.notebook import NotebookService
from app.services.storage import LocalStorageProvider
from app.models.lecture import Lecture, Transcript
from app.models.source import Source
from app.api.dependencies import get_current_user
from app.core.database import get_db, SessionLocal
from app.core.config import settings

router = APIRouter()
storage_provider = LocalStorageProvider()

@router.post("/upload", response_model=LectureOut, status_code=status.HTTP_201_CREATED)
async def upload_lecture(
    background_tasks: BackgroundTasks,
    notebook_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Upload a lecture audio file (MP3, WAV, M4A, WEBM) and trigger background transcribing.
    """
    # 1. Enforce notebook user ownership
    NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=current_user["id"])

    # 2. Validate extensions
    filename = file.filename or "lecture.mp3"
    _, ext = os.path.splitext(filename.lower())
    if ext not in settings.AUDIO_SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Audio format {ext} not supported. Allowed formats: {', '.join(settings.AUDIO_SUPPORTED_FORMATS)}"
        )

    # 3. Validate MIME type
    valid_mimes = {"audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/m4a", "audio/x-m4a", "audio/webm", "application/octet-stream"}
    if file.content_type not in valid_mimes:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"MIME type {file.content_type} is not a valid audio content type."
        )

    # 4. Validate file size and check empty files
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)
    
    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty."
        )
        
    limit_bytes = settings.AUDIO_MAX_SIZE_MB * 1024 * 1024
    if file_size > limit_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio file size exceeds the configured {settings.AUDIO_MAX_SIZE_MB}MB limit."
        )

    # 5. Read content and write to storage
    contents = await file.read()
    saved_path = storage_provider.save_file(contents, filename)

    # 6. Create Source model for raw audio tracking
    audio_source = Source(
        notebook_id=notebook_id,
        name=filename,
        source_type="AUDIO",
        status="READY",
        file_path=saved_path,
        metadata_json={"size_bytes": file_size}
    )
    db.add(audio_source)
    db.commit()
    db.refresh(audio_source)

    # 7. Create Lecture tracking record
    lecture = Lecture(
        notebook_id=notebook_id,
        title=filename,
        audio_source_id=audio_source.id,
        status="PROCESSING"
    )
    db.add(lecture)
    db.commit()
    db.refresh(lecture)

    # 8. Start background speech-to-text task
    background_tasks.add_task(
        transcribe_lecture_in_background,
        lecture.id,
        saved_path,
        SessionLocal
    )

    return lecture


@router.get("/notebook/{notebook_id}", response_model=List[LectureOut])
async def list_lectures(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    List all lectures associated with a notebook workspace.
    """
    return LectureService.list_notebook_lectures(db, notebook_id=notebook_id, user_id=current_user["id"])


@router.get("/{id}", response_model=LectureOut)
async def get_lecture(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieve details of a specific lecture.
    """
    return LectureService.get_lecture_by_id(db, lecture_id=id, user_id=current_user["id"])


@router.get("/{id}/transcript", response_model=TranscriptOut)
async def get_lecture_transcript(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Fetch the transcript and segment timestamps for a lecture.
    """
    # 1. Enforce ownership checks
    LectureService.get_lecture_by_id(db, lecture_id=id, user_id=current_user["id"])

    # 2. Query transcript
    transcript = db.query(Transcript).filter(Transcript.lecture_id == id).first()
    if not transcript:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Transcript not yet generated or processing failed."
        )
    return transcript


@router.delete("/{id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_lecture(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Delete a lecture and drop physical files and RAG source documents.
    """
    lecture = LectureService.get_lecture_by_id(db, lecture_id=id, user_id=current_user["id"])

    # 1. Remove physical audio file
    audio_source = db.query(Source).filter(Source.id == lecture.audio_source_id).first()
    if audio_source and audio_source.file_path:
        storage_provider.delete_file(audio_source.file_path)

    # 2. Remove transcript Source and chunks (if transcription finished)
    transcript = db.query(Transcript).filter(Transcript.lecture_id == id).first()
    if transcript:
        transcript_source = db.query(Source).filter(Source.id == transcript.source_id).first()
        if transcript_source:
            # Delete transcript source triggers SQLAlchemy cascades to drop all database chunks too!
            db.delete(transcript_source)

    # 3. Delete the lecture row (cascades and drops transcript model too!)
    db.delete(lecture)
    db.commit()
    return
