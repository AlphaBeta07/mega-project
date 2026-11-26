import os
import re
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List

from app.schemas.pyq import PYQOut, QuestionOut, PYQAnalysisOut
from app.services.pyq import PYQService, process_pyq_in_background
from app.services.notebook import NotebookService
from app.services.storage import LocalStorageProvider
from app.models.pyq import PYQ, Question
from app.models.source import Source
from app.api.dependencies import get_current_user
from app.core.database import get_db, SessionLocal
from app.core.config import settings

router = APIRouter()
storage_provider = LocalStorageProvider()

@router.post("/upload", response_model=PYQOut, status_code=status.HTTP_201_CREATED)
async def upload_pyq(
    background_tasks: BackgroundTasks,
    notebook_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Upload a Previous Year Question (PYQ) paper (PDF/DOCX) and start questions extraction.
    """
    # 1. Verify user owns notebook
    NotebookService.get_notebook_by_id(db, notebook_id=notebook_id, user_id=current_user["id"])

    # 2. Validate file extension
    filename = file.filename or "pyq.pdf"
    _, ext = os.path.splitext(filename.lower())
    valid_extensions = {".pdf", ".docx"}
    if ext not in valid_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File extension {ext} not supported. Only PDF and DOCX question papers are allowed."
        )

    # 3. Validate MIME type
    valid_mimes = {"application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/octet-stream"}
    if file.content_type not in valid_mimes:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Content-Type {file.content_type} is not valid."
        )

    # 4. Check size limit (10MB is standard)
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File is empty."
        )
    if file_size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Question paper size exceeds maximum {settings.MAX_FILE_SIZE_MB}MB limit."
        )

    # 5. Extract year from filename (e.g. 2024 operating systems.pdf -> 2024)
    year_match = re.search(r'\b(20\d{2})\b', filename)
    detected_year = int(year_match.group(1)) if year_match else datetime.utcnow().year

    # 6. Read content and write to storage
    contents = await file.read()
    saved_path = storage_provider.save_file(contents, filename)

    # 7. Create standard Source record representing physical file
    pyq_source = Source(
        notebook_id=notebook_id,
        name=filename,
        source_type="PYQ",
        status="READY",
        file_path=saved_path,
        metadata_json={"size_bytes": file_size, "year": detected_year}
    )
    db.add(pyq_source)
    db.commit()
    db.refresh(pyq_source)

    # 8. Create PYQ metadata record in UPLOADING status
    pyq = PYQ(
        notebook_id=notebook_id,
        source_id=pyq_source.id,
        title=filename,
        year=detected_year,
        subject=filename.split(".")[0],
        status="PROCESSING"
    )
    db.add(pyq)
    db.commit()
    db.refresh(pyq)

    # 9. Trigger background questions extractions and topic mappings
    background_tasks.add_task(
        process_pyq_in_background,
        pyq.id,
        saved_path,
        filename,
        SessionLocal
    )

    return pyq


@router.get("/notebook/{notebook_id}", response_model=List[PYQOut])
async def list_pyqs(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    List all uploaded PYQ papers inside a notebook workspace.
    """
    return PYQService.list_notebook_pyqs(db, notebook_id=notebook_id, user_id=current_user["id"])


@router.get("/{id}", response_model=PYQOut)
async def get_pyq(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieve details of a specific PYQ paper.
    """
    return PYQService.get_pyq_by_id(db, pyq_id=id, user_id=current_user["id"])


@router.get("/{id}/questions", response_model=List[QuestionOut])
async def get_pyq_questions(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    List all questions extracted from a PYQ paper.
    """
    # Enforce notebook ownership check
    PYQService.get_pyq_by_id(db, pyq_id=id, user_id=current_user["id"])
    
    questions = db.query(Question).filter(Question.pyq_id == id).all()
    return questions


@router.get("/{id}/analysis", response_model=PYQAnalysisOut)
async def get_pyq_analysis(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieve aggregated dashboard analysis metrics for a PYQ paper (important topics, repeats).
    """
    return PYQService.analyze_pyq(db, pyq_id=id, user_id=current_user["id"])


@router.delete("/{id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_pyq(
    id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Delete a PYQ, purge physical files, and cascade drop extracted questions and topics.
    """
    pyq = PYQService.get_pyq_by_id(db, pyq_id=id, user_id=current_user["id"])

    # 1. Purge physical file
    pyq_source = db.query(Source).filter(Source.id == pyq.source_id).first()
    if pyq_source and pyq_source.file_path:
        storage_provider.delete_file(pyq_source.file_path)

    # 2. Delete standard Source (cascades and deletes chunks)
    if pyq_source:
        db.delete(pyq_source)

    # 3. Delete PYQ (cascades and drops Question, QuestionSimilarity rows!)
    db.delete(pyq)
    db.commit()
    return
