from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.schemas.export import ExportRequest
from app.services.export import ExportService
from app.api.dependencies import get_current_user
from app.core.database import get_db

router = APIRouter()

@router.post("/generate")
async def generate_export(
    request: ExportRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    valid_types = {"NOTE", "STUDY_GUIDE", "QUIZ", "QUIZ_RESULT", "FLASHCARDS", "PYQ_ANALYSIS", "DIAGRAM"}
    if request.export_type.upper() not in valid_types:
        raise HTTPException(status_code=400, detail=f"Export type {request.export_type} not supported.")
        
    valid_formats = {"PDF", "MD", "TXT"}
    if request.format.upper() not in valid_formats:
        raise HTTPException(status_code=400, detail=f"Export format {request.format} not supported.")

    user_id = current_user["id"]
    
    try:
        if request.export_type.upper() == "NOTE":
            file_stream = ExportService.export_notes(
                db=db,
                note_id=request.resource_id,
                format_type=request.format,
                user_id=user_id,
                content_json=request.content_json
            )
            media_type = "application/pdf" if request.format.upper() == "PDF" else ("text/markdown" if request.format.upper() == "MD" else "text/plain")
            ext = request.format.lower()
            filename = ExportService.sanitize_filename("Notes", ext)
            
        elif request.export_type.upper() == "STUDY_GUIDE":
            if request.format.upper() != "PDF":
                raise HTTPException(status_code=400, detail="Study guide only supports PDF format.")
            file_stream = ExportService.export_study_guide(
                db=db,
                user_id=user_id,
                content_json=request.content_json
            )
            media_type = "application/pdf"
            filename = ExportService.sanitize_filename("Study_Guide", "pdf")
            
        elif request.export_type.upper() == "QUIZ":
            if request.format.upper() != "PDF":
                raise HTTPException(status_code=400, detail="Quizzes only support PDF format.")
            file_stream = ExportService.export_quiz(
                db=db,
                resource_id=request.resource_id,
                include_answers=request.include_answers,
                user_id=user_id,
                content_json=request.content_json
            )
            media_type = "application/pdf"
            suffix = "Answer_Key" if request.include_answers else "Practice_Paper"
            filename = ExportService.sanitize_filename(f"Quiz_{suffix}", "pdf")
            
        elif request.export_type.upper() == "FLASHCARDS":
            if request.format.upper() != "PDF":
                raise HTTPException(status_code=400, detail="Flashcards only support PDF format.")
            file_stream = ExportService.export_flashcards(
                db=db,
                user_id=user_id,
                content_json=request.content_json
            )
            media_type = "application/pdf"
            filename = ExportService.sanitize_filename("Flashcards", "pdf")
            
        elif request.export_type.upper() == "QUIZ_RESULT":
            if request.format.upper() != "PDF":
                raise HTTPException(status_code=400, detail="Quiz results only support PDF format.")
            if not request.resource_id:
                raise HTTPException(status_code=400, detail="Missing resource_id parameter for Quiz Results.")
            file_stream = ExportService.export_quiz_result(
                db=db,
                resource_id=request.resource_id,
                user_id=user_id
            )
            media_type = "application/pdf"
            filename = ExportService.sanitize_filename("Quiz_Result", "pdf")
            
        elif request.export_type.upper() == "PYQ_ANALYSIS":
            if request.format.upper() != "PDF":
                raise HTTPException(status_code=400, detail="PYQ analysis only supports PDF format.")
            if not request.resource_id:
                raise HTTPException(status_code=400, detail="Missing resource_id parameter for PYQ Analysis.")
            file_stream = ExportService.export_pyq_analysis(
                db=db,
                resource_id=request.resource_id,
                user_id=user_id
            )
            media_type = "application/pdf"
            filename = ExportService.sanitize_filename("PYQ_Analysis", "pdf")
            
        elif request.export_type.upper() == "DIAGRAM":
            if request.format.upper() != "PDF":
                raise HTTPException(status_code=400, detail="Diagram outlines only support PDF format.")
            file_stream = ExportService.export_diagram(
                db=db,
                user_id=user_id,
                content_json=request.content_json
            )
            media_type = "application/pdf"
            filename = ExportService.sanitize_filename("Diagram_Outline", "pdf")
            
        else:
            raise HTTPException(status_code=400, detail="Unhandled export action.")
            
    except HTTPException as he:
        raise he
    except Exception as e:
        from app.core.security import sanitize_error_message
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while compiling your export document: {sanitize_error_message(e)}"
        )

    return StreamingResponse(
        file_stream,
        media_type=media_type,
        headers={
            "Content-Disposition": f"attachment; filename={filename}",
            "Access-Control-Expose-Headers": "Content-Disposition"
        }
    )
