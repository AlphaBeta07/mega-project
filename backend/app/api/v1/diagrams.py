from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.schemas.diagram import DiagramGenerateRequest
from app.services.diagram import DiagramGenerationService
from app.api.dependencies import get_current_user
from app.core.database import get_db

router = APIRouter()

@router.post("/generate", status_code=status.HTTP_200_OK)
async def generate_diagram(
    request: DiagramGenerateRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Generates a source-grounded flowchart or concept map diagram for study reference.
    """
    try:
        from app.core.languages import validate_language_code
        language = validate_language_code(request.language)

        diagram = await DiagramGenerationService.generate_diagram(
            db=db,
            notebook_id=request.notebook_id,
            source_id=request.source_id,
            diagram_type=request.diagram_type,
            topic=request.topic,
            user_id=current_user["id"],
            language=language
        )
        return diagram
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        print(f"Error generating diagram: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate diagram structure. Error: {sanitize_error_message(e)}"
        )
