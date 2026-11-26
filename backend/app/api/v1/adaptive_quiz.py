from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.schemas.learning import AdaptiveQuizGenerateRequest
from app.services.adaptive_quiz import AdaptiveQuizService
from app.api.dependencies import get_current_user
from app.core.database import get_db

router = APIRouter()

@router.post("/generate", status_code=status.HTTP_200_OK)
async def generate_adaptive_quiz(
    request: AdaptiveQuizGenerateRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Generates an adaptive quiz (Smart, Focus Topic, or Practice PYQs) using student history.
    """
    try:
        from app.core.languages import validate_language_code
        language = validate_language_code(request.language)

        quiz = await AdaptiveQuizService.generate_adaptive_quiz(
            db=db,
            notebook_id=request.notebook_id,
            mode=request.mode,
            count=request.count,
            requested_diff=request.difficulty,
            topic_name=request.topic_name,
            user_id=current_user["id"],
            language=language
        )
        return quiz
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        print(f"Error generating adaptive quiz: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate adaptive quiz. Error: {sanitize_error_message(e)}"
        )
