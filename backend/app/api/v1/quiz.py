from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.schemas.learning import QuizAttemptCreate, QuizAttemptOut
from app.services.personalization import PersonalizationService
from app.api.dependencies import get_current_user
from app.core.database import get_db

router = APIRouter()

@router.post("/attempts", response_model=QuizAttemptOut, status_code=status.HTTP_201_CREATED)
def record_quiz_attempt(
    request: QuizAttemptCreate,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Saves a completed quiz attempt with individual answer logs.
    """
    try:
        attempt = PersonalizationService.record_quiz_attempt(
            db=db,
            attempt_data=request,
            user_id=current_user["id"]
        )
        return attempt
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        print(f"Error recording quiz attempt: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to record quiz attempt stats. Error: {sanitize_error_message(e)}"
        )
