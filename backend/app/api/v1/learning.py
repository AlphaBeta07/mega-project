from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List
from app.schemas.learning import (
    LearningOverviewOut,
    TopicPerformanceOut,
    RecommendationOut,
    TopicDetailPerformanceOut,
    RevisionPriorityOut
)
from app.services.personalization import PersonalizationService
from app.api.dependencies import get_current_user
from app.core.database import get_db

router = APIRouter()

@router.get("/notebooks/{notebook_id}/learning-overview", response_model=LearningOverviewOut)
def get_learning_overview(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Returns general stats counts of student quiz performance.
    """
    try:
        overview = PersonalizationService.get_learning_overview(
            db=db,
            notebook_id=notebook_id,
            user_id=current_user["id"]
        )
        return overview
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load learning overview. Error: {sanitize_error_message(e)}"
        )


@router.get("/notebooks/{notebook_id}/topic-performance", response_model=List[TopicPerformanceOut])
def get_topic_performance(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Returns topic metrics classifications (strong, moderate, weak).
    """
    try:
        performance = PersonalizationService.get_topic_performance(
            db=db,
            notebook_id=notebook_id,
            user_id=current_user["id"]
        )
        return performance
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load topic performance. Error: {sanitize_error_message(e)}"
        )


@router.get("/notebooks/{notebook_id}/recommendations", response_model=List[RecommendationOut])
def get_recommendations(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Returns sorted, actionable learning steps prioritized by PYQ importance.
    """
    try:
        recs = PersonalizationService.get_recommendations(
            db=db,
            notebook_id=notebook_id,
            user_id=current_user["id"]
        )
        return recs
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load study recommendations. Error: {sanitize_error_message(e)}"
        )


@router.get("/notebooks/{notebook_id}/topics/{topic_name}/performance", response_model=TopicDetailPerformanceOut)
def get_topic_detail_performance(
    notebook_id: str,
    topic_name: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Returns detail topic analytics page metrics, years asked, and references.
    """
    try:
        detail = PersonalizationService.get_topic_detail_performance(
            db=db,
            notebook_id=notebook_id,
            topic_name=topic_name,
            user_id=current_user["id"]
        )
        return detail
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load topic details. Error: {sanitize_error_message(e)}"
        )


@router.get("/notebooks/{notebook_id}/revision-priorities", response_model=List[RevisionPriorityOut])
def get_revision_priorities(
    notebook_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Returns prioritized list of topics sorted by deterministic revision scores.
    """
    try:
        priorities = PersonalizationService.get_revision_priorities(
            db=db,
            notebook_id=notebook_id,
            user_id=current_user["id"]
        )
        return priorities
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load revision priorities. Error: {sanitize_error_message(e)}"
        )
