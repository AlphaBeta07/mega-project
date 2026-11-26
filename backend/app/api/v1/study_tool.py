from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.schemas.study_tool import StudyToolRequest
from app.services.study_tool import StudyToolsService
from app.api.dependencies import get_current_user
from app.core.database import get_db

router = APIRouter()

@router.post("/generate", status_code=status.HTTP_200_OK)
async def generate_study_tool(
    request: StudyToolRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Unified entry point executing source-grounded summaries, simplifications,
    quizzes, flashcards, guides, and priority questions.
    """
    # 1. Enforce validation of tool name parameter
    supported_tools = {
        "summarize",
        "explain_simply",
        "explain_with_example",
        "quiz",
        "flashcards",
        "exam_answer",
        "study_guide",
        "important_questions",
        "audio_overview",
        "slide_deck",
        "video_overview",
        "mind_map",
        "reports",
        "infographic",
        "data_table"
    }
    if request.tool not in supported_tools:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Study tool '{request.tool}' is not supported. Choose from: {', '.join(supported_tools)}"
        )

    try:
        from app.core.languages import validate_language_code
        language = validate_language_code(request.language)

        # 2. Dispatch calls to StudyToolsService
        result = await StudyToolsService.generate_tool_content(
            db=db,
            notebook_id=request.notebook_id,
            source_id=request.source_id,
            lecture_id=request.lecture_id,
            session_id=request.session_id,
            tool=request.tool,
            parameters=request.parameters,
            user_id=current_user["id"],
            language=language
        )
        return result
    except HTTPException as http_exc:
        # Re-raise managed Http exceptions
        raise http_exc
    except Exception as e:
        from app.core.security import sanitize_error_message
        print(f"Error executing study tool {request.tool}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate study content. Error details: {sanitize_error_message(e)}"
        )
