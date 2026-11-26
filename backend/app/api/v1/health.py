from fastapi import APIRouter
from app.core.config import settings

router = APIRouter()

def get_llm_health_details():
    from app.services.ai_provider import GeminiLLMProvider, LMStudioLLMProvider, MockLLMProvider
    provider_name = settings.LLM_PROVIDER.lower() if settings.LLM_PROVIDER else "gemini"
    
    if provider_name == "gemini":
        if settings.LLM_API_KEY:
            info = GeminiLLMProvider.check_health()
            return {"provider": "Gemini", "model": info.get("model", "Unknown"), "status": info.get("status", "Disconnected")}
        else:
            info = MockLLMProvider.check_health()
            return {"provider": "Mock Gemini (Key Missing)", "model": info.get("model", "None"), "status": "Connected"}
    elif provider_name == "lmstudio":
        info = LMStudioLLMProvider.check_health()
        return {"provider": "LM Studio", "model": info.get("model", "None"), "status": info.get("status", "Disconnected")}
    else:
        return {"provider": "Unknown", "model": "None", "status": "Disconnected"}

@router.get("/health", tags=["Health"])
async def health_check():
    """
    Verify application health status.
    """
    return {
        "status": "ok",
        "service": "studysnap-backend",
        "version": "0.1.0",
        "llm_provider": get_llm_health_details()
    }

@router.get("/connection-check", tags=["Health"])
async def connection_check():
    """
    Handshake endpoint for frontend verification.
    """
    llm_info = get_llm_health_details()
    return {
        "success": True,
        "message": "StudySnap AI Backend handshake successful. Connection established!",
        "ai_engine": f"{llm_info['provider']} ({llm_info['model']}) - {llm_info['status']}"
    }
