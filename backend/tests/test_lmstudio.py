import pytest
from unittest.mock import patch, MagicMock
import httpx
from app.core.config import settings
from app.services.ai_provider import LMStudioLLMProvider, LLMProviderFactory, GeminiLLMProvider

# 1. Test Factory provider swapping
def test_provider_factory_selection():
    with patch.object(settings, "LLM_PROVIDER", "gemini"):
        with patch.object(settings, "LLM_API_KEY", "dummy-key"):
            provider = LLMProviderFactory.get_provider()
            assert isinstance(provider, GeminiLLMProvider)

    with patch.object(settings, "LLM_PROVIDER", "lmstudio"):
        with patch.object(LMStudioLLMProvider, "check_health", return_value={"status": "Connected"}):
            provider = LLMProviderFactory.get_provider()
            assert isinstance(provider, LMStudioLLMProvider)

    with patch.object(settings, "LLM_PROVIDER", "invalid-provider"):
        with pytest.raises(ValueError) as exc:
            LLMProviderFactory.get_provider()
        assert "Unsupported LLM provider" in str(exc.value)

# 2. Test LMStudio Provider text generation mapping
@pytest.mark.asyncio
async def test_lmstudio_generate_response():
    provider = LMStudioLLMProvider(base_url="http://localhost:1234/v1", model="qwen3")
    
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "This is a local response from Qwen."
                }
            }
        ]
    }
    
    # Mock httpx AsyncClient post call
    with patch("httpx.AsyncClient.post", return_value=mock_response) as mock_post:
        response = await provider.generate_response(prompt="Hello", system_instruction="Be helpful")
        assert response == "This is a local response from Qwen."
        
        # Verify OpenAI-compatible payload matches Qwen specifications
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        assert args[0] == "http://localhost:1234/v1/chat/completions"
        assert kwargs["json"]["model"] == "qwen3"
        assert kwargs["json"]["messages"][0] == {"role": "system", "content": "Be helpful"}
        assert kwargs["json"]["messages"][1] == {"role": "user", "content": "Hello"}

# 3. Test LMStudio connection check health hooks
def test_lmstudio_health_check_connected():
    mock_models_response = MagicMock()
    mock_models_response.status_code = 200
    mock_models_response.json.return_value = {
        "data": [
            {"id": "qwen3-8b-q4_k_m"},
            {"id": "some-other-model"}
        ]
    }
    
    with patch("httpx.Client.get", return_value=mock_models_response):
        with patch.object(settings, "LM_STUDIO_MODEL", "qwen3-8b-q4_k_m"):
            health = LMStudioLLMProvider.check_health()
            assert health["status"] == "Connected"
            assert health["model"] == "qwen3-8b-q4_k_m"

def test_lmstudio_health_check_disconnected():
    # Simulate connection error (exception raised by httpx)
    with patch("httpx.Client.get", side_effect=httpx.ConnectError("Connection refused")):
        health = LMStudioLLMProvider.check_health()
        assert health["status"] == "Disconnected"
        assert health["model"] == "None"
