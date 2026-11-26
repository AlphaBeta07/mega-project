import httpx
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from app.core.config import settings

class LLMProvider(ABC):
    """
    Abstract interface for LLM operations.
    Enables swapping out API providers (e.g. Gemini, OpenAI, Claude) without modifying business logic.
    """
    @abstractmethod
    async def generate_response(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """
        Generate a text response for the given prompt.
        """
        pass

    @abstractmethod
    async def generate_response_stream(self, prompt: str, system_instruction: Optional[str] = None):
        """
        Generate a streamed text response (yields chunks of text).
        """
        pass


class GeminiLLMProvider(LLMProvider):
    """
    Hosted Google Gemini API Client Provider using gemini-1.5-flash.
    """
    def __init__(self, api_key: str, model: str = settings.LLM_MODEL):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    @classmethod
    def check_health(cls) -> Dict[str, Any]:
        """
        Quick check to determine if Gemini is configured.
        """
        if settings.LLM_API_KEY:
            return {"status": "Connected", "model": settings.LLM_MODEL}
        return {"status": "Disconnected", "model": "None"}

    async def generate_response(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ]
        }
        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }
            
        async with httpx.AsyncClient() as client:
            res = await client.post(url, json=payload, timeout=30.0)
            res.raise_for_status()
            data = res.json()
            try:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError) as e:
                raise ValueError(f"Failed to parse candidates from Gemini response: {data}. Error: {e}")

    async def generate_response_stream(self, prompt: str, system_instruction: Optional[str] = None):
        # Fallback to single chunk emission for streaming interfaces
        res = await self.generate_response(prompt, system_instruction)
        yield res


class LMStudioLLMProvider(LLMProvider):
    """
    Local LLM Provider using LM Studio's OpenAI-compatible HTTP API.
    """
    def __init__(self, base_url: str = settings.LM_STUDIO_BASE_URL, model: str = settings.LM_STUDIO_MODEL):
        self.base_url = base_url.rstrip('/')
        self.model = model

    @classmethod
    def check_health(cls) -> Dict[str, Any]:
        """
        Queries LM Studio's models endpoint to verify connectivity and configured model.
        """
        try:
            # Synchronous check using httpx client
            with httpx.Client(trust_env=False) as client:
                res = client.get(f"{settings.LM_STUDIO_BASE_URL}/models", timeout=3.0)
                if res.status_code == 200:
                    data = res.json()
                    models = [m["id"] for m in data.get("data", [])]
                    if settings.LM_STUDIO_MODEL in models:
                        return {"status": "Connected", "model": settings.LM_STUDIO_MODEL}
                    elif models:
                        return {
                            "status": "Connected",
                            "model": models[0],
                            "warning": f"Configured model '{settings.LM_STUDIO_MODEL}' not found. Using '{models[0]}'."
                        }
                    return {"status": "Connected", "model": "Unknown"}
        except Exception:
            pass
        return {"status": "Disconnected", "model": "None"}

    async def generate_response(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        url = f"{self.base_url}/chat/completions"
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0
        }

        try:
            async with httpx.AsyncClient(trust_env=False) as client:
                res = await client.post(url, json=payload, timeout=settings.LLM_API_TIMEOUT_SECONDS)
                res.raise_for_status()
                data = res.json()
                return data["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as e:
            raise ValueError(f"LM Studio returned error status {e.response.status_code}: {e.response.text}")
        except httpx.RequestError as e:
            raise ValueError(f"Failed to connect to LM Studio at {url}. Request error: {e}")
        except (KeyError, IndexError) as e:
            raise ValueError(f"Failed to parse content from LM Studio response. Error: {e}")

    async def generate_response_stream(self, prompt: str, system_instruction: Optional[str] = None):
        # Fallback to single chunk emission for streaming interfaces
        res = await self.generate_response(prompt, system_instruction)
        yield res


class MockLLMProvider(LLMProvider):
    """
    A temporary mock provider for testing before API key integration.
    """
    @classmethod
    def check_health(cls) -> Dict[str, Any]:
        return {"status": "Connected", "model": "Mock-Qwen"}

    async def generate_response(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        prompt_lower = (prompt + " " + (system_instruction or "")).lower()
        if "json" in prompt_lower or "schema" in prompt_lower or "array" in prompt_lower:
            if "quiz" in prompt_lower:
                return '{"title": "Sample Quiz", "questions": [{"question": "What is Virtualization?", "options": ["Software abstraction", "Hardware component", "Network protocol", "Database index"], "answer": "Software abstraction", "explanation": "Virtualization creates software representations of hardware."}]}'
            elif "audio" in prompt_lower or "podcast" in prompt_lower:
                return '[{"speaker": "Host A", "text": "Welcome to StudySnap AI Audio Overview!"}, {"speaker": "Host B", "text": "Today we are exploring key concepts from your study materials."}]'
            elif "mindmap" in prompt_lower or "mind_map" in prompt_lower:
                return '{"nodes": [{"id": "1", "data": {"label": "Study Overview"}, "position": {"x": 250, "y": 100}}], "edges": []}'
            return '{"summary": "Virtualization creates a software-based representation of hardware resources.", "key_points": ["Resource Abstraction", "Isolation", "Scalability"]}'
        return "This is a mock response from the study assistant LLM provider. Virtualization is the process of creating a software-based representation of something, such as virtual applications, servers, storage and networks."

    async def generate_response_stream(self, prompt: str, system_instruction: Optional[str] = None):
        res = await self.generate_response(prompt, system_instruction)
        yield res


class LLMProviderFactory:
    """
    Factory creating live, local, or mock LLM clients based on configuration.
    """
    @staticmethod
    def get_provider() -> LLMProvider:
        provider_name = settings.LLM_PROVIDER.lower() if settings.LLM_PROVIDER else "gemini"
        
        if provider_name == "gemini":
            if settings.LLM_API_KEY:
                return GeminiLLMProvider(api_key=settings.LLM_API_KEY)
            else:
                print("WARNING: LLM_API_KEY is not set. Falling back to MockLLMProvider.")
                return MockLLMProvider()
        elif provider_name == "lmstudio":
            health = LMStudioLLMProvider.check_health()
            if health.get("status") == "Connected":
                return LMStudioLLMProvider(
                    base_url=settings.LM_STUDIO_BASE_URL,
                    model=settings.LM_STUDIO_MODEL
                )
            else:
                print("WARNING: LM Studio is unreachable. Falling back to MockLLMProvider.")
                return MockLLMProvider()
        else:
            raise ValueError(f"Unsupported LLM provider: '{settings.LLM_PROVIDER}'. Choose 'gemini' or 'lmstudio'.")
