import httpx
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from app.core.config import settings

class TranscriptionProvider(ABC):
    """
    Abstract interface for Speech-to-Text transcription.
    Enables swapping transcription providers (e.g. OpenAI Whisper, Google Speech, AssemblyAI).
    """
    @abstractmethod
    async def transcribe(self, file_path: str) -> Dict[str, Any]:
        """
        Transcribe the audio file and return text, duration, language, and segments.
        Expected return dictionary format:
        {
            "text": str,
            "duration": float,
            "language": str,
            "segments": List[Dict[str, Any]] (containing 'start', 'end', and 'text')
        }
        """
        pass


class WhisperProvider(TranscriptionProvider):
    """
    OpenAI hosted Whisper API transcription client provider.
    Requests verbose_json format to obtain word timestamps and segments.
    """
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.url = "https://api.openai.com/v1/audio/transcriptions"

    async def transcribe(self, file_path: str) -> Dict[str, Any]:
        import os
        filename = os.path.basename(file_path)
        
        # Read file contents and compile request payload
        with open(file_path, "rb") as f:
            files = {
                "file": (filename, f, "audio/mpeg")
            }
            data = {
                "model": "whisper-1",
                "response_format": "verbose_json"
            }
            headers = {
                "Authorization": f"Bearer {self.api_key}"
            }
            
            async with httpx.AsyncClient() as client:
                res = await client.post(self.url, files=files, data=data, headers=headers, timeout=120.0)
                res.raise_for_status()
                result = res.json()
                
                # Verify and match output keys
                return {
                    "text": result.get("text", ""),
                    "duration": result.get("duration", 0.0),
                    "language": result.get("language", "english"),
                    "segments": result.get("segments", [])
                }


class MockTranscriptionProvider(TranscriptionProvider):
    """
    Local mock speech recognition provider for offline development.
    Generates realistic academic virtualization notes.
    """
    async def transcribe(self, file_path: str) -> Dict[str, Any]:
        # Return a simulated transcript with precise segment intervals
        return {
            "text": (
                "Welcome back students. Today we will cover virtualization. "
                "Virtualization partitions a single physical computer into multiple isolated virtual environments. "
                "These environments are called virtual machines or VMs. "
                "The software layer that makes this possible is called a hypervisor. "
                "There are two main types of hypervisors: Type-One bare-metal, and Type-Two hosted hypervisors."
            ),
            "duration": 50.0,
            "language": "english",
            "segments": [
                {
                    "start": 0.0,
                    "end": 8.0,
                    "text": "Welcome back students. Today we will cover virtualization."
                },
                {
                    "start": 8.0,
                    "end": 22.0,
                    "text": "Virtualization partitions a single physical computer into multiple isolated virtual environments."
                },
                {
                    "start": 22.0,
                    "end": 30.0,
                    "text": "These environments are called virtual machines or VMs."
                },
                {
                    "start": 30.0,
                    "end": 38.0,
                    "text": "The software layer that makes this possible is called a hypervisor."
                },
                {
                    "start": 38.0,
                    "end": 50.0,
                    "text": "There are two main types of hypervisors: Type-One bare-metal, and Type-Two hosted hypervisors."
                }
            ]
        }


class TranscriptionProviderFactory:
    """
    Factory to construct appropriate transcription provider.
    """
    @staticmethod
    def get_provider() -> TranscriptionProvider:
        if settings.OPENAI_API_KEY:
            return WhisperProvider(api_key=settings.OPENAI_API_KEY)
        else:
            print("WARNING: OPENAI_API_KEY is not set. Falling back to MockTranscriptionProvider.")
            return MockTranscriptionProvider()
