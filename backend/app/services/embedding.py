import httpx
import random
from abc import ABC, abstractmethod
from typing import List
from app.core.config import settings

class EmbeddingProvider(ABC):
    """
    Abstract interface for vector embeddings generation.
    Enables swappable hosted API clients (e.g. OpenAI, Cohere, Google Gemini).
    """
    @abstractmethod
    def get_embedding(self, text: str) -> List[float]:
        """
        Generates a vector embedding for a single text string.
        """
        pass

    @abstractmethod
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generates vector embeddings for a list of text strings in batch.
        """
        pass


class GeminiEmbeddingProvider(EmbeddingProvider):
    """
    Hosted Google Gemini API Client Provider using text-embedding-004.
    """
    def __init__(self, api_key: str, model: str = settings.EMBEDDING_MODEL):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    def get_embedding(self, text: str) -> List[float]:
        url = f"{self.base_url}/models/{self.model}:embedContent?key={self.api_key}"
        payload = {
            "model": f"models/{self.model}",
            "content": {
                "parts": [{"text": text}]
            }
        }
        
        with httpx.Client() as client:
            res = client.post(url, json=payload, timeout=20.0)
            res.raise_for_status()
            data = res.json()
            return data["embedding"]["values"]

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
            
        url = f"{self.base_url}/models/{self.model}:batchEmbedContents?key={self.api_key}"
        
        requests = [
            {
                "model": f"models/{self.model}",
                "content": {
                    "parts": [{"text": t}]
                }
            }
            for t in texts
        ]
        
        payload = {"requests": requests}
        
        with httpx.Client() as client:
            res = client.post(url, json=payload, timeout=30.0)
            res.raise_for_status()
            data = res.json()
            return [emb["values"] for emb in data["embeddings"]]


class MockEmbeddingProvider(EmbeddingProvider):
    """
    Local Offline Mock Embedding Provider.
    Generates deterministic pseudo-random float vectors using the text hash as seed.
    Useful for local runs without internet connection or API keys.
    """
    def __init__(self, dimension: int = settings.EMBEDDING_DIMENSION):
        self.dimension = dimension

    def get_embedding(self, text: str) -> List[float]:
        # Generate hash code string representation
        # (hash() is unstable across sessions in Python 3.3+, so we use sum of char values to be stable)
        seed_val = sum(ord(c) * (idx + 1) for idx, c in enumerate(text))
        rng = random.Random(seed_val)
        return [rng.uniform(-1.0, 1.0) for _ in range(self.dimension)]

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [self.get_embedding(t) for t in texts]


class EmbeddingProviderFactory:
    """
    Factory class returning live or mock providers based on configuration settings.
    """
    @staticmethod
    def get_provider() -> EmbeddingProvider:
        if settings.EMBEDDING_API_KEY:
            return GeminiEmbeddingProvider(api_key=settings.EMBEDDING_API_KEY)
        else:
            print("WARNING: EMBEDDING_API_KEY is not set. Falling back to MockEmbeddingProvider.")
            return MockEmbeddingProvider()
