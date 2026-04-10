"""
Embedding Module
=================
Wraps Qwen3-Embedding-0.6B via OpenAI-compatible API for text vectorisation.
"""

import numpy as np
from openai import OpenAI


class EmbeddingClient:
    """Thin wrapper around OpenAI-compatible embedding endpoint (SGLang / vLLM)."""

    def __init__(self, base_url: str = "http://localhost:30000/v1",
                 api_key: str = "EMPTY",
                 model: str = "Qwen3-Embedding-0.6B"):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def embed(self, text: str) -> np.ndarray:
        """Single text → embedding vector."""
        resp = self.client.embeddings.create(model=self.model, input=text)
        return np.array(resp.data[0].embedding, dtype=np.float32)

    def embed_batch(self, texts: list) -> np.ndarray:
        """Batch texts → embedding matrix (N, D)."""
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)

    def embed_ship_description(self, color: str, description: str) -> np.ndarray:
        """Compose a canonical text and embed it."""
        combined = f"船体颜色：{color}。详细描述：{description}"
        return self.embed(combined)
