from functools import lru_cache

import numpy as np

# Implemented using this: https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, device) -> None:
        self.model = SentenceTransformer(
            "mixedbread-ai/mxbai-embed-large-v1", device=device
        )

        self.device = device

        # Cache embeddings to avoid redundant forward passes through the 335M param model.
        # Retrieval focal points repeat frequently across agents and rounds.
        self._embed_cached = lru_cache(maxsize=2048)(self._embed_uncached)

    def _embed_uncached(self, text: str) -> bytes:
        vec = self.model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        return vec.squeeze().tobytes()

    def embed(self, text: str) -> np.ndarray:
        return np.frombuffer(self._embed_cached(text), dtype=np.float32).copy()

    def embed_retrieve(self, text: str) -> np.ndarray:
        return self.embed(
            f"Represent this sentence for searching relevant passages: {text}"
        )
