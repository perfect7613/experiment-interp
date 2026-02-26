"""Affective memory system with mood-congruent biased retrieval."""

import time
from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class Memory:
    text: str
    valence: float          # -1.0 (very negative) to +1.0 (very positive)
    embedding: np.ndarray
    timestamp: float


class MemorySystem:
    """Stores memories as (text, valence, embedding, timestamp).

    Retrieval is biased by current mood:
        score = cos_sim(query, mem) + mood * valence * bias_strength

    Higher bias_strength → stronger mood-congruent effect.
    """

    def __init__(self, bias_strength: float = 1.0):
        self.memories: list[Memory] = []
        self.bias_strength = bias_strength
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._model

    def _embed(self, text: str) -> np.ndarray:
        return self._get_model().encode([text])[0]

    def add(self, text: str, valence: float) -> Memory:
        """Create and store a new memory."""
        emb = self._embed(text)
        mem = Memory(text=text, valence=valence, embedding=emb, timestamp=time.time())
        self.memories.append(mem)
        return mem

    def recall(self, query: str, mood: float, k: int = 3) -> list[tuple[Memory, float]]:
        """Retrieve top-k memories biased by current mood.

        Returns list of (Memory, score) sorted by descending score.
        """
        if not self.memories:
            return []

        query_emb = self._embed(query)
        scored = []
        for mem in self.memories:
            cos_sim = _cosine_sim(query_emb, mem.embedding)
            bias = mood * mem.valence * self.bias_strength
            score = cos_sim + bias
            scored.append((mem, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)

