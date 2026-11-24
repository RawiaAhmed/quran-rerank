"""Cross-encoder reranking of a candidate pool, with per-query latency."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Reranker:
    name: str
    hf_id: str
    max_length: int = 512


RERANKERS = [
    Reranker("mmarco-minilm", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
    Reranker("bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3"),
]


def reorder(candidates: list[int], scores: np.ndarray | list[float]) -> list[int]:
    """Candidates sorted by score, highest first; ties keep the original (first-stage) order."""
    order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
    return [candidates[i] for i in order]


class CrossEncoderRanker:
    def __init__(self, spec: Reranker, device: str):
        from sentence_transformers import CrossEncoder

        self.spec = spec
        self.model = CrossEncoder(spec.hf_id, max_length=spec.max_length, device=device)

    def warm_up(self) -> None:
        self.model.predict([("warm up", "warm up")])

    def rerank(self, query: str, candidates: list[int], texts: list[str]) -> tuple[list[int], float]:
        """Return reordered candidates and the milliseconds spent scoring them."""
        if not candidates:
            return [], 0.0
        start = time.perf_counter()
        scores = self.model.predict([(query, texts[i]) for i in candidates], batch_size=32, show_progress_bar=False)
        ms = (time.perf_counter() - start) * 1000
        return reorder(candidates, scores), ms
