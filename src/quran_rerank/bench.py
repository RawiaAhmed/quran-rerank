"""Rerank first-stage candidates from Day 3 and score them on the same 50 questions."""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from arabic_embed_bench.bench import _device, load_questions, load_verses
from arabic_embed_bench.metrics import first_relevant_rank, hit_at, mrr_at
from quran_dataset.chunk import by_window
from quran_dataset.normalize import normalize_arabic
from quran_hybrid.bench import retrieve_all
from quran_hybrid.fusion import rrf

from .rerank import RERANKERS, CrossEncoderRanker

K = 10
POOLS = {
    "vector": ["vec_en"],
    "hybrid": ["vec_en", "bm25_en", "bm25_ar_stem"],
}


@dataclass(frozen=True)
class Config:
    pool: str
    depth: int
    reranker: str | None = None
    passages: str = "en"  # "en": always English text; "match": diacritic-free Arabic for Arabic questions

    @property
    def label(self) -> str:
        if not self.reranker:
            return f"{self.pool} (no reranker)"
        return f"{self.pool} top {self.depth} → {self.reranker}, {self.passages} passages"


CONFIGS = [
    Config("vector", 20),
    Config("hybrid", 20),
    *[Config(pool, 20, r.name, p) for r in RERANKERS for pool in POOLS for p in ("en", "match")],
    Config("vector", 50, "bge-reranker-v2-m3", "en"),
    Config("hybrid", 50, "bge-reranker-v2-m3", "en"),
]


def passage_texts(chunks: list[dict]) -> dict[str, list[str]]:
    return {"en": [c["text_en"] for c in chunks], "ar": [normalize_arabic(c["text_ar"]) for c in chunks]}


def score(ranks: list[int | None], questions: list[dict], latencies: list[float]) -> dict:
    row: dict = {}
    for lang in ("ar", "en"):
        sub = [r for r, q in zip(ranks, questions) if q["lang"] == lang]
        row[lang] = {f"hit@{k}": round(hit_at(sub, k), 3) for k in (1, 3, 5)}
        row[lang]["mrr@10"] = round(mrr_at(sub, K), 3)
    if latencies:
        row["latency_ms"] = {"mean": round(statistics.mean(latencies)),
                             "p95": round(statistics.quantiles(latencies, n=20)[-1])}
    row["rank_by_question"] = {q["id"]: r for q, r in zip(questions, ranks)}
    return row


def run(data_dir: Path, cache: Path, questions_path: Path) -> dict:
    verses = load_verses(data_dir)
    chunks = by_window(verses)
    questions = load_questions(questions_path)
    runs = retrieve_all(questions, chunks, cache)
    pools = {name: [rrf([runs[r][i] for r in retrievers], limit=50) for i in range(len(questions))]
             for name, retrievers in POOLS.items()}
    chunk_verses = [set(c["verse_ids"]) for c in chunks]
    texts = passage_texts(chunks)
    device = _device()

    results: dict = {}
    loaded: dict[str, CrossEncoderRanker] = {}
    for cfg in CONFIGS:
        ranks, latencies = [], []
        for i, q in enumerate(questions):
            cands = pools[cfg.pool][i][: cfg.depth]
            if cfg.reranker:
                if cfg.reranker not in loaded:
                    loaded[cfg.reranker] = CrossEncoderRanker(next(r for r in RERANKERS if r.name == cfg.reranker), device)
                    loaded[cfg.reranker].warm_up()
                lang = "ar" if cfg.passages == "match" and q["lang"] == "ar" else "en"
                cands, ms = loaded[cfg.reranker].rerank(q["text"], cands, texts[lang])
                latencies.append(ms)
            ranks.append(first_relevant_rank(cands, chunk_verses, set(q["gold"])))
        results[cfg.label] = {"config": cfg.__dict__, **score(ranks, questions, latencies)}
        print(f"done: {cfg.label}", flush=True)
    return results


def save(results: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
