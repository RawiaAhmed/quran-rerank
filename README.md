# quran-rerank

[![CI](https://github.com/RawiaAhmed/quran-rerank/actions/workflows/ci.yml/badge.svg)](https://github.com/RawiaAhmed/quran-rerank/actions/workflows/ci.yml)

A cross-encoder reranker reads the question and each candidate passage together, instead of comparing two separate embeddings. Does that fix Quran retrieval in Arabic and English, and what does it cost? Two multilingual rerankers, two candidate pools, 50 questions, latency measured on a laptop.

**Short answer: yes for accuracy, expensive in time.** It also explains [Day 3](https://github.com/RawiaAhmed/quran-hybrid-search)'s negative result: hybrid search is worth it only with a reranker after it.

## Results

Same 50 questions (25 Arabic, 25 English) and 3-verse windows as Days 2 and 3. Latency is milliseconds per question to score the candidates, on an Apple M1 laptop (8-core GPU).

| first stage | reranker | Arabic Hit@1 | Arabic Hit@5 | English Hit@1 | English Hit@5 | ms / query (mean, p95) |
|---|---|---|---|---|---|---|
| vector, English index | none (Day 3 best) | 0.48 | 0.60 | 0.52 | 0.68 | – |
| hybrid (vector + BM25) | none | 0.32 | 0.52 | 0.48 | 0.56 | – |
| vector top 20 | mMiniLM, Arabic passages for Arabic questions | 0.52 | 0.68 | 0.52 | 0.68 | 497, 998 |
| hybrid top 20 | mMiniLM, Arabic passages for Arabic questions | 0.52 | 0.72 | 0.48 | 0.68 | 511, 994 |
| vector top 20 | bge-reranker-v2-m3, English passages | 0.60 | 0.68 | 0.60 | 0.68 | 6,755, 11,723 |
| hybrid top 20 | bge-reranker-v2-m3, English passages | 0.60 | **0.76** | 0.56 | 0.68 | 7,186, 13,031 |
| vector top 50 | bge-reranker-v2-m3, English passages | 0.60 | 0.72 | **0.64** | **0.72** | 14,843, 23,307 |
| **hybrid top 50** | **bge-reranker-v2-m3, English passages** | **0.68** | **0.76** | **0.64** | **0.72** | 13,352, 19,301 |

All 12 configurations, including the ones not shown, with Hit@3, MRR@10 and per-question ranks, are in [`results/results.json`](results/results.json).

## What the numbers say

**The large reranker gives the biggest gain in this series so far.** Over a 50-candidate hybrid pool, bge-reranker-v2-m3 lifts Arabic Hit@1 from 0.48 to 0.68 and MRR@10 from 0.52 to 0.70. English Hit@1 goes from 0.52 to 0.64. It adds 6 correct answers in the top 5 and loses 1.

**Day 3's hybrid search finally pays off.** On its own, fusing BM25 into vector search made results worse. As a source of candidates for the reranker, it helps: with the same reranker and depth, the hybrid pool beats the vector-only pool for Arabic (Hit@5 0.76 against 0.68 at depth 20). BM25 is good at pulling the right story into the pool, even if it ranks it badly, and the reranker fixes the order. So the Day 3 advice changes from "don't add BM25" to "don't add BM25 without a reranker".

**The small reranker is the practical choice on a laptop.** mMiniLM (118M parameters) gets most of the Arabic gain (Hit@5 0.60 → 0.72) at about 0.5 s per question, 14× faster than bge. It does nothing for English.

**Which language to show the reranker depends on the model.** The small model does better reading Arabic passages for Arabic questions (Arabic Hit@5 0.60 → 0.68). The large one does slightly better reading English for every question. Both are cross-lingual, but the small one has less capacity to spare for translating.

**The latency is real, not a setup problem.** I checked: 20 pairs take about 5–6 s on the M1 GPU in float32, float16, and on CPU. bge-reranker-v2-m3 has 568M parameters, and each batch is padded to its longest passage (up to ~500 tokens). A server GPU would be far faster. On a laptop, it is too slow for interactive search at depth 50.

## What is still missed

The best configuration still misses 13 of 50 questions. Almost all are abstract questions whose answer verse shares few words or images with the question: "Can someone be forced to accept the faith?" (2:256), "Does God ask people for more than they can bear?" (2:286), "How can I find peace of mind when I feel anxious?" (13:28), "Does God hear me when I pray?" (2:186). They miss in both languages, so the problem is the gap between how people ask and how the text says it, not Arabic.

One question gets worse with every reranker: "How should believers find strength during hard times?" (patience and prayer, 2:45 / 2:153). The first stage had it in the top 5. Every reranker moves verses about hardship and trials above it.

## Honest limits

- **50 questions.** One question is 0.04. The Arabic Hit@1 gain (0.48 → 0.68, 5 questions) is the clearest effect here; differences between the reranked rows are mostly within noise.
- **No tuning on these questions.** Depths 20 and 50 are round numbers chosen in advance, and both rerankers run with default settings.
- **Laptop latency.** Read the milliseconds as relative costs between configurations, not as production numbers.

## Run it

```bash
uv sync --extra models
uv run quran-rerank run       # first stage from Day 3, then each reranker config (~30 min on an M1)
uv run quran-rerank table
uv run pytest                 # reordering and config tests, no models needed
```

Rerankers: [`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) and [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3). The first stage is imported from [quran-hybrid-search](https://github.com/RawiaAhmed/quran-hybrid-search), so the numbers are directly comparable.

## Part of a series

1. [quran-dataset](https://github.com/RawiaAhmed/quran-dataset): data and chunking
2. [arabic-embed-bench](https://github.com/RawiaAhmed/arabic-embed-bench): which embedding model, and why Uthmani diacritics break Arabic search
3. [quran-hybrid-search](https://github.com/RawiaAhmed/quran-hybrid-search): does BM25 help? (alone: no)
4. **quran-rerank**: a cross-encoder over the candidates (this repo)
5. [quran-rag-evals](https://github.com/RawiaAhmed/quran-rag-evals): answer faithfulness and citation correctness
