from quran_rerank.bench import CONFIGS, Config
from quran_rerank.cli import markdown
from quran_rerank.rerank import reorder


def test_reorder_sorts_by_score():
    assert reorder([10, 20, 30], [0.1, 0.9, 0.5]) == [20, 30, 10]


def test_reorder_keeps_first_stage_order_on_ties():
    assert reorder([10, 20, 30], [0.5, 0.5, 0.5]) == [10, 20, 30]


def test_reorder_empty():
    assert reorder([], []) == []


def test_config_labels_are_unique():
    labels = [c.label for c in CONFIGS]
    assert len(labels) == len(set(labels))


def test_baselines_have_no_reranker():
    assert Config("vector", 20).label == "vector (no reranker)"


def test_markdown_shows_dash_without_latency():
    row = {"ar": {"hit@1": 0.5, "hit@5": 0.75}, "en": {"hit@1": 0.25, "hit@5": 1.0}}
    table = markdown({"baseline": row, "reranked": {**row, "latency_ms": {"mean": 120, "p95": 180}}})
    assert "| baseline | 0.50 | 0.75 | 0.25 | 1.00 | – |" in table
    assert "| 120, 180 |" in table
