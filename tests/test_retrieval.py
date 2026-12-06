import numpy as np
import pytest

from app.retrieval import top_k


class FakeChunk:
    def __init__(self, chunk_id: int, text: str):
        self.id = chunk_id
        self.text = text
        self.page = 1
        self.heading_path = None


def scored(items, k=2):
    return top_k(np.array(items, dtype="float32"), k=k)


def test_top_k_orders_by_similarity():
    entries = [
        (FakeChunk(1, "про клетку"), np.array([1.0, 0.0], dtype="float32")),
        (FakeChunk(2, "про звёзды"), np.array([0.0, 1.0], dtype="float32")),
        (FakeChunk(3, "смешанный"), np.array([0.7, 0.7], dtype="float32")),
    ]

    result = top_k(np.array([1.0, 0.0], dtype="float32"), entries, k=3)

    assert [item.chunk.id for item in result] == [1, 3, 2]
    assert result[0].score > result[1].score > result[2].score


def test_top_k_limits_result_count():
    entries = [
        (FakeChunk(i, f"текст {i}"), np.array([float(i % 2), 1.0 - (i % 2)], dtype="float32"))
        for i in range(5)
    ]

    assert len(top_k(np.array([1.0, 0.0], dtype="float32"), entries, k=2)) == 2


def test_top_k_returns_empty_for_empty_index():
    assert top_k(np.array([1.0, 0.0], dtype="float32"), [], k=5) == []


def test_top_k_skips_zero_vectors():
    entries = [
        (FakeChunk(1, "пустой"), np.zeros(2, dtype="float32")),
        (FakeChunk(2, "нормальный"), np.array([1.0, 0.0], dtype="float32")),
    ]

    result = top_k(np.array([1.0, 0.0], dtype="float32"), entries, k=5)

    assert [item.chunk.id for item in result] == [2]


def test_top_k_score_is_cosine_similarity():
    entries = [(FakeChunk(1, "текст"), np.array([1.0, 1.0], dtype="float32"))]

    result = top_k(np.array([1.0, 1.0], dtype="float32"), entries, k=1)

    assert result[0].score == pytest.approx(1.0, abs=1e-5)


def test_top_k_rejects_non_positive_k():
    entries = [(FakeChunk(1, "текст"), np.array([1.0, 0.0], dtype="float32"))]

    with pytest.raises(ValueError):
        top_k(np.array([1.0, 0.0], dtype="float32"), entries, k=0)
