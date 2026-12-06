"""Поиск релевантных фрагментов по косинусному сходству.

Индекс небольшой по объёму (сотни чанков на учебный материал), поэтому
сходство считается в памяти без внешней векторной базы. При росте коллекции
этот модуль заменяется на запрос к pgvector без изменения вызывающего кода.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

DEFAULT_K = 5


@dataclass(frozen=True)
class ScoredChunk:
    chunk: object
    score: float


def cosine_score(query: np.ndarray, vector: np.ndarray) -> float:
    q = np.asarray(query, dtype="float32")
    v = np.asarray(vector, dtype="float32")
    q_norm = float(np.linalg.norm(q))
    v_norm = float(np.linalg.norm(v))
    if q_norm == 0.0 or v_norm == 0.0:
        return 0.0
    return float(np.dot(q, v) / (q_norm * v_norm))


def top_k(
    query_vector: np.ndarray,
    entries: Iterable[tuple[object, np.ndarray]],
    k: int = DEFAULT_K,
) -> list[ScoredChunk]:
    """Вернуть k самых близких чанков. Нулевые векторы пропускаются."""
    if k <= 0:
        raise ValueError("k должен быть положительным")

    query = np.asarray(query_vector, dtype="float32")
    if float(np.linalg.norm(query)) == 0.0:
        return []

    scored: list[ScoredChunk] = []
    for chunk, vector in entries:
        target = np.asarray(vector, dtype="float32")
        if float(np.linalg.norm(target)) == 0.0:
            continue
        scored.append(ScoredChunk(chunk=chunk, score=cosine_score(query, target)))

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:k]


def search_texts(
    query_vector: np.ndarray, texts: Sequence[str], vectors: Sequence[np.ndarray], k: int = DEFAULT_K
) -> list[tuple[str, float]]:
    entries = list(zip(texts, vectors))
    return [(item.chunk, item.score) for item in top_k(query_vector, entries, k)]
