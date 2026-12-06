"""Эмбеддинги чанков и сериализация векторов.

Модель загружается лениво: тесты и импорт модуля не тянут torch, а первая
индексация подгружает sentence-transformers. Размерность 384 совпадает с
векторным столбцом из технического задания.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384
DTYPE = "float32"


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """Кодировщик на sentence-transformers; модель грузится при первом вызове."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=DTYPE)
        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=DTYPE)


def to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=DTYPE).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=DTYPE)


def encode_chunks(encoder: Encoder, texts: Sequence[str]) -> list[np.ndarray]:
    matrix = encoder.encode(texts)
    return [np.asarray(row, dtype=DTYPE) for row in matrix]
