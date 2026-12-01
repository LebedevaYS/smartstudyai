"""Семантическое разбиение документа на чанки с перекрытием.

Алгоритм: скользящее окно по словам (слово здесь приближает токен), при выборе
конца окна предпочтение отдаётся границе предложения, чтобы не рвать
синтаксические связи. Следующее окно начинается с перекрытием, поэтому контекст
на стыке сохраняется. Каждый чанк получает метаданные: номер страницы и
иерархический путь заголовка.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

WORD_RE = re.compile(r"\S+")
SENTENCE_END_RE = re.compile(r"[.!?…][)\]»\"']*$")


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int
    start_word: int
    end_word: int
    page: int | None = None
    heading_path: str | None = None

    @property
    def word_count(self) -> int:
        return self.end_word - self.start_word


def _sentence_boundaries(tokens: list[re.Match]) -> list[int]:
    """Индексы, на которых заканчивается предложение (значение = номер слова после него)."""
    boundaries = []
    for position, token in enumerate(tokens):
        if SENTENCE_END_RE.search(token.group(0)):
            boundaries.append(position + 1)
    return boundaries


def chunk_text(
    text: str,
    max_words: int = 350,
    overlap_words: int = 50,
    *,
    page: int | None = None,
    heading_path: str | None = None,
) -> list[Chunk]:
    if max_words <= 0:
        raise ValueError("max_words должен быть больше нуля")
    if overlap_words < 0:
        raise ValueError("overlap_words не может быть отрицательным")
    if overlap_words >= max_words:
        raise ValueError("overlap_words должен быть меньше max_words")

    if not text or not text.strip():
        return []

    tokens = list(WORD_RE.finditer(text))
    total = len(tokens)
    if total == 0:
        return []

    boundaries = _sentence_boundaries(tokens)
    min_words = max(overlap_words + 1, max_words // 3)

    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < total:
        limit = min(start + max_words, total)
        end = limit

        if limit < total:
            candidate = _last_boundary_between(boundaries, start + min_words, limit)
            if candidate is not None:
                end = candidate

        chunk_text_value = text[tokens[start].start(): tokens[end - 1].end()]
        chunks.append(
            Chunk(
                text=chunk_text_value,
                index=index,
                start_word=start,
                end_word=end,
                page=page,
                heading_path=heading_path,
            )
        )
        index += 1

        if end >= total:
            break

        next_start = end - overlap_words
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


def _last_boundary_between(boundaries: list[int], low: int, high: int) -> int | None:
    for boundary in reversed(boundaries):
        if low <= boundary <= high:
            return boundary
        if boundary < low:
            break
    return None


def chunk_pages(
    pages: list[str],
    max_words: int = 350,
    overlap_words: int = 50,
    *,
    heading_path: str | None = None,
) -> list[Chunk]:
    """Разбить документ постранично, сохраняя номер страницы в метаданных."""
    chunks: list[Chunk] = []
    for page_number, page_text in enumerate(pages, start=1):
        page_chunks = chunk_text(
            page_text,
            max_words=max_words,
            overlap_words=overlap_words,
            page=page_number,
            heading_path=heading_path,
        )
        for chunk in page_chunks:
            chunks.append(
                Chunk(
                    text=chunk.text,
                    index=len(chunks),
                    start_word=chunk.start_word,
                    end_word=chunk.end_word,
                    page=chunk.page,
                    heading_path=chunk.heading_path,
                )
            )
    return chunks
