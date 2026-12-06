"""Сборка контекста и промпта для генерации карточек по фрагментам (RAG)."""

from __future__ import annotations

import json
from typing import Iterable, Sequence

CARDS_SCHEMA = {
    "type": "object",
    "properties": {
        "deck_title": {"type": "string"},
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "card_type": {"type": "string", "enum": ["qa", "term", "interview_case"]},
                    "source_index": {"type": "integer"},
                },
                "required": ["question", "answer"],
            },
        },
    },
    "required": ["deck_title", "cards"],
}

MAX_CONTEXT_CHARS = 6000


def source_label(chunk, position: int) -> str:
    parts = [f"Фрагмент {position}"]
    if getattr(chunk, "page", None):
        parts.append(f"стр. {chunk.page}")
    if getattr(chunk, "heading_path", None):
        parts.append(str(chunk.heading_path))
    if getattr(chunk, "source_name", None):
        parts.append(str(chunk.source_name))
    return " · ".join(parts)


def build_context(chunks: Sequence, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    blocks: list[str] = []
    used = 0

    for position, chunk in enumerate(chunks, start=1):
        block = f"[{source_label(chunk, position)}]\n{chunk.text.strip()}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block) + 2

    return "\n\n".join(blocks)


def build_prompt(
    chunks: Iterable,
    topic: str | None = None,
    *,
    max_chars: int = MAX_CONTEXT_CHARS,
    card_limit: int = 8,
) -> str:
    """Промпт со строгой схемой ответа и нумерованными фрагментами."""
    chunks = list(chunks)
    if not chunks:
        raise ValueError("Нет фрагментов для генерации карточек")

    context = build_context(chunks, max_chars=max_chars)
    topic_line = (
        f"Тема колоды: {topic.strip()}"
        if topic and topic.strip()
        else "Тему колоды определи по фрагментам, 2–4 слова на русском."
    )

    return (
        "Ты — ассистент, который делает учебные карточки только по приведённым фрагментам.\n"
        "Не выдумывай факты, которых нет в тексте. Пиши по-русски, кратко и конкретно.\n\n"
        f"{topic_line}\n\n"
        f"Фрагменты источника:\n{context}\n\n"
        f"Сделай от {min(3, card_limit)} до {card_limit} карточек. "
        "Для каждой укажи в source_index номер фрагмента, из которого взят ответ.\n"
        "Верни только JSON по схеме:\n"
        f"{json.dumps(CARDS_SCHEMA, ensure_ascii=False)}"
    )


def normalize_cards(payload: dict, chunk_count: int) -> list[dict]:
    """Проверить ответ модели и привести номера фрагментов к допустимым."""
    cards = payload.get("cards") or []
    result: list[dict] = []

    for item in cards:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not question or not answer:
            continue

        source_index = item.get("source_index")
        if isinstance(source_index, int) and 1 <= source_index <= chunk_count:
            normalized_source = source_index
        else:
            normalized_source = None

        result.append(
            {
                "question": question,
                "answer": answer,
                "card_type": str(item.get("card_type") or "qa"),
                "source_index": normalized_source,
            }
        )

    return result
