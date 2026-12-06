"""Связка RAG: индексация материала и поиск фрагментов под запрос."""

from __future__ import annotations

from app.embeddings import (
    Encoder,
    SentenceTransformerEncoder,
    encode_chunks,
    from_blob,
)
from app.ingestion import build_chunks, extract_pages, store_chunks
from app.retrieval import ScoredChunk, top_k

_encoder: Encoder | None = None


def get_encoder() -> Encoder:
    """Общий кодировщик: модель грузится один раз на процесс."""
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformerEncoder()
    return _encoder


def index_material(
    session,
    set_id: int,
    filename: str,
    data: bytes,
    *,
    encoder: Encoder | None = None,
    max_words: int = 350,
    overlap_words: int = 50,
) -> list:
    """Разбить материал на чанки, посчитать векторы и сохранить в базу."""
    encoder = encoder or get_encoder()
    pages = extract_pages(filename, data)
    chunks = build_chunks(pages, max_words=max_words, overlap_words=overlap_words, heading_path=filename)
    if not chunks:
        raise ValueError("Не удалось извлечь текст из материала")

    vectors = encode_chunks(encoder, [chunk.text for chunk in chunks])
    return store_chunks(session, set_id, chunks, vectors, source_name=filename)


def retrieve_chunks(
    session,
    set_id: int,
    query: str,
    *,
    k: int = 5,
    encoder: Encoder | None = None,
) -> list[ScoredChunk]:
    """Найти k ближайших фрагментов материала к запросу."""
    from database import DocumentChunk

    if not query or not query.strip():
        return []

    rows = (
        session.query(DocumentChunk)
        .filter(DocumentChunk.set_id == set_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )
    if not rows:
        return []

    encoder = encoder or get_encoder()
    query_vector = encode_chunks(encoder, [query])[0]
    entries = [(row, from_blob(row.embedding)) for row in rows]
    return top_k(query_vector, entries, k=k)


def build_query(topic: str | None, text: str, limit: int = 500) -> str:
    """Запрос для поиска: тема плюс начало текста, если темы нет."""
    if topic and topic.strip():
        return topic.strip()
    return (text or "").strip()[:limit]
