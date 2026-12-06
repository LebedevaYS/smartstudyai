"""Извлечение текста из файлов и сохранение чанков с векторами."""

from __future__ import annotations

import io
from typing import Sequence

import numpy as np

from app.chunking import Chunk, chunk_pages
from app.embeddings import to_blob

TEXT_EXTENSIONS = (".txt", ".md", ".csv")
DEFAULT_MAX_WORDS = 350
DEFAULT_OVERLAP_WORDS = 50


def extract_pages(filename: str, data: bytes) -> list[str]:
    """Вернуть текст постранично. Для txt и docx страница одна."""
    name = (filename or "").lower()

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(page.extract_text() or "") for page in reader.pages]

    if name.endswith(".docx"):
        from docx import Document

        document = Document(io.BytesIO(data))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    paragraphs.append(" | ".join(cells))
        return ["\n".join(paragraphs)]

    if name.endswith(TEXT_EXTENSIONS) or "." not in name:
        return [data.decode("utf-8", errors="replace")]

    raise ValueError(f"Неподдерживаемый формат файла: {filename}. Нужен PDF, DOCX или TXT.")


def build_chunks(
    pages: Sequence[str],
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    heading_path: str | None = None,
) -> list[Chunk]:
    return chunk_pages(
        list(pages),
        max_words=max_words,
        overlap_words=overlap_words,
        heading_path=heading_path,
    )


def store_chunks(session, set_id: int, chunks: Sequence[Chunk], vectors: Sequence[np.ndarray], source_name: str):
    """Сохранить чанки с эмбеддингами. Возвращает созданные записи."""
    from database import DocumentChunk

    if len(chunks) != len(vectors):
        raise ValueError(
            f"Число векторов ({len(vectors)}) не совпадает с числом чанков ({len(chunks)})"
        )

    rows = []
    for chunk, vector in zip(chunks, vectors):
        row = DocumentChunk(
            set_id=set_id,
            chunk_index=chunk.index,
            text=chunk.text,
            page=chunk.page,
            heading_path=chunk.heading_path,
            source_name=source_name,
            embedding=to_blob(vector),
        )
        session.add(row)
        rows.append(row)

    session.flush()
    return rows
