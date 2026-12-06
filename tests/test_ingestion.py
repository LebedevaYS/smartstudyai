from datetime import datetime

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.embeddings import from_blob, to_blob
from app.ingestion import build_chunks, extract_pages, store_chunks
from database import Base, DocumentChunk, FlashcardSet


@pytest.fixture()
def session():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    db = factory()
    try:
        yield db
    finally:
        db.close()


def test_extract_pages_reads_utf8_text_file():
    pages = extract_pages("lecture.txt", "Клетка состоит из органоидов.".encode("utf-8"))

    assert pages == ["Клетка состоит из органоидов."]


def test_extract_pages_does_not_crash_on_broken_encoding():
    pages = extract_pages("lecture.txt", b"\xd0\xd1 broken bytes")

    assert isinstance(pages, list)
    assert pages and isinstance(pages[0], str)


def test_extract_pages_rejects_unknown_binary_format():
    with pytest.raises(ValueError):
        extract_pages("scan.png", b"\x89PNG\r\n")


def test_build_chunks_keeps_page_numbers():
    pages = [
        "Первая страница про клетку. " * 20,
        "Вторая страница про ядро. " * 20,
    ]

    chunks = build_chunks(pages, max_words=30, overlap_words=5)

    assert {chunk.page for chunk in chunks} == {1, 2}
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_build_chunks_returns_nothing_for_blank_pages():
    assert build_chunks(["", "   "], max_words=10, overlap_words=2) == []


def test_store_chunks_saves_vectors_and_reads_them_back(session):
    deck = FlashcardSet(title="Биология")
    session.add(deck)
    session.commit()

    chunks = build_chunks(["Клетка состоит из органоидов. Ядро хранит ДНК."], max_words=10, overlap_words=2)
    vectors = [np.array([0.1, 0.2, 0.3], dtype="float32") for _ in chunks]

    stored = store_chunks(session, deck.id, chunks, vectors, source_name="lecture.txt")
    session.commit()

    assert len(stored) == len(chunks)
    rows = session.query(DocumentChunk).all()
    assert len(rows) == len(chunks)
    assert np.allclose(from_blob(rows[0].embedding), vectors[0])
    assert rows[0].source_name == "lecture.txt"
    assert rows[0].set_id == deck.id


def test_store_chunks_rejects_vector_count_mismatch(session):
    deck = FlashcardSet(title="Биология")
    session.add(deck)
    session.commit()
    chunks = build_chunks(["Текст про клетку."], max_words=10, overlap_words=2)

    with pytest.raises(ValueError):
        store_chunks(session, deck.id, chunks, [], source_name="lecture.txt")


def test_blob_roundtrip_is_lossless():
    vector = np.array([0.123456789, -1.5, 2.25], dtype="float32")

    restored = from_blob(to_blob(vector))

    assert np.array_equal(restored, vector)
