import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.rag import build_query, index_material, retrieve_chunks
from database import Base, DocumentChunk, FlashcardSet


VOCAB = ["клетк", "ядр", "звезд", "производ", "код", "ядро"]


class FakeEncoder:
    """Простой кодировщик по ключевым словам: достаточен для проверки поиска."""

    def encode(self, texts):
        matrix = np.zeros((len(texts), len(VOCAB)), dtype="float32")
        for row, text in enumerate(texts):
            lowered = text.lower()
            for column, token in enumerate(VOCAB):
                matrix[row, column] = lowered.count(token)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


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


@pytest.fixture()
def deck(session):
    row = FlashcardSet(title="Биология")
    session.add(row)
    session.commit()
    return row


def test_index_material_stores_chunks(session, deck):
    text = ("Клетка состоит из органоидов. " * 40).encode("utf-8")

    rows = index_material(session, deck.id, "lecture.txt", text, encoder=FakeEncoder(), max_words=40, overlap_words=5)

    assert rows
    assert session.query(DocumentChunk).count() == len(rows)
    assert all(row.source_name == "lecture.txt" for row in rows)


def test_index_material_rejects_empty_text(session, deck):
    with pytest.raises(ValueError):
        index_material(session, deck.id, "empty.txt", b"   ", encoder=FakeEncoder())


def test_retrieve_returns_relevant_chunk_first(session, deck):
    text = (
        "Клетка состоит из органоидов и цитоплазмы. " * 10
        + "\n\n"
        + "Звезда излучает свет за счёт термоядерных реакций. " * 10
    ).encode("utf-8")
    index_material(session, deck.id, "lecture.txt", text, encoder=FakeEncoder(), max_words=30, overlap_words=0)

    result = retrieve_chunks(session, deck.id, "клетка", k=2, encoder=FakeEncoder())

    assert result
    assert "Клетка" in result[0].chunk.text
    assert result[0].score >= result[-1].score


def test_retrieve_returns_empty_without_index(session, deck):
    assert retrieve_chunks(session, deck.id, "клетка", encoder=FakeEncoder()) == []


def test_retrieve_returns_empty_for_blank_query(session, deck):
    assert retrieve_chunks(session, deck.id, "   ", encoder=FakeEncoder()) == []


def test_build_query_prefers_topic():
    assert build_query("Цитология", "длинный текст лекции") == "Цитология"


def test_build_query_falls_back_to_text_prefix():
    text = "а" * 800
    assert len(build_query(None, text, limit=100)) == 100
