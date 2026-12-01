import pytest

from app.chunking import chunk_text


def test_empty_text_produces_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\t ") == []


def test_short_text_produces_single_chunk():
    chunks = chunk_text("Короткий текст про клетку.", max_words=100, overlap_words=20)

    assert len(chunks) == 1
    assert chunks[0].text == "Короткий текст про клетку."
    assert chunks[0].index == 0


def test_chunks_do_not_exceed_max_words():
    text = " ".join(f"слово{i}" for i in range(500))

    chunks = chunk_text(text, max_words=50, overlap_words=10)

    assert chunks
    for chunk in chunks:
        assert chunk.word_count <= 50


def test_consecutive_chunks_overlap():
    text = " ".join(f"слово{i}" for i in range(300))

    chunks = chunk_text(text, max_words=60, overlap_words=20)

    assert len(chunks) > 2
    for previous, current in zip(chunks, chunks[1:]):
        assert current.start_word < previous.end_word


def test_chunk_indexes_are_sequential():
    text = " ".join(f"слово{i}" for i in range(120))

    chunks = chunk_text(text, max_words=40, overlap_words=8)

    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_metadata_is_carried_into_every_chunk():
    text = " ".join(f"слово{i}" for i in range(200))

    chunks = chunk_text(
        text, max_words=40, overlap_words=10, page=3, heading_path="Глава 1 > Клетка"
    )

    assert chunks
    assert all(c.page == 3 for c in chunks)
    assert all(c.heading_path == "Глава 1 > Клетка" for c in chunks)


def test_long_sentence_is_split_without_losing_words():
    sentence = " ".join(f"слово{i}" for i in range(120))

    chunks = chunk_text(sentence, max_words=30, overlap_words=5)
    joined = " ".join(c.text for c in chunks)

    assert all(c.word_count <= 30 for c in chunks)
    assert "слово0" in joined
    assert "слово119" in joined


def test_text_is_preserved_without_duplication_beyond_overlap():
    text = " ".join(f"слово{i}" for i in range(100))

    chunks = chunk_text(text, max_words=40, overlap_words=0)

    assert chunks[0].text.startswith("слово0")
    assert chunks[-1].text.endswith("слово99")
    total_unique = sum(c.word_count for c in chunks)
    assert total_unique == 100


def test_sentences_prefer_boundaries_when_splitting():
    text = (
        "Первое предложение о клетке. Второе предложение о ядре. "
        "Третье предложение о митохондрии. Четвертое предложение о мембране."
    )

    chunks = chunk_text(text, max_words=6, overlap_words=0)

    assert chunks
    for chunk in chunks:
        assert chunk.text.endswith((".", "!", "?")) or chunk is chunks[-1]


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        chunk_text("текст", max_words=0)
    with pytest.raises(ValueError):
        chunk_text("текст", max_words=10, overlap_words=10)
