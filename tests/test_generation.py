import pytest

from app.generation import build_context, build_prompt, normalize_cards, source_label


class Chunk:
    def __init__(self, text, page=None, heading_path=None, source_name=None):
        self.text = text
        self.page = page
        self.heading_path = heading_path
        self.source_name = source_name


def test_source_label_includes_page_and_heading():
    chunk = Chunk("текст", page=4, heading_path="Глава 1 > Клетка", source_name="lecture.pdf")

    label = source_label(chunk, 2)

    assert "Фрагмент 2" in label
    assert "стр. 4" in label
    assert "Глава 1 > Клетка" in label
    assert "lecture.pdf" in label


def test_context_numbers_fragments_and_keeps_text():
    chunks = [Chunk("Клетка состоит из органоидов.", page=1), Chunk("Ядро хранит ДНК.", page=2)]

    context = build_context(chunks)

    assert "[Фрагмент 1" in context
    assert "[Фрагмент 2" in context
    assert "Клетка состоит из органоидов." in context
    assert "Ядро хранит ДНК." in context


def test_context_respects_character_budget():
    chunks = [Chunk("a" * 400), Chunk("b" * 400), Chunk("c" * 400)]

    context = build_context(chunks, max_chars=500)

    assert "c" * 400 not in context
    assert len(context) < 900


def test_prompt_contains_topic_and_json_schema():
    chunks = [Chunk("Клетка состоит из органоидов.")]

    prompt = build_prompt(chunks, topic="Цитология")

    assert "Тема колоды: Цитология" in prompt
    assert "source_index" in prompt
    assert "JSON" in prompt


def test_prompt_requires_chunks():
    with pytest.raises(ValueError):
        build_prompt([])


def test_normalize_cards_drops_invalid_items():
    payload = {
        "cards": [
            {"question": "Что такое клетка?", "answer": "Единица жизни", "source_index": 1},
            {"question": "", "answer": "нет вопроса"},
            {"answer": "нет вопроса"},
            "строка вместо объекта",
        ]
    }

    cards = normalize_cards(payload, chunk_count=2)

    assert len(cards) == 1
    assert cards[0]["question"] == "Что такое клетка?"
    assert cards[0]["source_index"] == 1


def test_normalize_cards_resets_out_of_range_source():
    payload = {"cards": [{"question": "q", "answer": "a", "source_index": 99}]}

    cards = normalize_cards(payload, chunk_count=3)

    assert cards[0]["source_index"] is None


def test_normalize_cards_sets_default_type():
    payload = {"cards": [{"question": "q", "answer": "a"}]}

    cards = normalize_cards(payload, chunk_count=1)

    assert cards[0]["card_type"] == "qa"
