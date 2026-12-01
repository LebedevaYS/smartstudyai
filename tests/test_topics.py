from datetime import datetime, timedelta
import random

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.topics import (
    apply_topic_correction,
    correction_coefficient,
    plan_topic_test,
    should_start_test,
)
from database import Base, Flashcard, FlashcardSet, TopicTest


NOW = datetime(2026, 12, 1, 12, 0)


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


def make_deck(session):
    deck = FlashcardSet(title="Биология")
    session.add(deck)
    session.commit()
    return deck


def make_card(session, deck, topic, stability=4.0, reps=2, due=None, state="review"):
    card = Flashcard(
        set_id=deck.id,
        question=f"Вопрос {topic}",
        answer="Ответ",
        topic=topic,
        stability=stability,
        difficulty=5.0,
        reps=reps,
        state=state,
        due_date=due or NOW,
    )
    session.add(card)
    session.commit()
    return card


def test_coefficient_raises_stability_when_recall_is_low():
    assert correction_coefficient(0.5) == pytest.approx(1.8)
    assert correction_coefficient(0.3) == pytest.approx(2.0)


def test_coefficient_lowers_stability_when_recall_is_very_high():
    assert correction_coefficient(0.96) == pytest.approx(0.9375)
    assert correction_coefficient(0.99) == pytest.approx(0.9091, abs=1e-4)


def test_coefficient_is_neutral_between_thresholds():
    for value in (0.7, 0.8, 0.9, 0.95):
        assert correction_coefficient(value) == 1.0


def test_coefficient_handles_zero_recall_without_division_by_zero():
    assert correction_coefficient(0.0) == pytest.approx(2.0)


def test_low_recall_moves_cluster_schedule_later(session):
    deck = make_deck(session)
    cards = [make_card(session, deck, "Клетка") for _ in range(3)]
    before_due = [c.due_date for c in cards]

    result = apply_topic_correction(deck, "Клетка", mean_recall=0.5, now=NOW)

    assert result.applied is True
    assert result.coefficient == pytest.approx(1.8)
    assert result.cards_changed == 3
    for card, old_due in zip(cards, before_due):
        assert card.stability == pytest.approx(7.2)
        assert card.due_date > old_due


def test_high_recall_compresses_schedule(session):
    deck = make_deck(session)
    cards = [make_card(session, deck, "Клетка", stability=10.0) for _ in range(2)]

    result = apply_topic_correction(deck, "Клетка", mean_recall=0.96, now=NOW)

    assert result.applied is True
    assert result.coefficient < 1.0
    for card in cards:
        assert card.stability < 10.0
        assert card.due_date < NOW + timedelta(days=10)


def test_moderate_recall_leaves_schedule_untouched(session):
    deck = make_deck(session)
    card = make_card(session, deck, "Клетка", stability=5.0)

    result = apply_topic_correction(deck, "Клетка", mean_recall=0.85, now=NOW)

    assert result.applied is False
    assert card.stability == pytest.approx(5.0)
    assert card.due_date == NOW


def test_correction_touches_only_target_topic(session):
    deck = make_deck(session)
    target = make_card(session, deck, "Клетка")
    other = make_card(session, deck, "Генетика")

    apply_topic_correction(deck, "Клетка", mean_recall=0.4, now=NOW)

    assert target.stability > 4.0
    assert other.stability == pytest.approx(4.0)


def test_new_cards_are_not_rescheduled_by_correction(session):
    deck = make_deck(session)
    fresh = make_card(session, deck, "Клетка", stability=0.0, reps=0, state="new")

    result = apply_topic_correction(deck, "Клетка", mean_recall=0.4, now=NOW)

    assert result.cards_changed == 0
    assert fresh.stability == 0.0


def test_correction_is_recorded_in_database(session):
    deck = make_deck(session)
    make_card(session, deck, "Клетка")

    apply_topic_correction(deck, "Клетка", mean_recall=0.55, now=NOW, sample_size=4)
    session.commit()

    rows = session.query(TopicTest).all()
    assert len(rows) == 1
    row = rows[0]
    assert row.topic == "Клетка"
    assert row.sample_size == 4
    assert row.mean_recall == pytest.approx(0.55)
    assert row.coefficient == pytest.approx(0.9 / 0.55)
    assert row.applied is True


def test_plan_samples_only_cards_of_the_topic(session):
    deck = make_deck(session)
    for _ in range(5):
        make_card(session, deck, "Клетка")
    for _ in range(3):
        make_card(session, deck, "Генетика")

    plan = plan_topic_test(deck, "Клетка", size=4, now=NOW, rng=random.Random(0))

    assert len(plan.card_ids) == 4
    assert set(plan.card_ids) <= {c.id for c in deck.cards if c.topic == "Клетка"}


def test_plan_is_reproducible_with_fixed_seed(session):
    deck = make_deck(session)
    for _ in range(6):
        make_card(session, deck, "Клетка")

    first = plan_topic_test(deck, "Клетка", size=3, now=NOW, rng=random.Random(7))
    second = plan_topic_test(deck, "Клетка", size=3, now=NOW, rng=random.Random(7))

    assert first.card_ids == second.card_ids


def test_plan_uses_whole_cluster_when_it_is_smaller_than_sample(session):
    deck = make_deck(session)
    make_card(session, deck, "Клетка")

    plan = plan_topic_test(deck, "Клетка", size=5, now=NOW, rng=random.Random(1))

    assert len(plan.card_ids) == 1


def test_should_start_test_needs_enough_reviewed_cards(session):
    deck = make_deck(session)
    for _ in range(3):
        make_card(session, deck, "Клетка")

    assert should_start_test(deck, "Клетка", min_reviewed=5) is False

    for _ in range(3):
        make_card(session, deck, "Клетка")

    assert should_start_test(deck, "Клетка", min_reviewed=5) is True


def test_correction_does_not_interrupt_learning_cycle(session):
    deck = make_deck(session)
    card = make_card(session, deck, "Клетка", stability=0.85, state="relearning")

    result = apply_topic_correction(deck, "Клетка", mean_recall=0.4, now=NOW)

    assert result.cards_changed == 0
    assert card.stability == pytest.approx(0.85)
    assert card.due_date == NOW


def test_plan_prefers_cards_with_memory_state(session):
    deck = make_deck(session)
    stable_ids = {make_card(session, deck, "Клетка", stability=3.0).id for _ in range(2)}
    for _ in range(3):
        make_card(session, deck, "Клетка", stability=0.0, reps=0, state="new")

    plan = plan_topic_test(deck, "Клетка", size=2, now=NOW, rng=random.Random(3))

    assert set(plan.card_ids) <= stable_ids
