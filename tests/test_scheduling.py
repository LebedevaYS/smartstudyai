from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.fsrs import Rating
from app.scheduling import NEW_CARDS_PER_DAY, apply_review, next_due_at, select_due_cards
from database import Base, Flashcard, FlashcardSet


NOW = datetime(2026, 12, 1, 12, 0)


@pytest.fixture()
def session():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    db = session_factory()
    try:
        yield db
    finally:
        db.close()


def make_deck(session, title="Тест"):
    deck = FlashcardSet(title=title)
    session.add(deck)
    session.commit()
    return deck


def make_card(session, deck, **kwargs):
    defaults = dict(question="Вопрос", answer="Ответ", due_date=NOW, reps=0)
    defaults.update(kwargs)
    card = Flashcard(set_id=deck.id, **defaults)
    session.add(card)
    session.commit()
    return card


def test_good_review_updates_card_and_returns_log(session):
    deck = make_deck(session)
    card = make_card(session, deck)

    outcome = apply_review(card, Rating.GOOD, NOW)

    assert card.reps == 1
    assert card.state == "learning"
    assert card.stability > 0
    assert 1.0 <= card.difficulty <= 10.0
    assert card.last_review == NOW
    assert card.learning_step == 1
    assert outcome.due > NOW
    assert outcome.interval_days > 0
    assert outcome.log.rating == int(Rating.GOOD)
    assert outcome.log.stability_after == pytest.approx(card.stability)
    assert outcome.log.interval_days == pytest.approx(outcome.interval_days)


def test_again_after_review_counts_lapse_and_returns_card_in_ten_minutes(session):
    deck = make_deck(session)
    card = make_card(
        session,
        deck,
        reps=3,
        state="review",
        stability=8.0,
        difficulty=5.0,
        last_review=NOW - timedelta(days=8),
    )

    outcome = apply_review(card, Rating.AGAIN, NOW)

    assert card.lapses == 1
    assert card.state == "relearning"
    assert outcome.due - NOW == timedelta(minutes=10)
    assert outcome.log.elapsed_days == pytest.approx(8.0, abs=0.01)


def test_log_keeps_state_before_and_after(session):
    deck = make_deck(session)
    card = make_card(session, deck, reps=2, state="review", stability=4.0, difficulty=4.5)

    outcome = apply_review(card, Rating.HARD, NOW)

    assert outcome.log.stability_before == pytest.approx(4.0)
    assert outcome.log.stability_after == pytest.approx(card.stability)
    assert outcome.log.difficulty_before == pytest.approx(4.5)
    assert outcome.log.state_after == "review"


def test_russian_rating_labels_are_accepted(session):
    deck = make_deck(session)
    card = make_card(session, deck)

    outcome = apply_review(card, "Легко", NOW)

    assert outcome.log.rating == int(Rating.EASY)


def test_selection_returns_due_cards_and_skips_future(session):
    deck = make_deck(session)
    overdue = make_card(session, deck, reps=2, state="review", stability=3.0, due_date=NOW - timedelta(days=1))
    tomorrow = make_card(session, deck, reps=2, state="review", stability=3.0, due_date=NOW + timedelta(days=1))

    selected = select_due_cards(deck, NOW)
    ids = [c.id for c in selected]

    assert overdue.id in ids
    assert tomorrow.id not in ids


def test_new_cards_respect_daily_limit(session):
    deck = make_deck(session)
    for _ in range(25):
        make_card(session, deck)

    selected = select_due_cards(deck, NOW, new_per_day=20)

    assert len([c for c in selected if c.reps == 0]) == 20


def test_selection_is_empty_for_fresh_deck_with_limit_zero(session):
    deck = make_deck(session)
    make_card(session, deck)

    assert select_due_cards(deck, NOW, new_per_day=0) == []


def test_interval_grows_after_consecutive_good_reviews(session):
    deck = make_deck(session)
    card = make_card(session, deck)

    first = apply_review(card, Rating.GOOD, NOW)
    second = apply_review(card, Rating.GOOD, NOW + timedelta(days=first.interval_days))

    assert second.interval_days > first.interval_days


def test_next_due_at_returns_earliest_future_card(session):
    deck = make_deck(session)
    make_card(session, deck, reps=2, state="review", stability=3.0, due_date=NOW + timedelta(days=2))
    soon = make_card(session, deck, reps=2, state="review", stability=3.0, due_date=NOW + timedelta(minutes=10))

    assert next_due_at(deck, NOW) == soon.due_date


def test_next_due_at_is_none_when_nothing_is_scheduled(session):
    deck = make_deck(session)

    assert next_due_at(deck, NOW) is None


def test_next_due_at_includes_new_cards(session):
    deck = make_deck(session)
    make_card(session, deck)

    assert next_due_at(deck, NOW) == NOW
