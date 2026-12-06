from datetime import datetime, timedelta

import pytest

from app.fsrs import CardState, Rating, review


NOW = datetime(2026, 12, 6, 12, 0)


def test_new_card_good_stays_in_learning_for_ten_minutes():
    result = review(CardState(), Rating.GOOD, NOW)

    assert result.state.state == "learning"
    assert result.due - NOW == timedelta(minutes=10)
    assert result.interval_days == pytest.approx(10 / 1440)


def test_new_card_hard_returns_in_six_minutes():
    result = review(CardState(), Rating.HARD, NOW)

    assert result.state.state == "learning"
    assert result.due - NOW == timedelta(minutes=6)


def test_new_card_again_returns_in_one_minute():
    result = review(CardState(), Rating.AGAIN, NOW)

    assert result.state.state == "learning"
    assert result.due - NOW == timedelta(minutes=1)


def test_new_card_easy_graduates_immediately():
    result = review(CardState(), Rating.EASY, NOW)

    assert result.state.state == "review"
    assert result.due - NOW >= timedelta(days=1)


def test_good_on_learning_card_graduates_with_initial_stability():
    first = review(CardState(), Rating.GOOD, NOW)
    graduated = review(first.state, Rating.GOOD, NOW + timedelta(minutes=10))

    assert graduated.state.state == "review"
    assert graduated.state.stability == pytest.approx(3.173, abs=1e-3)
    assert graduated.due - NOW >= timedelta(days=3)


def test_again_on_learning_card_restarts_first_step():
    first = review(CardState(), Rating.GOOD, NOW)
    repeated = review(first.state, Rating.AGAIN, NOW + timedelta(minutes=10))

    assert repeated.state.state == "learning"
    assert repeated.due - (NOW + timedelta(minutes=10)) == timedelta(minutes=1)


def test_hard_on_learning_card_stays_in_learning():
    first = review(CardState(), Rating.HARD, NOW)
    repeated = review(first.state, Rating.HARD, NOW + timedelta(minutes=6))

    assert repeated.state.state == "learning"
    assert repeated.due - (NOW + timedelta(minutes=6)) == timedelta(minutes=6)


def test_hard_on_learning_card_keeps_memory_state():
    first = review(CardState(), Rating.GOOD, NOW)
    repeated = review(first.state, Rating.HARD, NOW + timedelta(minutes=10))

    assert repeated.state.stability == pytest.approx(first.state.stability)
    assert repeated.state.learning_step == 1


def test_relearning_graduates_on_good_and_keeps_reduced_stability():
    graduated = review(CardState(), Rating.EASY, NOW)
    lapsed = review(graduated.state, Rating.AGAIN, NOW + timedelta(days=graduated.interval_days))
    finished = review(lapsed.state, Rating.GOOD, NOW + timedelta(days=graduated.interval_days, minutes=10))

    assert lapsed.state.state == "relearning"
    assert finished.state.state == "review"
    assert finished.state.stability == pytest.approx(lapsed.state.stability)
    assert finished.due > NOW + timedelta(days=graduated.interval_days)


def test_learning_step_index_is_tracked():
    first = review(CardState(), Rating.GOOD, NOW)

    assert first.state.learning_step == 1
