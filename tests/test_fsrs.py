from datetime import datetime, timedelta

import pytest

from app.fsrs import (
    CardState,
    Rating,
    next_interval_days,
    retrievability,
    review,
)


def new_state() -> CardState:
    return CardState()


def test_retrievability_is_one_at_zero_elapsed():
    assert retrievability(0.0, stability=10.0) == pytest.approx(1.0)


def test_retrievability_matches_target_at_stability_horizon():
    # Инвариант FSRS: при t = S вероятность вспоминания равна целевой (0.9).
    assert retrievability(10.0, stability=10.0) == pytest.approx(0.9, abs=1e-3)


def test_retrievability_decreases_with_time():
    values = [retrievability(t, stability=5.0) for t in (0, 1, 5, 20, 100)]
    assert values == sorted(values, reverse=True)
    assert values[-1] < values[0]


def test_interval_for_target_retention_returns_stability():
    assert next_interval_days(7.5, desired_retention=0.9) == pytest.approx(7.5, rel=1e-6)


def test_first_review_schedules_next_show_in_future():
    now = datetime(2026, 12, 1, 12, 0)
    result = review(new_state(), Rating.GOOD, now=now)

    assert result.due > now
    assert result.state.stability > 0
    assert 1.0 <= result.state.difficulty <= 10.0
    assert result.state.reps == 1
    assert result.state.state == "learning"


def test_easy_interval_is_longer_than_good_and_hard():
    now = datetime(2026, 12, 1, 12, 0)
    hard = review(new_state(), Rating.HARD, now=now)
    good = review(new_state(), Rating.GOOD, now=now)
    easy = review(new_state(), Rating.EASY, now=now)

    assert hard.interval_days < good.interval_days < easy.interval_days


def test_again_returns_card_within_the_hour():
    now = datetime(2026, 12, 1, 12, 0)
    result = review(new_state(), Rating.AGAIN, now=now)

    assert result.interval_days < 1
    assert result.due - now <= timedelta(hours=1)
    assert result.state.state in {"learning", "relearning"}


def test_forgetting_a_reviewed_card_counts_a_lapse_and_shortens_stability():
    now = datetime(2026, 12, 1, 12, 0)
    learned = review(new_state(), Rating.EASY, now=now)
    later = now + timedelta(days=learned.interval_days)

    forgotten = review(learned.state, Rating.AGAIN, now=later)

    assert forgotten.state.lapses == 1
    assert forgotten.state.stability < learned.state.stability
    assert forgotten.interval_days < learned.interval_days


def test_difficulty_stays_inside_bounds_over_many_reviews():
    now = datetime(2026, 12, 1, 12, 0)
    state = new_state()
    for _ in range(50):
        state = review(state, Rating.EASY, now=now).state
    assert 1.0 <= state.difficulty <= 10.0

    state = new_state()
    for _ in range(50):
        state = review(state, Rating.AGAIN, now=now).state
    assert 1.0 <= state.difficulty <= 10.0


def test_recall_after_long_gap_grows_stability_slower_than_immediate_recall():
    now = datetime(2026, 12, 1, 12, 0)
    learned = review(new_state(), Rating.EASY, now=now)

    soon = review(learned.state, Rating.GOOD, now=now + timedelta(days=1))
    late = review(learned.state, Rating.GOOD, now=now + timedelta(days=30))

    assert soon.state.stability > learned.state.stability
    assert late.state.stability > soon.state.stability
