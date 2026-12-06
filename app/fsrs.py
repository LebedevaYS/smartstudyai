"""Планировщик интервальных повторений на модели FSRS (DSR).

Реализация повторяет математику FSRS-5: состояние карточки описывается
стабильностью памяти S (дни) и сложностью D в диапазоне [1, 10], а вероятность
вспоминания через t дней после последнего показа считается степенной функцией

    R(t, S) = (1 + FACTOR * t / S) ** DECAY

где FACTOR = 19/81 и DECAY = -0.5. При t = S вероятность равна 0.9, поэтому
целевое удержание 0.9 означает, что интервал равен текущей стабильности.

Все 19 весов вынесены в DEFAULT_WEIGHTS: их калибруют по журналу повторений
минимизацией log-loss, стартовые значения взяты из опубликованных параметров
FSRS-5 и служат только исходной точкой.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import IntEnum

DECAY = -0.5
FACTOR = 19.0 / 81.0

DEFAULT_WEIGHTS: tuple[float, ...] = (
    0.40255,   # w0  первая стабильность при оценке «Снова»
    1.18385,   # w1  первая стабильность при «Трудно»
    3.17300,   # w2  первая стабильность при «Хорошо»
    15.69105,  # w3  первая стабильность при «Легко»
    7.19490,   # w4  базовая сложность
    0.53450,   # w5  скорость роста сложности от оценки
    1.46040,   # w6  сдвиг сложности за повтор
    0.00460,   # w7  сила возврата сложности к среднему
    1.54575,   # w8  прирост стабильности при вспоминании
    0.11920,   # w9  затухание прироста от стабильности
    1.01925,   # w10 чувствительность к вероятности вспоминания
    1.93950,   # w11 стабильность после забывания
    0.11000,   # w12 влияние сложности на забывание
    0.29605,   # w13 влияние прошлой стабильности на забывание
    2.26980,   # w14 чувствительность забывания к вероятности вспоминания
    0.23150,   # w15 штраф за оценку «Трудно»
    2.98980,   # w16 бонус за оценку «Легко»
    0.51655,   # w17 резерв FSRS-5
    0.66210,   # w18 резерв FSRS-5
)

MIN_STABILITY = 0.01
MAX_STABILITY = 36500.0
MIN_DIFFICULTY = 1.0
MAX_DIFFICULTY = 10.0
RELEARN_MINUTES = 10
MIN_REVIEW_INTERVAL_DAYS = 1.0

# Шаги обучения для нового материала: короткие показы внутри дня.
LEARNING_MINUTES = {1: 1, 2: 6, 3: 10}


class Rating(IntEnum):
    """Когнитивная оценка ответа, как в статье: G ∈ {1, 2, 3, 4}."""

    AGAIN = 1
    HARD = 2
    GOOD = 3
    EASY = 4

    @classmethod
    def parse(cls, value: int | str | "Rating") -> "Rating":
        if isinstance(value, Rating):
            return value
        if isinstance(value, int):
            return cls(value)
        text = str(value).strip().lower()
        mapping = {
            "again": cls.AGAIN, "снова": cls.AGAIN,
            "hard": cls.HARD, "трудно": cls.HARD,
            "good": cls.GOOD, "хорошо": cls.GOOD,
            "easy": cls.EASY, "легко": cls.EASY,
        }
        if text in mapping:
            return mapping[text]
        try:
            return cls(int(text))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Неизвестная оценка: {value!r}") from exc


@dataclass(frozen=True)
class CardState:
    """Состояние памяти карточки. Новые карточки создаются пустыми."""

    stability: float = 0.0
    difficulty: float = 0.0
    reps: int = 0
    lapses: int = 0
    state: str = "new"
    last_review: datetime | None = None
    learning_step: int = 0


@dataclass(frozen=True)
class ReviewResult:
    state: CardState
    due: datetime
    interval_days: float


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def retrievability(
    elapsed_days: float, stability: float, *, decay: float = DECAY, factor: float = FACTOR
) -> float:
    """Вероятность вспоминания карточки через elapsed_days после последнего показа."""
    if stability <= 0:
        return 0.0 if elapsed_days > 0 else 1.0
    elapsed = max(0.0, float(elapsed_days))
    return (1.0 + factor * elapsed / stability) ** decay


def next_interval_days(stability: float, desired_retention: float = 0.9) -> float:
    """Интервал, при котором вероятность вспоминания к моменту показа равна целевой."""
    if not 0.0 < desired_retention < 1.0:
        raise ValueError("desired_retention должен быть между 0 и 1")
    interval = stability / FACTOR * (desired_retention ** (1.0 / DECAY) - 1.0)
    return max(MIN_STABILITY, interval)


def initial_stability(rating: Rating, weights: tuple[float, ...] = DEFAULT_WEIGHTS) -> float:
    return _clamp(weights[rating.value - 1], MIN_STABILITY, MAX_STABILITY)


def initial_difficulty(rating: Rating, weights: tuple[float, ...] = DEFAULT_WEIGHTS) -> float:
    value = weights[4] - _exp(weights[5] * (rating.value - 1)) + 1.0
    return _clamp(value, MIN_DIFFICULTY, MAX_DIFFICULTY)


def _exp(value: float) -> float:
    from math import exp

    return exp(value)


def next_difficulty(
    difficulty: float, rating: Rating, weights: tuple[float, ...] = DEFAULT_WEIGHTS
) -> float:
    """Обновление сложности с возвратом к среднему (mean reversion)."""
    shifted = difficulty - weights[6] * (rating.value - 3)
    mean_reverted = weights[7] * initial_difficulty(Rating.EASY, weights) + (
        1.0 - weights[7]
    ) * shifted
    return _clamp(mean_reverted, MIN_DIFFICULTY, MAX_DIFFICULTY)


def stability_after_recall(
    stability: float,
    difficulty: float,
    recall_probability: float,
    rating: Rating,
    weights: tuple[float, ...] = DEFAULT_WEIGHTS,
) -> float:
    hard_penalty = weights[15] if rating is Rating.HARD else 1.0
    easy_bonus = weights[16] if rating is Rating.EASY else 1.0
    growth = (
        _exp(weights[8])
        * (11.0 - difficulty)
        * stability ** (-weights[9])
        * (_exp((1.0 - recall_probability) * weights[10]) - 1.0)
        * hard_penalty
        * easy_bonus
    )
    return _clamp(stability * (1.0 + growth), MIN_STABILITY, MAX_STABILITY)


def stability_after_forget(
    stability: float,
    difficulty: float,
    recall_probability: float,
    weights: tuple[float, ...] = DEFAULT_WEIGHTS,
) -> float:
    forget_stability = (
        weights[11]
        * difficulty ** (-weights[12])
        * ((stability + 1.0) ** weights[13] - 1.0)
        * _exp((1.0 - recall_probability) * weights[14])
    )
    # Забывание не может увеличить стабильность памяти.
    return _clamp(min(forget_stability, stability), MIN_STABILITY, MAX_STABILITY)


def elapsed_days_since(state: CardState, now: datetime) -> float:
    if state.last_review is None:
        return 0.0
    return max(0.0, (now - state.last_review).total_seconds() / 86400.0)


def review(
    state: CardState,
    rating: Rating | int | str,
    now: datetime,
    *,
    weights: tuple[float, ...] = DEFAULT_WEIGHTS,
    desired_retention: float = 0.9,
) -> ReviewResult:
    """Пересчитать состояние карточки после ответа пользователя."""
    rating = Rating.parse(rating)
    elapsed = elapsed_days_since(state, now)

    # Новый материал сначала закрепляется короткими показами (шаги обучения),
    # и только после выпуска начинает работать долговременная модель FSRS.
    if state.state == "new" or state.stability <= 0:
        stability = initial_stability(rating, weights)
        difficulty = initial_difficulty(rating, weights)

        if rating is Rating.EASY:
            interval = max(MIN_REVIEW_INTERVAL_DAYS, next_interval_days(stability, desired_retention))
            new_state = CardState(
                stability=stability,
                difficulty=difficulty,
                reps=state.reps + 1,
                lapses=state.lapses,
                state="review",
                last_review=now,
                learning_step=0,
            )
            return ReviewResult(new_state, now + timedelta(days=interval), interval)

        minutes = LEARNING_MINUTES[rating]
        new_state = CardState(
            stability=stability,
            difficulty=difficulty,
            reps=state.reps + 1,
            lapses=state.lapses,
            state="learning",
            last_review=now,
            learning_step=1,
        )
        return ReviewResult(new_state, now + timedelta(minutes=minutes), minutes / 1440.0)

    if state.state == "learning":
        if rating in (Rating.GOOD, Rating.EASY):
            stability = initial_stability(rating, weights)
            difficulty = initial_difficulty(rating, weights)
            interval = max(MIN_REVIEW_INTERVAL_DAYS, next_interval_days(stability, desired_retention))
            new_state = CardState(
                stability=stability,
                difficulty=difficulty,
                reps=state.reps + 1,
                lapses=state.lapses,
                state="review",
                last_review=now,
                learning_step=0,
            )
            return ReviewResult(new_state, now + timedelta(days=interval), interval)

        minutes = LEARNING_MINUTES[rating]
        new_state = CardState(
            stability=(
                initial_stability(rating, weights)
                if rating is Rating.AGAIN
                else state.stability
            ),
            difficulty=next_difficulty(state.difficulty, rating, weights),
            reps=state.reps + 1,
            lapses=state.lapses,
            state="learning",
            last_review=now,
            learning_step=1 if rating is Rating.AGAIN else max(state.learning_step or 0, 1),
        )
        return ReviewResult(new_state, now + timedelta(minutes=minutes), minutes / 1440.0)

    if state.state == "relearning":
        if rating in (Rating.GOOD, Rating.EASY):
            interval = max(MIN_REVIEW_INTERVAL_DAYS, next_interval_days(state.stability, desired_retention))
            new_state = CardState(
                stability=state.stability,
                difficulty=next_difficulty(state.difficulty, rating, weights),
                reps=state.reps + 1,
                lapses=state.lapses,
                state="review",
                last_review=now,
                learning_step=0,
            )
            return ReviewResult(new_state, now + timedelta(days=interval), interval)

        new_state = CardState(
            stability=state.stability,
            difficulty=next_difficulty(state.difficulty, rating, weights),
            reps=state.reps + 1,
            lapses=state.lapses,
            state="relearning",
            last_review=now,
            learning_step=1,
        )
        return ReviewResult(
            new_state, now + timedelta(minutes=RELEARN_MINUTES), RELEARN_MINUTES / 1440.0
        )

    recall_probability = retrievability(elapsed, state.stability)

    if rating is Rating.AGAIN:
        stability = stability_after_forget(state.stability, state.difficulty, recall_probability, weights)
        difficulty = next_difficulty(state.difficulty, rating, weights)
        new_state = CardState(
            stability=stability,
            difficulty=difficulty,
            reps=state.reps + 1,
            lapses=state.lapses + 1,
            state="relearning",
            last_review=now,
            learning_step=1,
        )
        due = now + timedelta(minutes=RELEARN_MINUTES)
        return ReviewResult(new_state, due, RELEARN_MINUTES / 1440.0)

    stability = stability_after_recall(
        state.stability, state.difficulty, recall_probability, rating, weights
    )
    difficulty = next_difficulty(state.difficulty, rating, weights)
    interval = max(MIN_REVIEW_INTERVAL_DAYS, next_interval_days(stability, desired_retention))
    new_state = CardState(
        stability=stability,
        difficulty=difficulty,
        reps=state.reps + 1,
        lapses=state.lapses,
        state="review",
        last_review=now,
        learning_step=0,
    )
    return ReviewResult(new_state, now + timedelta(days=interval), interval)


def replace_state(state: CardState, **changes) -> CardState:
    return replace(state, **changes)
