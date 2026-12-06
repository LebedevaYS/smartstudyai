"""Связывает модель FSRS с карточками в базе: оценка ответа и выборка к повтору."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from app.fsrs import (
    DEFAULT_WEIGHTS,
    CardState,
    Rating,
    elapsed_days_since,
    review as fsrs_review,
)
from database import Flashcard, ReviewLog

NEW_CARDS_PER_DAY = 20


@dataclass(frozen=True)
class ReviewOutcome:
    due: datetime
    interval_days: float
    log: ReviewLog


def card_state(card: Flashcard) -> CardState:
    return CardState(
        stability=card.stability or 0.0,
        difficulty=card.difficulty or 0.0,
        reps=card.reps or 0,
        lapses=card.lapses or 0,
        state=card.state or "new",
        last_review=card.last_review,
        learning_step=card.learning_step or 0,
    )


def apply_review(
    card: Flashcard,
    rating: Rating | int | str,
    now: datetime | None = None,
    *,
    weights: tuple[float, ...] = DEFAULT_WEIGHTS,
    desired_retention: float = 0.9,
) -> ReviewOutcome:
    """Пересчитать карточку по FSRS и подготовить запись журнала.

    Функция меняет поля карточки в памяти, но не коммитит сессию: запись журнала
    добавляет вызывающий код, чтобы транзакция оставалась под его контролем.
    """
    now = now or datetime.utcnow()
    parsed = Rating.parse(rating)
    before = card_state(card)

    result = fsrs_review(
        before,
        parsed,
        now,
        weights=weights,
        desired_retention=desired_retention,
    )
    after = result.state

    card.stability = after.stability
    card.difficulty = after.difficulty
    card.reps = after.reps
    card.lapses = after.lapses
    card.state = after.state
    card.last_review = now
    card.due_date = result.due
    card.learning_step = after.learning_step

    log = ReviewLog(
        card_id=card.id,
        rating=int(parsed),
        reviewed_at=now,
        elapsed_days=elapsed_days_since(before, now),
        stability_before=before.stability,
        difficulty_before=before.difficulty,
        stability_after=after.stability,
        difficulty_after=after.difficulty,
        interval_days=result.interval_days,
        state_after=after.state,
    )
    return ReviewOutcome(due=result.due, interval_days=result.interval_days, log=log)


def select_due_cards(
    deck,
    now: datetime | None = None,
    new_per_day: int = NEW_CARDS_PER_DAY,
    until: datetime | None = None,
) -> list[Flashcard]:
    """Карточки к показу: просроченные плюс новые в пределах суточного лимита.

    Параметр until расширяет очередь до карточек, срок которых наступит до
    указанного момента: так пользователь может позаниматься досрочно, если
    сегодня он больше не вернётся.
    """
    now = now or datetime.utcnow()
    horizon = until or now
    due: list[Flashcard] = []
    fresh: list[Flashcard] = []

    for card in deck.cards:
        reps = card.reps or 0
        if reps == 0 and (card.state or "new") == "new":
            fresh.append(card)
        elif card.due_date is None or card.due_date <= horizon:
            due.append(card)

    due.sort(key=lambda card: card.due_date or now)
    return due + fresh[: max(0, new_per_day)]


def next_due_at(deck, now: datetime | None = None) -> datetime | None:
    """Ближайший показ в колоде, включая карточки с будущей датой.

    Нужен, чтобы интерфейс мог объяснить пустую очередь: не «всё изучено»,
    а «следующая карточка в 13:19».
    """
    now = now or datetime.utcnow()
    candidates: list[datetime] = []

    for card in deck.cards:
        reps = card.reps or 0
        if reps == 0 and (card.state or "new") == "new":
            candidates.append(now)
        elif card.due_date is not None:
            candidates.append(card.due_date)

    if not candidates:
        return None
    return min(candidates)
