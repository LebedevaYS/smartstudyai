"""Тематические кластеры и коррекция расписания по результатам теста (§4.3).

Базовый FSRS планирует каждую карточку независимо. Здесь добавлена надстройка:
карточки группируются по теме, по кластеру периодически проводится тест, и по
средней вероятности воспроизведения расписание всего кластера корректируется.

Коэффициент коррекции выводится из целевого удержания R* = 0.9:

    k = clamp(R* / p̄, 0.5, 2.0)

Если тест показал слабое знание (p̄ < 0.7), k > 1 и стабильность растёт, поэтому
карточки будут показаны раньше относительно нового, более прочного следа памяти.
Если материал переучен (p̄ > 0.95), k < 1 и интервалы сжимаются. Внутри коридора
[0.7, 0.95] расписание не меняется, чтобы не реагировать на шум.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import mean

from sqlalchemy.orm import object_session

from app.fsrs import MAX_STABILITY, MIN_STABILITY, next_interval_days, retrievability
from app.scheduling import card_state
from database import Flashcard, TopicTest

TARGET_RETENTION = 0.9
LOW_THRESHOLD = 0.7
HIGH_THRESHOLD = 0.95
MIN_COEFFICIENT = 0.5
MAX_COEFFICIENT = 2.0
DEFAULT_SAMPLE_SIZE = 5
DEFAULT_MIN_REVIEWED = 10


@dataclass(frozen=True)
class TopicTestPlan:
    topic: str
    card_ids: tuple[int, ...]
    mean_recall: float
    coefficient: float


@dataclass(frozen=True)
class CorrectionResult:
    topic: str
    mean_recall: float
    coefficient: float
    applied: bool
    cards_changed: int


def topic_of(card: Flashcard) -> str:
    return (card.topic or "").strip() or "Без темы"


def cards_in_topic(deck, topic: str) -> list[Flashcard]:
    return [card for card in deck.cards if topic_of(card) == topic]


def topics_of_deck(deck) -> list[str]:
    seen: list[str] = []
    for card in deck.cards:
        name = topic_of(card)
        if name not in seen:
            seen.append(name)
    return seen


def should_start_test(deck, topic: str, min_reviewed: int = DEFAULT_MIN_REVIEWED) -> bool:
    reviewed = [card for card in cards_in_topic(deck, topic) if (card.reps or 0) > 0]
    return len(reviewed) >= min_reviewed


def correction_coefficient(
    mean_recall: float, *, target: float = TARGET_RETENTION
) -> float:
    """Во сколько раз изменить стабильность кластера по средней вероятности."""
    if mean_recall is None:
        return 1.0
    probability = min(1.0, max(0.0, float(mean_recall)))
    if probability == 0.0:
        return MAX_COEFFICIENT
    if LOW_THRESHOLD <= probability <= HIGH_THRESHOLD:
        return 1.0
    return max(MIN_COEFFICIENT, min(MAX_COEFFICIENT, target / probability))


def plan_topic_test(
    deck,
    topic: str,
    *,
    size: int = DEFAULT_SAMPLE_SIZE,
    now: datetime | None = None,
    rng: random.Random | None = None,
) -> TopicTestPlan:
    """Выбрать карточки для тематического теста и оценить ожидаемое вспоминание."""
    now = now or datetime.utcnow()
    rng = rng or random.Random()
    cluster = cards_in_topic(deck, topic)
    reviewed = [card for card in cluster if (card.reps or 0) > 0]
    with_memory = [card for card in reviewed if (card.stability or 0.0) > 0]
    pool = with_memory or reviewed or cluster

    sample_size = min(max(1, size), len(pool)) if pool else 0
    sampled = rng.sample(pool, sample_size) if sample_size else []

    predicted = []
    for card in sampled:
        state = card_state(card)
        if state.stability <= 0:
            predicted.append(0.0)
            continue
        elapsed = (now - state.last_review).total_seconds() / 86400.0 if state.last_review else 0.0
        predicted.append(retrievability(max(0.0, elapsed), state.stability))

    expected = mean(predicted) if predicted else 0.0
    return TopicTestPlan(
        topic=topic,
        card_ids=tuple(card.id for card in sampled),
        mean_recall=round(expected, 4),
        coefficient=round(correction_coefficient(expected), 4),
    )


def apply_topic_correction(
    deck,
    topic: str,
    mean_recall: float,
    *,
    now: datetime | None = None,
    sample_size: int | None = None,
    sample_card_ids: list[int] | None = None,
) -> CorrectionResult:
    """Скорректировать стабильность кластера и пересчитать даты показа."""
    now = now or datetime.utcnow()
    coefficient = correction_coefficient(mean_recall)
    applied = coefficient != 1.0
    cluster = cards_in_topic(deck, topic)
    changed = 0

    if applied:
        for card in cluster:
            if (card.stability or 0.0) <= 0:
                continue  # новые карточки ещё не имеют следа памяти
            if (card.state or "") in {"learning", "relearning"}:
                continue  # не сбиваем цикл переучивания, у него свой показ через минуты
            stability = max(MIN_STABILITY, min(MAX_STABILITY, card.stability * coefficient))
            card.stability = stability
            card.due_date = now + timedelta(days=next_interval_days(stability, TARGET_RETENTION))
            changed += 1

    session = object_session(deck)
    if session is not None:
        session.add(
            TopicTest(
                set_id=deck.id,
                topic=topic,
                sample_size=sample_size if sample_size is not None else len(cluster),
                mean_recall=float(mean_recall),
                coefficient=coefficient,
                applied=applied,
                cards_changed=changed,
                sample_card_ids=json.dumps(sample_card_ids) if sample_card_ids else None,
                created_at=now,
            )
        )

    return CorrectionResult(
        topic=topic,
        mean_recall=float(mean_recall),
        coefficient=coefficient,
        applied=applied,
        cards_changed=changed,
    )
