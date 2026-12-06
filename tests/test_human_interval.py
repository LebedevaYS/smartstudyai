import pytest

from app.timeutil import human_interval


def test_minutes_for_short_steps():
    assert human_interval(10 / 1440) == "10 минут"
    assert human_interval(1 / 1440) == "1 минуту"
    assert human_interval(6 / 1440) == "6 минут"


def test_hours_for_part_of_day():
    assert human_interval(3 / 24) == "3 часа"
    assert human_interval(1 / 24) == "1 час"


def test_days_with_russian_plural():
    assert human_interval(1.0) == "1 день"
    assert human_interval(3.17) == "3 дня"
    assert human_interval(7.0) == "7 дней"


def test_zero_is_minutes():
    assert human_interval(0.0) == "меньше минуты"
