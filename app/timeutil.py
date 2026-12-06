"""Приведение времени к местному поясу для ответов API.

В базе время хранится в UTC без таймзоны. Отдавать его пользователю как есть
нельзя: получится сдвиг на разницу часовых поясов. Поэтому все даты проходят
через эти функции и печатаются в местном времени машины.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def _to_zone(value: datetime, tz=None) -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    target = tz or datetime.now().astimezone().tzinfo
    return value.astimezone(target)


def to_local(value: datetime | None, tz=None) -> str | None:
    """UTC из базы в местное время, формат «дд.мм.гггг чч:мм»."""
    if value is None:
        return None
    return _to_zone(value, tz).strftime("%d.%m.%Y %H:%M")


def to_local_date(value: datetime | None, tz=None) -> str | None:
    """UTC из базы в местную дату, формат «дд.мм.гггг»."""
    if value is None:
        return None
    return _to_zone(value, tz).strftime("%d.%m.%Y")


def end_of_local_day(value: datetime | None = None, tz=None) -> datetime:
    """Ближайшая местная полночь, выраженная обратно в UTC без таймзоны.

    Так очередь «на сегодня» можно сравнивать с тем, что лежит в базе.
    """
    value = value or datetime.utcnow()
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    target = tz or datetime.now().astimezone().tzinfo
    local = value.astimezone(target)
    midnight = (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.astimezone(timezone.utc).replace(tzinfo=None)


def _plural(number: int, one: str, few: str, many: str) -> str:
    if number % 10 == 1 and number % 100 != 11:
        return one
    if 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14:
        return few
    return many


def human_interval(days: float) -> str:
    """Человеческая запись интервала: «10 минут», «3 часа», «3 дня»."""
    if days <= 0:
        return "меньше минуты"

    minutes = round(days * 1440)
    if minutes < 60:
        return f"{minutes} {_plural(minutes, 'минуту', 'минуты', 'минут')}"

    if days < 1:
        hours = round(days * 24)
        return f"{hours} {_plural(hours, 'час', 'часа', 'часов')}"

    whole_days = round(days)
    return f"{whole_days} {_plural(whole_days, 'день', 'дня', 'дней')}"
