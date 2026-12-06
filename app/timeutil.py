"""Приведение времени к местному поясу для ответов API.

В базе время хранится в UTC без таймзоны. Отдавать его пользователю как есть
нельзя: получится сдвиг на разницу часовых поясов. Поэтому все даты проходят
через эти функции и печатаются в местном времени машины.
"""

from __future__ import annotations

from datetime import datetime, timezone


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
