from datetime import datetime, timedelta, timezone

import pytest

from app.timeutil import to_local, to_local_date


MSK = timezone(timedelta(hours=3))


def test_naive_utc_is_converted_to_given_zone():
    stored = datetime(2026, 12, 6, 13, 19)

    assert to_local(stored, tz=MSK) == "06.12.2026 16:19"


def test_aware_datetime_is_converted_too():
    stored = datetime(2026, 12, 6, 13, 19, tzinfo=timezone.utc)

    assert to_local(stored, tz=MSK) == "06.12.2026 16:19"


def test_none_stays_none():
    assert to_local(None, tz=MSK) is None


def test_date_only_format_has_no_time():
    assert to_local_date(datetime(2026, 12, 6, 22, 30), tz=MSK) == "07.12.2026"


def test_utc_midnight_can_move_to_next_day_in_positive_zone():
    assert to_local(datetime(2026, 12, 6, 22, 30), tz=MSK) == "07.12.2026 01:30"
