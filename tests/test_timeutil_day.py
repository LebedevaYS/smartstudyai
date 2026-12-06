from datetime import datetime, timedelta, timezone

import pytest

from app.timeutil import end_of_local_day


MSK = timezone(timedelta(hours=3))


def test_end_of_day_is_local_midnight_in_utc():
    utc_now = datetime(2026, 12, 6, 10, 0)

    end = end_of_local_day(utc_now, tz=MSK)

    assert end == datetime(2026, 12, 6, 21, 0)


def test_end_of_day_moves_to_next_utc_day_when_zone_is_ahead():
    utc_now = datetime(2026, 12, 6, 22, 0)

    end = end_of_local_day(utc_now, tz=MSK)

    assert end == datetime(2026, 12, 7, 21, 0)
