from datetime import datetime, timedelta, timezone

import pytest

from pdm.history import recent_days

KST = 9 * 3600


def test_real_time_days_start_at_local_midnight():
    tz = timezone(timedelta(hours=9))
    latest = datetime(2026, 12, 12, 1, 0, tzinfo=tz).timestamp()
    days = recent_days(3, latest, 1, KST, lambda *_: None)
    starts = [datetime.fromtimestamp(d.start, tz) for d in days]
    assert starts == [datetime(2026, 12, d, tzinfo=tz) for d in (10, 11, 12)]


def test_time_scale_shortens_day():
    calls = []
    days = recent_days(30, 1_000_000.0, 60, KST, lambda *a: calls.append(a))
    assert all(d.end - d.start == pytest.approx(1440) for d in days)
    assert all(a.end == pytest.approx(b.start) for a, b in zip(days, days[1:]))
    assert days[-1].start <= 1_000_000 < days[-1].end
    assert [c[2] for c in calls] == [True] * 29 + [False]  # 마지막 날만 진행 중
