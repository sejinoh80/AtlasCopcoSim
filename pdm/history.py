"""하루 단위 집계.

여기서 하루는 컴프레서 기준이다. 시간 배속이 60이면 실제 시각 24분이 하루가 된다.
"""

from collections.abc import Callable
from dataclasses import dataclass

from pdm.analytics import Summary

DAY_S = 86400


@dataclass(frozen=True)
class Day:
    start: float  # 실제 시각 (유닉스)
    end: float
    ago: int  # 0이 가장 최근 날
    summary: Summary | None  # 기록이 없으면 None


def recent_days(
    count: int, latest_ts: float, time_scale: float, utc_offset_s: float,
    load: Callable[[float, float, bool], Summary | None],
) -> list[Day]:
    """latest_ts가 속한 날까지 count일을 오래된 순서로.

    배속이 1이면 현지 자정이 경계다. load(start, end, completed)가 하루치를 집계하며,
    completed가 True인 날은 더 바뀌지 않으므로 호출하는 쪽에서 캐시해도 된다.
    """
    day_s = DAY_S / time_scale
    last = (latest_ts + utc_offset_s) // day_s
    days = []
    for ago in range(count - 1, -1, -1):
        start = (last - ago) * day_s - utc_offset_s
        days.append(Day(start, start + day_s, ago, load(start, start + day_s, ago > 0)))
    return days
