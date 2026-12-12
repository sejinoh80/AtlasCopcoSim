import pandas as pd
import pytest

from pdm.analytics import bucketize, find_events, service_status, summarize

STATES = {0: "정지", 1: "기동", 2: "부하", 3: "무부하", 4: "슬립"}


def frame(rows):
    """rows: (ts, state, power, fad, fault_code)"""
    return pd.DataFrame(rows, columns=["ts", "state", "power", "fad", "fault_code"]).astype(float)


def hour_of_operation():
    """부하 30분(30 kW, 5 m³/min) → 무부하 15분(6 kW) → 슬립 15분."""
    rows = []
    for t in range(3601):
        if t < 1800:
            rows.append((t, 2, 30, 5, 0))
        elif t < 2700:
            rows.append((t, 3, 6, 0, 0))
        else:
            rows.append((t, 4, 0, 0, 0))
    return frame(rows)


def test_summary_values():
    s = summarize(hour_of_operation(), gap_s=5)
    assert s.hours == pytest.approx(1)
    assert s.state_hours == pytest.approx({2: 0.5, 3: 0.25, 4: 0.25})
    assert s.running_ratio == pytest.approx(0.75)
    assert s.load_ratio == pytest.approx(2 / 3)
    assert s.energy_kwh == pytest.approx(16.5)
    assert s.unload_energy_kwh == pytest.approx(1.5)
    assert s.air_m3 == pytest.approx(150)
    assert s.specific_power == pytest.approx(6.6)


def test_time_scale_changes_totals_not_ratios():
    a = summarize(hour_of_operation(), 5)
    b = summarize(hour_of_operation(), 5, time_scale=60)
    assert b.energy_kwh == pytest.approx(60 * a.energy_kwh)
    assert b.motor_hours == pytest.approx(60 * a.motor_hours)
    assert b.running_ratio == pytest.approx(a.running_ratio)
    assert b.specific_power == pytest.approx(a.specific_power)


def test_gap_is_excluded_from_totals():
    s = summarize(frame([(0, 2, 36, 5, 0), (1, 2, 36, 5, 0), (3601, 2, 36, 5, 0)]), 5)
    assert s.hours == pytest.approx(1 / 3600)
    assert s.energy_kwh == pytest.approx(0.01)


def test_starts_counted_even_if_starting_state_was_missed():
    states = [0, 2, 3, 4, 1, 2]  # 고배속에서는 짧은 기동 상태가 폴링 사이에 지나갈 수 있다
    assert summarize(frame([(t, s, 0, 0, 0) for t, s in enumerate(states)]), 5).starts == 2


def test_no_ratio_without_data():
    s = summarize(frame([(0, 0, 0, 0, 0)]), 5)
    assert s.running_ratio is s.load_ratio is s.specific_power is None


def test_events_newest_first():
    df = frame([(0, 2, 0, 0, 0), (1, 2, 0, 0, 101), (2, 2, 0, 0, 0), (32, 3, 0, 0, 0)])
    events = find_events(df, 5, STATES, {101: "온도 높음"})
    assert list(events.itertuples(index=False, name=None)) == [
        (32, "운전", "부하 → 무부하"),
        (2, "통신", "데이터 끊김 (30초)"),
        (2, "경고·고장", "해제: 온도 높음 (101)"),
        (1, "경고·고장", "발생: 온도 높음 (101)"),
    ]


def test_no_events():
    assert find_events(frame([(0, 2, 0, 0, 0), (1, 2, 0, 0, 0)]), 5, STATES, {}).empty


def test_availability_only_drops_for_alarm():
    # 부하 → 정지(명령) → 슬립 → 알람이 각각 1/4
    states = [2] * 10 + [0] * 10 + [4] * 10 + [9] * 11
    s = summarize(frame([(t, st, 0, 0, 0) for t, st in enumerate(states)]), 5)
    assert s.availability == pytest.approx(0.75)


def test_specific_energy_in_joule_per_litre():
    assert summarize(hour_of_operation(), 5).specific_energy == pytest.approx(6.6 * 60)


def test_buckets():
    b = bucketize(hour_of_operation(), 5, 900)
    assert list(b["start"]) == [0, 900, 1800, 2700]
    assert list(b["availability"]) == [1, 1, 1, 1]
    assert list(b["specific_energy"][:2]) == pytest.approx([360, 360])  # 30 kW / 5 m³/min
    assert b["specific_energy"][2:].isna().all()  # 토출 없음


def test_empty_bucket_is_missing():
    rows = [(t, 2, 30, 5, 0) for t in (*range(0, 10), *range(100, 110))]
    assert list(bucketize(frame(rows), 5, 10)["start"]) == [0, 100]


def test_service_status():
    services = [
        {"name": "a", "interval_h": 4000, "last_h": 10000},
        {"name": "b", "interval_h": 4000, "last_h": 8300},
        {"name": "c", "interval_h": 4000, "last_h": 8000},
    ]
    result = service_status(12000, services, 500)
    assert [(s.name, s.remaining_h, s.status) for s in result] == [
        ("c", 0, "overdue"), ("b", 300, "due"), ("a", 2000, "future"),
    ]
