"""탐지 결과 화면: 고장별 단계, 대표 대상, 알림 문구와 순서, 알람 이력 표."""

import json
import math

import pandas as pd
import pytest

from common.register_map import RegisterMap
from pdm.detector import Results
from pdm.diagnosis import FAULTS, fault_status, notices, target_status
from pdm.ui import with_anomaly
from pdm.views.diagnosis import alarm_table

REGMAP = RegisterMap.load()
TARGETS = [
    {"name": "fad", "signal": "fad", "fault": "air_filter", "direction": -1},
    {"name": "vibration", "signal": "vibration", "fault": "bearing", "direction": 1},
    {"name": "temp_gap", "signal": "element_outlet_temp - oil_temp", "fault": "oil", "direction": 1},
    {"name": "element_temp", "signal": "element_outlet_temp", "fault": "cooler", "direction": 1},
    {"name": "oil_temp", "signal": "oil_temp", "fault": "cooler", "direction": 1},
]


def results(scores: list[tuple], alarms: list[tuple] = (), scale: float = 1.0) -> Results:
    state = {
        "model_name": "m", "time_scale": repr(scale), "targets": json.dumps(TARGETS),
        "model_cfg": json.dumps({"release_ratio": 0.7}), "model_info": json.dumps({"batch": "v0"}),
    }
    return Results(
        state,
        pd.DataFrame(scores, columns=["ts", "target", "measured", "expected", "score"]),
        pd.DataFrame(alarms, columns=["start_ts", "end_ts", "fault", "target"]).astype(
            {"start_ts": float, "end_ts": float}),
    )


def test_levels_by_fault():
    r = results(
        [
            (600, "fad", 10.0, 10.0, 0.1), (1200, "fad", 9.0, 10.0, 0.8),  # 마지막 구간만 본다 → 관찰
            (1200, "vibration", 3.0, 1.0, 2.0),
            (1200, "element_temp", 80.0, 78.0, 0.2), (1200, "oil_temp", 60.0, 59.0, 0.9),
        ],
        [(900, math.nan, "bearing", "vibration")],
    )
    status = {f.fault: f for f in fault_status(r, REGMAP)}
    assert list(status) == list(FAULTS)
    assert status["air_filter"].level == "watch"
    assert status["bearing"].level == "alarm"
    assert status["cooler"].level == "watch" and status["cooler"].main.name == "oil_temp"
    assert status["oil"].level == "none"  # 점수가 없는 대상 = 신호 없음
    assert status["oil_filter"].level == "none" and status["oil_filter"].main is None  # 모델에 대상이 없음
    t = {x.name: x for x in target_status(r, REGMAP)}
    assert t["temp_gap"].label == "엘리먼트 출구 온도 − 오일 온도"
    assert t["fad"].diff == "-1.00 m³/min (-10%)"
    assert t["oil_temp"].diff == "+1.00 °C"  # 온도는 %로 말하지 않는다


def test_ready_before_first_window():
    r = results([])
    assert {f.level for f in fault_status(r, REGMAP) if f.targets} == {"ready"}
    assert notices(r, REGMAP, 0) == []
    assert notices(None, REGMAP, 0) == []


def test_notice_text_uses_compressor_hours():
    r = results([(1200, "vibration", 3.0, 1.0, 2.0)], [(600, math.nan, "bearing", "vibration")], scale=60)
    ((kind, title, text),) = notices(r, REGMAP, now=600 + 120)  # 실제 2분 = 컴프레서 2시간
    assert (kind, title) == ("bad", "이상 징후: 베어링 열화 의심")
    assert text == "진동 정상 예상 대비 +2.00 mm/s (+200%), 2.0시간째"


def test_anomaly_notices_follow_controller_alarms():
    base = [("bad", "경고·고장", ""), ("bad", "데이터 수신 끊김", ""), ("bad", "정비 초과", "")]
    new = [("bad", "이상 징후: 쿨러 오염 의심", "")]
    assert [t for _, t, _ in with_anomaly(base, new)] == [
        "경고·고장", "데이터 수신 끊김", "이상 징후: 쿨러 오염 의심", "정비 초과"]
    assert with_anomaly([], new) == new


def test_alarm_table():
    r = results(
        [(1200, "vibration", 3.0, 1.0, 2.0)],
        [(0, 3600, "bearing", "vibration"), (7200, math.nan, "cooler", "oil_temp")],
    )
    table = alarm_table(r, {"vibration": "진동", "oil_temp": "오일 온도"}, now=9000)
    assert list(table["끝"])[0] == "진행 중"  # 최근 것이 위
    assert list(table["추정 고장"]) == ["쿨러 오염", "베어링 열화"]
    assert list(table["지속 (h)"]) == [0.5, 1.0]


# --- 잔여 수명 (RUL) ----------------------------------------------------------

RUL_TARGETS = [
    {"name": "fad", "anomaly": "fad", "signal": "fad", "fault": "air_filter", "hi": "relative", "threshold": 0.12},
    {"name": "vibration", "anomaly": "vibration", "signal": "vibration", "fault": "bearing", "hi": "speed",
     "threshold": 5.0},
]


def with_rul(r: Results, estimates: list[tuple], scale: float = 1.0) -> Results:
    from pdm.detector import ESTIMATE_COLUMNS

    r.state |= {"rul_model_name": "rul", "rul_targets": json.dumps(RUL_TARGETS), "time_scale": repr(scale)}
    r.estimates = pd.DataFrame(estimates, columns=list(ESTIMATE_COLUMNS)).astype(
        {c: float for c in ESTIMATE_COLUMNS if c not in ("fault", "target")})
    return r


def test_rul_status_ages_and_withdraws():
    from pdm.diagnosis import health_targets, hours_text, rul_status

    est = (3600.0, 30.0, 20.0, 40.0, "bearing", "vibration", 50.0, 0.8, 10.0, 2.0, 0.01)
    r = with_rul(results([(3600, "vibration", 3.0, 1.0, 2.0)]), [est], scale=60)
    s = rul_status(r, REGMAP, 3600 + 60 * 5)  # 실제 5분 = 컴프레서 5시간 뒤
    assert (s.fault, s.name, s.rul_h, s.lo_h, s.hi_h) == ("bearing", "베어링 열화", 25.0, 15.0, 35.0)
    assert s.due_ts == 3600 + 300 + 25 * 60
    assert rul_status(r, REGMAP, 3600 + 60 * 100).rul_h == 0  # 0 아래로는 안 내려간다
    t = health_targets(r, REGMAP)
    assert (t["fad"].label, t["fad"].unit, t["fad"].factor) == ("토출량(FAD) 감소", "%", 100)
    assert t["vibration"].label == "진동 상승 (최대 회전수 환산)" and t["vibration"].unit == "mm/s"
    assert (hours_text(0), hours_text(3.25), hours_text(30), hours_text(72)) == (
        "0 h (기준선 도달)", "3.2 h", "30 h", "72 h (약 3일)")

    withdrawn = with_rul(results([]), [est, (7200.0, *[None] * 10)])
    assert rul_status(withdrawn, REGMAP, 7200) is None
    off = results([])  # RUL 모델 없이 탐지만 한 DB
    assert rul_status(off, REGMAP, 0) is None and notices(off, REGMAP, 0) == []


def test_rul_notices():
    est = (900.0, 30.0, 20.0, 40.0, "bearing", "vibration", 50.0, 1.0, 10.0, 2.0, 0.01)
    alarmed = with_rul(results([(900, "vibration", 3.0, 1.0, 2.0)], [(600, math.nan, "bearing", "vibration")]), [est])
    (kind, title, text), = notices(alarmed, REGMAP, 900)
    assert kind == "bad" and title == "이상 징후: 베어링 열화 의심" and text.endswith("잔여 수명 약 30 h")
    # 알람 전(관찰 단계)이라도 추정 중이면 따로 알린다
    watch = with_rul(results([(900, "fad", 9.0, 10.0, 0.8)]), [(*est[:4], "air_filter", "fad", *est[6:])])
    assert notices(watch, REGMAP, 900) == [
        ("warn", "잔여 수명 추정: 에어 필터 막힘", "약 30 h 남음 (구간 20~40 h), 토출량(FAD) 감소 추세")]


def test_no_estimate_fault_is_detected_without_rul():
    """쿨러처럼 no_estimate에 적은 고장은 이상이 보여도 남은 시간 대신 예측하지 않는다고 적는다."""
    from pdm.diagnosis import NO_ESTIMATE_TEXT, fault_status, no_estimate, rul_text

    hot = results([(900, "oil_temp", 90.0, 70.0, 2.0), (900, "fad", 9.9, 10.0, 0.1)], [(600, math.nan, "cooler", "oil_temp")])
    r = with_rul(hot, [])
    assert no_estimate(r) == []  # 이 항목이 없는 이전 모델
    assert NO_ESTIMATE_TEXT not in notices(r, REGMAP, 900)[0][2]
    r.state["rul_cfg"] = json.dumps({"no_estimate": ["cooler"]})
    by = {f.fault: f for f in fault_status(r, REGMAP)}
    assert rul_text(r, by["cooler"], None) == NO_ESTIMATE_TEXT
    assert rul_text(r, by["air_filter"], None) == ""  # 정상이면 아무 말도 하지 않는다
    (kind, title, text), = notices(r, REGMAP, 900)
    assert kind == "bad" and "쿨러 오염" in title and text.endswith(NO_ESTIMATE_TEXT)
    r.state["rul_model_name"] = ""  # RUL 모델 없이 탐지만 하면 이 문구도 없다
    assert no_estimate(r) == []


def test_trend_points_end_at_threshold():
    from pdm.diagnosis import health_targets, rul_status
    from pdm.views.diagnosis import _trend_points

    # 추세 0.01 × (운전 시간 - 10)^2, 지금 운전 40 h(지표 9), 기준선 25 → 운전 60 h에 닿는다
    targets = [dict(RUL_TARGETS[1], threshold=25.0)]
    est = (3600.0 * 40, 10.0, 5.0, 15.0, "bearing", "vibration", 40.0, 0.5, 10.0, 2.0, 0.01)
    r = with_rul(results([(3600.0 * 40, "vibration", 3.0, 1.0, 2.0)]), [est])
    r.state["rul_targets"] = json.dumps(targets)
    rows = pd.DataFrame({"ts": [3600.0 * 20, 3600.0 * 40], "target": "vibration", "value": [0.0, 9.0],
                         "run_h": [10.0, 40.0]})
    s = rul_status(r, REGMAP, 3600.0 * 40)
    tp = _trend_points(rows, health_targets(r, REGMAP)["vibration"], s.estimate, 1.0, 1000)
    assert tp["value"].iloc[0] == 0 and tp["value"].iloc[1] == pytest.approx(9.0)
    assert tp["value"].iloc[-1] == pytest.approx(25.0)  # 기준선에서 끝난다
    # 남은 운전 20 h를 가동률 0.5로 → 달력 40 h 뒤
    assert tp["ts"].iloc[-1] == pytest.approx(3600.0 * 80)
