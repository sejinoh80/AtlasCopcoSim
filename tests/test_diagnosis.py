"""탐지 결과 화면: 고장별 단계, 대표 대상, 알림 문구와 순서, 알람 이력 표."""

import json
import math

import pandas as pd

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
