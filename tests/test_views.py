import xml.etree.ElementTree as ET

import pandas as pd
import pytest

from common.config import load_yaml
from common.register_map import RegisterMap
from pdm.analytics import Service, Summary
from pdm.ui import energy_grade, notices, uptime_grade
from pdm.views.home import plant_svg
from pdm.views.reports import measurement_table, to_csv
from tests.test_register_map import VALUES

CFG = load_yaml("pdm.yaml")["home"]
HEALTHY = VALUES | {"fault_code": 0}


def summary(**kw):
    base = dict(hours=10, state_hours={2: 10.0}, starts=1, energy_kwh=100,
                unload_energy_kwh=0, air_m3=1000)  # 360 J/l
    return Summary(**(base | kw))


def titles(values=HEALTHY, age=1, s=None, services=()):
    items = notices(pd.Series(values), age, s or summary(), list(services), CFG, {})
    return [title for _, title, _ in items]


def test_no_problem():
    assert titles() == []


def test_every_problem_in_order_of_urgency():
    services = [Service("a", 100, 0, -1, "overdue"), Service("b", 100, 0, 10, "due")]
    bad = summary(starts=100, energy_kwh=200)
    assert titles(VALUES, 60, bad, services) == [
        "경고·고장", "데이터 수신 끊김", "정비 초과", "정비 시기 도래",
        "기동이 잦습니다", "에너지 효율 개선 여지",
    ]


def test_starts_not_judged_on_short_record():
    assert titles(s=summary(hours=0.1, starts=2)) == []


@pytest.mark.parametrize("pct, label", [(97.9, "낮음"), (98, "양호"), (99, "최적")])
def test_uptime_grade(pct, label):
    assert uptime_grade(pct, {"good": 98, "optimal": 99}).label == label


@pytest.mark.parametrize("value, label", [(370, "최적"), (420, "양호"), (421, "낮음")])
def test_energy_grade(value, label):
    assert energy_grade(value, {"optimal": 370, "good": 420}).label == label


@pytest.mark.parametrize("state", [0, 2, 9, 77])
def test_plant_svg_is_valid_xml(state):
    svg = plant_svg(pd.Series(VALUES | {"state": state}), RegisterMap.load())
    text = " ".join(ET.fromstring(svg).itertext())
    assert "3210 rpm" in text and "7.03 bar(g)" in text


def test_measurement_csv_opens_in_excel_with_korean_headers():
    df = pd.DataFrame([VALUES | {"ts": 0.5}])
    table = measurement_table(df, RegisterMap.load())
    assert table["토출 압력 (bar(g))"][0] == 7.03
    assert table["운전 상태 이름"][0] == "부하"
    assert to_csv(table).startswith(b"\xef\xbb\xbf")
