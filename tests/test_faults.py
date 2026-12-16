import copy
import csv
import re

import json

import numpy as np
import pytest

from common.config import ROOT, load_yaml
from common.fault_panel import FaultPanel
from simulator.controller import (
    FAULT_NONE,
    FAULT_TRIP_ELEMENT_TEMP,
    FAULT_WARN_ELEMENT_TEMP,
    State,
)
from simulator.faults import CURVES, GIVE_UP_RATIO, MAX_SEVERITY, FaultInjector, Wear, progress
from simulator.labels import LabelLog
from simulator.machine import Machine
from simulator.main import fault_status

# 대부분의 시험은 "진행률 100%의 영향"을 본다. 100% 뒤에도 열화가 계속되는 경우(continue)는 따로 시험한다
CFG = load_yaml("faults.yaml") | {"after_full": "hold"}


def injector(*specs: dict, seed: int | None = None, after_full: str = "hold") -> FaultInjector:
    cfg = CFG | {"scenarios": {"t": list(specs)}, "after_full": after_full}
    return FaultInjector(cfg, "t", np.random.default_rng(seed))


def steady(fault: str | None, demand: float = 8.0, hours: int = 3, ambient: float = 24) -> Machine:
    """일정한 수요에서 고장이 처음부터 100% 진행된 기계를 정상상태까지 돌린다."""
    scenario = copy.deepcopy(load_yaml("scenario.yaml"))
    scenario["demand"] |= {"profile": [[0, demand]], "fluctuation": 0, "level_sd": 0}
    scenario["ambient"] |= {"mean_c": ambient, "amplitude_c": 0, "weather_sd_c": 0}
    faults = injector({"fault": fault, "start_h": 0, "duration_h": 0.01}) if fault else None
    m = Machine(load_yaml("ga_vsd.yaml"), scenario, seed=1, faults=faults)
    for _ in range(hours * 3600):
        m.step()
    return m


@pytest.mark.parametrize("name", CFG["scenarios"])
def test_configured_scenarios_load(name):
    faults = FaultInjector(CFG, name)
    assert faults.step(0.0, True, 1.0) == Wear(**{k: 0.0 for f in faults.faults for k in CFG["effects"][f]})


def test_bad_scenarios_are_rejected():
    spec = {"fault": "cooler", "start_h": 0, "duration_h": 1}
    with pytest.raises(ValueError):
        FaultInjector(CFG, "없는 이름")
    with pytest.raises(ValueError):
        injector(spec, spec)
    with pytest.raises(ValueError):
        injector(spec | {"duration_h": 0})
    with pytest.raises(ValueError):
        injector(spec | {"duration_h": [0, 0]})
    for bad in ({"start_h": [5, 1]}, {"start_h": [1, 2, 3]}, {"scale": -1}, {"speed": 2}):
        with pytest.raises(ValueError):
            injector(spec | bad)


def test_ranges_are_drawn_per_run():
    spec = {"fault": "cooler", "start_h": [10, 20], "duration_h": [50, 100], "exponent": [1, 2],
            "scale": [0.8, 1.2]}
    plans = [injector(spec, seed=s).plan["cooler"] for s in range(30)]
    for p in plans:
        assert 10 <= p.start_h <= 20 and 50 <= p.duration_h <= 100
        assert 1 <= p.exponent <= 2 and 0.8 <= p.scale <= 1.2
    assert len({p.duration_h for p in plans}) == 30  # 실행마다 다르다
    assert injector(spec, seed=3).plan == injector(spec, seed=3).plan  # 시드가 같으면 같다
    fixed = injector({"fault": "cooler", "start_h": 1, "duration_h": 2}, seed=3).plan_dict()
    assert fixed == {"cooler": {"start_h": 1, "duration_h": 2, "exponent": 1, "scale": 1, "curve": "power"}}


@pytest.mark.parametrize("curve", CURVES)
def test_progress_curves_run_from_zero_to_one(curve):
    x = np.linspace(0, 1, 201)
    y = [progress(v, curve, 2.0, 0.6, 5.0) for v in x]
    assert y[0] == 0 and y[-1] == 1.0 and progress(1.5, curve) == 1.0
    assert all(b >= a for a, b in zip(y, y[1:]))  # 되돌아가지 않는다


def test_curve_shapes():
    # two_rate: knee 앞뒤의 기울기 비가 ratio
    slow = progress(0.2, "two_rate", knee=0.5, ratio=4) / 0.2
    fast = (progress(0.9, "two_rate", knee=0.5, ratio=4) - progress(0.6, "two_rate", knee=0.5, ratio=4)) / 0.3
    assert fast / slow == pytest.approx(4)
    # s_curve: knee 근처가 가장 가파르고, 가운데 대칭
    assert progress(0.5, "s_curve", knee=0.5) == pytest.approx(0.5)
    assert progress(0.55, "s_curve", knee=0.5) - progress(0.45, "s_curve", knee=0.5) > 0.2
    assert progress(0.1, "s_curve", knee=0.5) < 0.02


def test_curve_options_in_scenarios():
    base = {"fault": "bearing", "start_h": 1, "duration_h": 10}
    # power는 곡선 옵션 전과 같은 값을 뽑는다 (v0 데이터 재현)
    assert injector(base | {"duration_h": [5, 20]}, seed=1).plan == injector(
        base | {"duration_h": [5, 20], "curve": "power"}, seed=1).plan
    inj = injector(base | {"curve": "two_rate", "knee": [0.4, 0.8], "ratio": [3, 6]}, seed=2)
    plan = inj.plan_dict()["bearing"]
    assert plan["curve"] == "two_rate" and 0.4 <= plan["knee"] <= 0.8 and 3 <= plan["ratio"] <= 6
    assert "ratio" not in injector(base | {"curve": "s_curve"}).plan_dict()["bearing"]
    for t in range(0, 3600 + 5 * 3600, 60):  # 기간의 절반 (1시간 뒤에 시작)
        inj.step(t, True, 60.0)
    assert inj.severity("bearing") == pytest.approx(progress(0.5, "two_rate", knee=plan["knee"], ratio=plan["ratio"]))
    for bad in ({"curve": "zigzag"}, {"curve": "s_curve", "exponent": 2}, {"ratio": 3},
                {"curve": "s_curve", "ratio": 3}, {"curve": "s_curve", "knee": 1.0},
                {"curve": "two_rate", "ratio": 0.5}):
        with pytest.raises(ValueError):
            injector(base | bad)


def test_progress_after_full():
    """extend면 100% 뒤에도 같은 식으로 이어 간다. power·two_rate는 오르고 S자는 1 근처에서 멈춘다."""
    assert progress(1.2, "power", 2.0, extend=True) == pytest.approx(1.44)
    assert progress(3.0, "power", 2.0, extend=True) == MAX_SEVERITY
    slow = 1 / (0.5 + 4 * 0.5)
    assert progress(1.1, "two_rate", knee=0.5, ratio=4, extend=True) == pytest.approx(1 + 4 * slow * 0.1)
    assert 1.0 <= progress(2.0, "s_curve", knee=0.5, extend=True) < 1.01
    for curve in CURVES:  # 100%에서 이어진다
        assert progress(1.0, curve, 2.0, 0.6, 5.0, extend=True) == 1.0


def test_limit_event_and_finished():
    """실제 열화량(영향 크기 × 진행률)이 한계(영향 크기 1배의 100%)에 닿으면 limit 이벤트. 정의와 무관하게 남긴다."""
    def run(spec, after_full, hours):
        inj = injector(spec, after_full=after_full)
        limit = finished = None
        for t in range(0, int(hours * 3600), 60):
            inj.step(t, True, 60.0)
            if limit is None and any(e.event == "limit" for e in inj.pop_events()):
                limit = t / 3600
            if finished is None and inj.finished("air_filter"):
                finished = t / 3600
        return inj, limit, finished

    weak = {"fault": "air_filter", "start_h": 0, "duration_h": 1, "scale": 0.8}
    inj, limit, finished = run(weak, "hold", 3)
    assert limit is None and finished == pytest.approx(1, abs=0.02)  # 100%에서 멈춰 한계에 닿지 않는다
    assert inj.severity("air_filter") == 1.0
    inj, limit, finished = run(weak, "continue", 3)
    assert limit == pytest.approx(1.25, abs=0.02) and finished == limit  # 1/0.8 = 125%에서 한계
    assert inj.severity("air_filter") == MAX_SEVERITY

    strong = weak | {"scale": 1.2}
    _, limit, finished = run(strong, "continue", 3)
    assert limit == pytest.approx(1 / 1.2, abs=0.02)  # 100% 전에 한계
    assert finished == pytest.approx(1, abs=0.02)  # 끝내기는 100%까지 기다린다

    stuck = weak | {"curve": "s_curve"}  # S자는 1 근처에서 멈춰 영향 크기 0.8로는 못 닿는다
    _, limit, finished = run(stuck, "continue", 3)
    assert limit is None and finished == pytest.approx(GIVE_UP_RATIO, abs=0.02)

    with pytest.raises(ValueError):
        injector(weak, after_full="forever")


def test_making_one_item_a_range_keeps_other_draws():
    a = {"fault": "cooler", "start_h": [10, 20], "duration_h": 50}
    b = {"fault": "bearing", "start_h": [10, 20], "duration_h": [50, 100]}
    before = injector(a, b, seed=4).plan["bearing"]
    after = injector(a | {"exponent": [1, 3]}, b, seed=4).plan["bearing"]
    assert before == after


def test_scale_sets_final_effect_and_losses_are_capped():
    wear = injector({"fault": "bearing", "start_h": 0, "duration_h": 0.001, "scale": 0.5})
    for t in range(10):
        w = wear.step(t, True, 1.0)
    assert w.vibration_mm_s == pytest.approx(0.5 * CFG["effects"]["bearing"]["vibration_mm_s"])
    cooler = injector({"fault": "cooler", "start_h": 0, "duration_h": 0.001, "scale": 2})
    for t in range(10):
        w = cooler.step(t, True, 1.0)
    assert w.cooler_loss == 0.95


def test_progress_starts_on_time_and_only_while_running():
    inj = injector({"fault": "bearing", "start_h": 1, "duration_h": 1, "exponent": 2})
    inj.step(3599, True, 1.0)
    assert not inj.active("bearing") and inj.severity("bearing") == 0
    for t in range(3600, 5400):
        inj.step(t, True, 1.0)
    assert inj.active("bearing") and inj.severity("bearing") == pytest.approx(0.25)
    for t in range(5400, 7200):
        wear = inj.step(t, False, 1.0)  # 모터 정지 중에는 그대로
    assert inj.severity("bearing") == pytest.approx(0.25)
    assert wear.vibration_mm_s == pytest.approx(0.25 * CFG["effects"]["bearing"]["vibration_mm_s"])
    for t in range(7200, 14400):
        inj.step(t, True, 1.0)
    assert inj.severity("bearing") == 1.0


@pytest.mark.parametrize(
    "fault, changes, unchanged",
    [
        ("air_filter", {"motor_speed": 200, "power": 1.5}, ["fad", "discharge_pressure"]),
        ("oil_filter", {"oil_pressure": -1.4}, ["motor_speed", "power", "vibration"]),
        ("cooler", {"oil_temp": 5, "element_outlet_temp": 5}, ["motor_speed", "power", "vibration"]),
        ("bearing", {"vibration": 1.5}, ["motor_speed", "oil_pressure"]),
        ("oil", {"element_outlet_temp": 3}, ["motor_speed", "oil_pressure", "vibration"]),
    ],
)
def test_fault_signature(fault, changes, unchanged):
    """고장마다 정해진 신호가 움직이고, 관계없는 신호는 그대로다."""
    normal, faulty = steady(None).true_values(), steady(fault).true_values()
    for name, minimum in changes.items():
        delta = faulty[name] - normal[name]
        assert delta >= minimum if minimum > 0 else delta <= minimum, (name, delta)
    for name in unchanged:
        assert faulty[name] == pytest.approx(normal[name], rel=0.01), name


def test_severe_cooler_fouling_warns_then_trips_at_peak():
    """한낮(29 °C) 피크 수요에서 경고가 뜨고, 수요가 더 튀면 과열 정지한다. 정상이면 문제없다."""
    assert steady(None, 11.9, 6, ambient=29).controller.fault == FAULT_NONE
    warned = steady("cooler", 10.9, 6, ambient=29)
    assert warned.controller.state is State.LOADED
    assert warned.controller.fault == FAULT_WARN_ELEMENT_TEMP
    tripped = steady("cooler", 11.9, 6, ambient=29)
    assert tripped.controller.state is State.ALARM
    assert tripped.controller.fault == FAULT_TRIP_ELEMENT_TEMP


def test_normal_scenario_matches_no_injector():
    def trace(faults):
        m = Machine(load_yaml("ga_vsd.yaml"), load_yaml("scenario.yaml"), 7, faults)
        for _ in range(1800):
            m.step()
        return m.read_sensors()

    assert trace(None) == trace(FaultInjector(CFG, "normal"))


def test_label_log(tmp_path):
    inj = injector(
        {"fault": "cooler", "start_h": 1, "duration_h": 1},
        {"fault": "oil", "start_h": 100, "duration_h": 1},
    )
    labels = LabelLog(
        tmp_path / "labels", inj.scenario, 1000.0, seed=7, run_id="r1",
        conditions={"unit": 3, "faults": inj.plan_dict()},
    )
    for t in range(3 * 3600):
        inj.step(t, True, 1.0)
        labels.write(1000.0 + t, inj.pop_events())
    labels.close(1000.0 + 3 * 3600, 3 * 3600)

    with open(labels.path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert (rows[0]["event"], rows[0]["fault"]) == ("run_start", "t")
    assert labels.path.name == "r1_t.csv"
    assert [r["seed"] for r in rows] == ["7"] + [""] * (len(rows) - 1)
    assert rows[-1]["event"] == "run_end"
    body = rows[1:-1]
    assert {r["fault"] for r in body} == {"cooler"}  # 아직 시작하지 않은 고장은 기록하지 않는다
    assert body[0]["event"] == "fault_start"
    assert float(body[0]["ts"]) == 4600 and float(body[0]["sim_h"]) == 1
    severity = [float(r["severity"]) for r in body]
    assert severity == sorted(severity) and severity[-1] == 1.0
    assert 95 <= len(body) <= 102

    conditions = json.loads(labels.conditions_path.read_text("utf-8"))
    assert labels.conditions_path.name == "r1_t.json"
    assert conditions == {"run_id": "r1", "scenario": "t", "seed": 7, "unit": 3, "faults": inj.plan_dict()}


def test_switching_faults_while_running():
    inj = FaultInjector(CFG, "cooler")  # 24시간 뒤로 예약된 고장
    inj.step(100, True, 1.0)
    inj.start("bearing", 0)
    inj.start("cooler", 10)  # 예약을 대신해 지금 시작
    assert inj.severity("bearing") == 1.0
    wear = inj.step(101, True, 1.0)
    assert wear.vibration_mm_s == CFG["effects"]["bearing"]["vibration_mm_s"]
    assert inj.severity("cooler") == pytest.approx(0.1)
    inj.start("cooler", 0)  # 이미 진행 중이면 그대로
    assert inj.severity("cooler") == pytest.approx(0.1)

    inj.clear("bearing")
    inj.clear("cooler")
    inj.clear("oil")  # 켜지 않은 고장을 꺼도 문제없다
    assert inj.step(90000, True, 1.0) == Wear()  # 예약도 취소됐다
    events = [(e.event, e.fault, round(e.severity, 3)) for e in inj.pop_events()]
    assert events == [
        ("fault_start", "bearing", 1.0), ("fault_start", "cooler", 0.0), ("progress", "cooler", 0.1),
        ("limit", "bearing", 1.0), ("fault_clear", "bearing", 1.0), ("fault_clear", "cooler", 0.1),
    ]
    assert inj.pop_events() == []


def test_repair_restores_normal_signals():
    m = steady("bearing", 8.0)
    m.faults.clear("bearing")
    for _ in range(3600):
        m.step()
    normal = steady(None, 8.0).true_values()
    assert m.true_values()["vibration"] == pytest.approx(normal["vibration"], rel=0.01)


def test_fault_panel_matches_simulator():
    panel = FaultPanel.load()
    assert set(panel.faults) == set(panel.signs) == set(CFG["effects"])
    values = fault_status(panel, FaultInjector(CFG, "normal"))
    assert panel.regmap.decode(panel.regmap.encode(values)) == values


def test_pdm_does_not_touch_labels():
    """예지보전 시스템이 정답을 보면 채점이 무의미해진다."""
    allowed = {"dashboard.py", "fault_test.py"}  # 고장 시험 화면만 고장 상태를 다룬다
    for path in (ROOT / "pdm").rglob("*.py"):
        if path.name not in allowed:
            assert not re.search(r"fault_test|fault_panel", path.read_text("utf-8")), path
    for path in [*(ROOT / "pdm").rglob("*.py"), ROOT / "config" / "pdm.yaml"]:
        text = path.read_text("utf-8")
        assert not re.search(r"data/labels|label_dir|faults\.yaml|variation", text), path
