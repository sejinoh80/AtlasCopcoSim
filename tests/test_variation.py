import copy

import pytest

from common.config import load_yaml
from simulator.controller import FAULT_NONE, State
from simulator.machine import Machine
from simulator.variation import CLIP_SIGMA, apply_shift, make_site, make_unit

BASE = load_yaml("ga_vsd.yaml")
VAR = load_yaml("variation.yaml")
SCENARIO = load_yaml("scenario.yaml")


def value(cfg: dict, path: str):
    for key in path.split("."):
        cfg = cfg[key]
    return cfg


def test_no_unit_is_the_reference_machine():
    cfg, drawn = make_unit(BASE, VAR, None)
    assert cfg is BASE and drawn == {"unit": None}


def test_same_unit_is_the_same_machine_and_base_is_untouched():
    before = copy.deepcopy(BASE)
    a, b = make_unit(BASE, VAR, 3), make_unit(BASE, VAR, 3)
    assert a == b
    assert BASE == before
    assert make_unit(BASE, VAR, 4)[0] != a[0]


@pytest.mark.parametrize("unit", range(20))
def test_values_stay_in_range(unit):
    cfg, drawn = make_unit(BASE, VAR, unit)
    for path, spec in VAR["parameters"].items():
        base, got = value(BASE, path), value(cfg, path)
        assert drawn["parameters"][path] == {"base": base, "value": got}
        (kind, arg), = spec.items()
        if kind == "rel":
            assert abs(got / base - 1) <= CLIP_SIGMA * arg + 1e-9, path
        elif kind == "abs":
            assert abs(got - base) <= CLIP_SIGMA * arg + 1e-9, path
        else:
            assert arg[0] - 0.5 <= got <= arg[1] + 0.5, path  # 정수 항목은 반올림한다
    assert isinstance(cfg["initial_running_hours"], int)
    for name, spec in cfg["sensors"].items():
        ratio = spec["noise"] / BASE["sensors"][name]["noise"]
        assert abs(ratio - 1) <= CLIP_SIGMA * VAR["sensors"]["noise_rel"] + 1e-9
        sd = VAR["sensors"]["offset"].get(name, 0.0)
        assert abs(spec["offset"]) <= CLIP_SIGMA * sd
        assert drawn["sensors"][name] == {"noise": spec["noise"], "offset": spec["offset"]}


def test_units_actually_differ():
    """여러 개체를 뽑으면 항목마다 값이 퍼져 있다."""
    units = [make_unit(BASE, VAR, u)[0] for u in range(20)]
    for path in VAR["parameters"]:
        assert len({value(cfg, path) for cfg in units}) > 10, path
    for name in VAR["sensors"]["offset"]:
        assert len({cfg["sensors"][name]["offset"] for cfg in units}) > 10, name


def test_adding_an_item_keeps_other_values():
    fewer = copy.deepcopy(VAR)
    del fewer["parameters"]["machine.fad_max_m3min"]
    a, b = make_unit(BASE, VAR, 5)[0], make_unit(BASE, fewer, 5)[0]
    assert a["thermal"] == b["thermal"] and a["sensors"] == b["sensors"]
    assert b["machine"]["fad_max_m3min"] == BASE["machine"]["fad_max_m3min"]


@pytest.mark.parametrize(
    "change",
    [
        {"parameters": {"machine.no_such": {"rel": 0.1}}},
        {"parameters": {"machine": {"rel": 0.1}}},  # 숫자가 아닌 항목
        {"parameters": {"machine.fad_max_m3min": {"rel": 0.6}}},  # 음수가 될 수 있다
        {"parameters": {"machine.fad_max_m3min": {"rel": 0.1, "abs": 0.1}}},
        {"parameters": {"machine.fad_max_m3min": {"range": [2, 1]}}},
        {"parameters": {"machine.fad_max_m3min": {"normal": 0.1}}},
        {"sensors": {"noise_rel": 0.2, "offset": {"no_such": 1}}},
        {"sensors": {"noise_rel": 0.7, "offset": {}}},
    ],
)
def test_bad_variation_is_rejected(change):
    with pytest.raises(ValueError):
        make_unit(BASE, VAR | change, 0)
    with pytest.raises(ValueError):
        make_unit(BASE, VAR, -1)


def test_sensor_offset_shifts_readings():
    cfg, _ = make_unit(BASE, VAR, 2)
    for spec in cfg["sensors"].values():
        spec["noise"] = 0.0
    m = Machine(cfg, load_yaml("scenario.yaml"), seed=1)
    for _ in range(1800):
        m.step()
    true, read = m.true_values(), m.read_sensors()
    for name, spec in cfg["sensors"].items():
        assert read[name] == pytest.approx(true[name] + spec["offset"], abs=spec["resolution"] / 2 + 1e-9)


@pytest.mark.parametrize("unit", [0, 1, 2])
def test_every_unit_runs_normally_at_peak(unit):
    """개체가 달라도 정상이면 한낮 피크 수요에서 압력을 지키고 경고가 없다."""
    scenario = copy.deepcopy(load_yaml("scenario.yaml"))
    scenario["demand"] |= {"profile": [[0, 11.9]], "fluctuation": 0, "level_sd": 0}
    scenario["ambient"] |= {"mean_c": 29, "amplitude_c": 0, "weather_sd_c": 0}
    m = Machine(make_unit(BASE, VAR, unit)[0], scenario, seed=1)
    for _ in range(4 * 3600):
        m.step()
    assert m.controller.state is State.LOADED and m.controller.fault == FAULT_NONE
    assert m.true_values()["discharge_pressure"] == pytest.approx(7.0, abs=0.05)


def test_site_follows_unit_and_base_is_untouched():
    before = copy.deepcopy(SCENARIO)
    assert make_site(SCENARIO, VAR, None) == (SCENARIO, {})
    assert make_site(SCENARIO, VAR | {"site": {}}, 3) == (SCENARIO, {})
    a, b = make_site(SCENARIO, VAR, 3), make_site(SCENARIO, VAR, 3)
    assert a == b and SCENARIO == before
    sites = [make_site(SCENARIO, VAR, u)[0] for u in range(20)]
    for path, spec in VAR["site"].items():
        got = [value(cfg, path) for cfg in sites]
        low, high = spec["range"]
        assert all(low <= g <= high for g in got), path
        assert len(set(got)) > 10 and not all(isinstance(g, int) for g in got), path


def test_site_does_not_change_the_machine():
    """공장 난수열은 기계 난수열과 따로라, site를 더해도 같은 개체 번호는 같은 기계다."""
    without = VAR | {"site": {}}
    assert make_unit(BASE, VAR, 5) == make_unit(BASE, without, 5)


def test_bad_site_is_rejected():
    with pytest.raises(ValueError):
        make_site(SCENARIO, VAR | {"site": {"ambient.no_such": {"abs": 1}}}, 0)
    with pytest.raises(ValueError):
        make_site(SCENARIO, VAR, -1)


def test_hottest_site_runs_without_warning():
    """가장 더운 공장(평균 기온 상한 + 하루 변화 상한 + 날씨 +2σ)의 피크 수요에서도 정상 기계는 경고가 없다."""
    a = SCENARIO["ambient"]
    hottest = VAR["site"]["ambient.mean_c"]["range"][1] + VAR["site"]["ambient.amplitude_c"]["range"][1]
    scenario = copy.deepcopy(SCENARIO)
    scenario["demand"] |= {"profile": [[0, 12.5]], "fluctuation": 0, "level_sd": 0}
    scenario["ambient"] |= {"mean_c": hottest + 2 * a["weather_sd_c"], "amplitude_c": 0, "weather_sd_c": 0}
    m = Machine(BASE, scenario, seed=1)
    for _ in range(4 * 3600):
        m.step()
    assert m.controller.state is State.LOADED and m.controller.fault == FAULT_NONE


def test_shift_moves_the_reference_before_unit_variation():
    before = copy.deepcopy(BASE)
    shift = {"thermal.valve_open_start_c": {"add": 20}, "vibration.base_mm_s": {"scale": 2.5}}
    shifted = apply_shift(BASE, shift)
    assert BASE == before
    assert shifted["thermal"]["valve_open_start_c"] == BASE["thermal"]["valve_open_start_c"] + 20
    assert shifted["vibration"]["base_mm_s"] == pytest.approx(BASE["vibration"]["base_mm_s"] * 2.5)
    assert apply_shift(BASE, None) == BASE
    # 개체의 흔들림은 같은 난수로 뽑되 rel은 옮긴 값 기준이다
    a, b = make_unit(BASE, VAR, 7)[0], make_unit(shifted, VAR, 7)[0]
    assert b["vibration"]["base_mm_s"] == pytest.approx(a["vibration"]["base_mm_s"] * 2.5)
    assert b["thermal"]["valve_open_start_c"] == pytest.approx(a["thermal"]["valve_open_start_c"] + 20)
    assert b["pneumatic"] == a["pneumatic"] and b["sensors"] == a["sensors"]


@pytest.mark.parametrize("shift", [
    {"thermal.no_such": {"add": 1}}, {"thermal": {"add": 1}}, {"machine.model": {"scale": 2}},
    {"vibration.base_mm_s": {"scale": 0}}, {"vibration.base_mm_s": {"scale": 2, "add": 1}}, {"vibration.base_mm_s": {"rel": 1}},
    {"vibration.base_mm_s": 2},
])
def test_bad_shift_is_rejected(shift):
    with pytest.raises(ValueError):
        apply_shift(BASE, shift)
