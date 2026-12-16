import copy

import numpy as np
import pytest

from common.config import load_yaml
from simulator.controller import FAULT_TRIP_ELEMENT_TEMP, State
from simulator.machine import Machine, run_streams
from simulator.physics import Compressor
from simulator.scenario import Scenario


def make(demand: float, **controller):
    """수요가 일정한 시나리오로 만든 기계."""
    machine_cfg = load_yaml("ga_vsd.yaml")
    machine_cfg["controller"] |= controller
    scenario = copy.deepcopy(load_yaml("scenario.yaml"))
    scenario["demand"] |= {"profile": [[0, demand]], "fluctuation": 0, "level_sd": 0}
    scenario["ambient"] |= {"amplitude_c": 0, "weather_sd_c": 0}
    return Machine(machine_cfg, scenario, seed=1)


def run(machine, seconds):
    """지나온 상태를 순서대로(중복 없이) 돌려준다."""
    visited = []
    for _ in range(seconds):
        machine.step()
        if not visited or visited[-1] != machine.controller.state:
            visited.append(machine.controller.state)
    return visited


# GA75VSD+ 공랭식 CAGI 성능표: 압력 [bar(g)], (소비 전력 kW, 토출량 acfm)
DATASHEET = [
    (7.03, [(83.7, 476.4), (39.3, 218.8), (27.6, 142.9), (19.4, 87.7), (14.9, 57.3)]),
    (9.51, [(84.0, 419.1), (38.6, 179.6), (25.5, 104.5), (22.6, 87.1), (17.3, 56.7)]),
    (12.48, [(82.6, 353.5), (52.6, 214.9), (37.4, 141.3), (30.0, 105.2), (26.7, 88.5)]),
]


@pytest.mark.parametrize("pressure, points", DATASHEET)
def test_power_matches_datasheet(pressure, points):
    """보정에 쓴 7 bar 곡선뿐 아니라 다른 압력의 전력도 성능표와 5% 안에서 맞는다."""
    c = Compressor(load_yaml("ga_vsd.yaml"), 20)
    speeds = range(300, 7000)
    flows = [c.full_load_fad(n, pressure) for n in speeds]
    for power, acfm in points:
        speed = np.interp(acfm * 0.0283168, flows, speeds)
        assert c.full_load_power(speed, pressure) == pytest.approx(power, rel=0.05), acfm


def test_flow_range_matches_datasheet():
    cfg = load_yaml("ga_vsd.yaml")
    c, m = Compressor(cfg, 20), cfg["machine"]
    assert c.full_load_fad(m["min_speed_rpm"], 7.0) == pytest.approx(57.3 * 0.0283168, rel=0.01)
    assert c.full_load_fad(m["max_speed_rpm"], 7.0) == pytest.approx(476.4 * 0.0283168, rel=0.01)


@pytest.mark.parametrize("demand", [4.0, 8.0, 12.0])
def test_steady_state(demand):
    m = make(demand)
    run(m, 3 * 3600)
    before = m.true_values()
    run(m, 600)
    after = m.true_values()
    assert after["state"] == State.LOADED
    assert after["discharge_pressure"] == pytest.approx(7.0, abs=0.05)
    assert after["fad"] == pytest.approx(demand, rel=0.02)
    assert after["element_outlet_temp"] == pytest.approx(before["element_outlet_temp"], abs=0.3)
    assert 50 < after["oil_temp"] < after["element_outlet_temp"] < 90


def test_signals_rise_with_demand():
    low, high = make(4.0), make(12.0)
    run(low, 7200)
    run(high, 7200)
    a, b = low.true_values(), high.true_values()
    for name in ("motor_speed", "motor_current", "power", "fad", "element_outlet_temp", "vibration"):
        assert b[name] > a[name], name


def test_start_sequence():
    assert run(make(8.0), 600) == [State.STOPPED, State.STARTING, State.LOADED]


def test_low_demand_sleeps_and_restarts():
    m = make(1.0)
    run(m, 3600)
    visited = run(m, 3600)
    i = visited.index(State.UNLOADED)
    assert visited[i : i + 4] == [State.UNLOADED, State.SLEEP, State.STARTING, State.LOADED]


def test_sleep_reads_zero_speed():
    m = make(1.0)
    while m.controller.state is not State.SLEEP:
        m.step()
    run(m, 30)
    r = m.read_sensors()
    assert r["motor_speed"] == r["motor_current"] == r["fad"] == r["vibration"] == 0
    assert r["discharge_pressure"] > 6


def test_over_temperature_trips():
    m = make(12.0, warn_element_temp_c=55, trip_element_temp_c=60)
    run(m, 3600)
    assert m.controller.state is State.ALARM
    assert m.controller.fault == FAULT_TRIP_ELEMENT_TEMP
    assert m.true_values()["motor_speed"] == 0


def test_same_seed_is_reproducible():
    def trace():
        m = Machine(load_yaml("ga_vsd.yaml"), load_yaml("scenario.yaml"), seed=7)
        run(m, 300)
        return m.read_sensors()

    assert trace() == trace()


def test_stop_command_unloads_then_stays_stopped_until_run():
    m = make(8.0)
    run(m, 3600)
    m.controller.set_run(False)
    assert run(m, 1800) == [State.UNLOADED, State.STOPPED]
    stopped = m.true_values()
    assert stopped["motor_speed"] == stopped["fad"] == 0
    assert stopped["discharge_pressure"] < 1  # 수요가 계속되어 탱크가 빈다

    m.controller.set_run(True)
    assert run(m, 3600) == [State.STARTING, State.LOADED]
    assert m.true_values()["discharge_pressure"] == pytest.approx(7.0, abs=0.05)


def test_stop_command_while_sleeping():
    m = make(1.0)
    while m.controller.state is not State.SLEEP:
        m.step()
    m.controller.set_run(False)
    assert run(m, 3600) == [State.STOPPED]


def test_run_command_does_not_clear_alarm():
    m = make(12.0, warn_element_temp_c=55, trip_element_temp_c=60)
    run(m, 3600)
    m.controller.set_run(False)
    m.controller.set_run(True)
    assert run(m, 60) == [State.ALARM]


def test_alarm_reset_waits_until_cool_then_needs_run_command():
    m = make(12.0)
    run(m, 3600)
    assert not m.controller.reset_alarm(60.0)  # 알람이 아니면 할 일이 없다
    m.compressor.state.element_temp = 121
    assert run(m, 1) == [State.ALARM]
    assert not m.controller.reset_alarm(110.0)
    assert m.controller.reset_alarm(109.0)
    m.compressor.state.element_temp = 70
    assert run(m, 600) == [State.STOPPED]
    assert m.controller.fault == 0
    m.controller.set_run(True)
    assert run(m, 600) == [State.STARTING, State.LOADED]


def scenario_with(**demand):
    cfg = copy.deepcopy(load_yaml("scenario.yaml"))
    cfg["demand"] |= {"profile": [[0, 10.0]], "fluctuation": 0, "level_sd": 0} | demand
    cfg["ambient"] |= {"amplitude_c": 0, "weather_sd_c": 0}
    return cfg


def test_weekend_lowers_demand():
    """월요일 6시에 시작하면 닷새 뒤가 토요일이다. 주말에는 수요가 weekend_factor배다."""
    s = Scenario(scenario_with(weekend_factor=0.3, scale=0.9), np.random.default_rng(1))
    assert s.weekday(0) == 0 and s.weekday(18 * 3600) == 1
    day = 86400
    assert [s.weekday(4 * day + 17 * 3600), s.weekday(4 * day + 18 * 3600)] == [4, 5]
    assert s.step(0, 1)[0] == pytest.approx(9.0)
    assert s.step(5 * day, 1)[0] == pytest.approx(9.0 * 0.3)
    assert s.step(7 * day, 1)[0] == pytest.approx(9.0)


def test_slow_drifts_have_configured_spread():
    """생산량·날씨 변동은 설정한 표준편차로 며칠에 걸쳐 오르내린다. 난수열이 없으면 꺼진다."""
    cfg = scenario_with()
    cfg["demand"] |= {"level_sd": 0.1, "level_tau_h": 2, "weekend_days": []}
    cfg["ambient"] |= {"weather_sd_c": 3.0, "weather_tau_h": 2}
    s = Scenario(cfg, np.random.default_rng(1), np.random.default_rng(2))
    demand, ambient = np.array([s.step(t, 60) for t in range(0, 2000 * 3600, 60)]).T
    assert np.std(demand / 10.0) == pytest.approx(0.1, rel=0.15)
    assert np.std(ambient) == pytest.approx(3.0, rel=0.15)
    assert abs(np.mean(ambient) - cfg["ambient"]["mean_c"]) < 0.5
    off = Scenario(cfg, np.random.default_rng(1))
    assert off.step(0, 1) == (pytest.approx(10.0), cfg["ambient"]["mean_c"])


def test_new_random_stream_keeps_the_old_ones():
    """생산량·날씨 난수열을 더해도 수요·잡음·고장 난수열은 그대로다 (같은 시드의 이전 데이터와 맞는다)."""
    old = np.random.SeedSequence(7).spawn(3)
    new = run_streams(7)
    assert len(new) == 4
    for a, b in zip(old, new):
        assert (a.generate_state(4) == b.generate_state(4)).all()
