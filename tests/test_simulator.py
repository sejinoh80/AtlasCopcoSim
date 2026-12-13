import copy

import pytest

from common.config import load_yaml
from simulator.controller import FAULT_TRIP_ELEMENT_TEMP, State
from simulator.machine import Machine


def make(demand: float, **controller):
    """수요가 일정한 시나리오로 만든 기계."""
    machine_cfg = load_yaml("ga_vsd.yaml")
    machine_cfg["controller"] |= controller
    scenario = copy.deepcopy(load_yaml("scenario.yaml"))
    scenario["demand"] |= {"profile": [[0, demand]], "fluctuation": 0}
    scenario["ambient"]["amplitude_c"] = 0
    return Machine(machine_cfg, scenario, seed=1)


def run(machine, seconds):
    """지나온 상태를 순서대로(중복 없이) 돌려준다."""
    visited = []
    for _ in range(seconds):
        machine.step()
        if not visited or visited[-1] != machine.controller.state:
            visited.append(machine.controller.state)
    return visited


@pytest.mark.parametrize("demand", [2.0, 4.0, 6.0])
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
    low, high = make(2.0), make(6.0)
    run(low, 7200)
    run(high, 7200)
    a, b = low.true_values(), high.true_values()
    for name in ("motor_speed", "motor_current", "power", "fad", "element_outlet_temp", "vibration"):
        assert b[name] > a[name], name


def test_start_sequence():
    assert run(make(4.0), 600) == [State.STOPPED, State.STARTING, State.LOADED]


def test_low_demand_sleeps_and_restarts():
    m = make(0.5)
    run(m, 3600)
    visited = run(m, 3600)
    i = visited.index(State.UNLOADED)
    assert visited[i : i + 4] == [State.UNLOADED, State.SLEEP, State.STARTING, State.LOADED]


def test_sleep_reads_zero_speed():
    m = make(0.5)
    while m.controller.state is not State.SLEEP:
        m.step()
    run(m, 30)
    r = m.read_sensors()
    assert r["motor_speed"] == r["motor_current"] == r["fad"] == r["vibration"] == 0
    assert r["discharge_pressure"] > 6


def test_over_temperature_trips():
    m = make(6.0, warn_element_temp_c=55, trip_element_temp_c=60)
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
    m = make(4.0)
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
    m = make(0.5)
    while m.controller.state is not State.SLEEP:
        m.step()
    m.controller.set_run(False)
    assert run(m, 3600) == [State.STOPPED]


def test_run_command_does_not_clear_alarm():
    m = make(6.0, warn_element_temp_c=55, trip_element_temp_c=60)
    run(m, 3600)
    m.controller.set_run(False)
    m.controller.set_run(True)
    assert run(m, 60) == [State.ALARM]


def test_alarm_reset_waits_until_cool_then_needs_run_command():
    m = make(6.0)
    run(m, 3600)
    assert not m.controller.reset_alarm(60.0)  # 알람이 아니면 할 일이 없다
    m.compressor.state.element_temp = 111
    assert run(m, 1) == [State.ALARM]
    assert not m.controller.reset_alarm(105.0)
    assert m.controller.reset_alarm(104.0)
    m.compressor.state.element_temp = 70
    assert run(m, 600) == [State.STOPPED]
    assert m.controller.fault == 0
    m.controller.set_run(True)
    assert run(m, 600) == [State.STARTING, State.LOADED]
