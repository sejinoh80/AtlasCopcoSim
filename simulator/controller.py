"""Elektronikon 역할: 운전 시퀀스와 VSD 압력 제어."""

from dataclasses import dataclass
from enum import IntEnum


class State(IntEnum):
    STOPPED = 0
    STARTING = 1  # 기동 + 예열 (무부하 회전)
    LOADED = 2
    UNLOADED = 3
    SLEEP = 4
    ALARM = 9


FAULT_NONE = 0
FAULT_WARN_ELEMENT_TEMP = 101
FAULT_TRIP_ELEMENT_TEMP = 201


@dataclass
class Command:
    speed_rpm: float  # 목표 회전수 (0 = 모터 정지)
    loaded: bool


class Controller:
    def __init__(self, cfg: dict, min_speed: float, max_speed: float):
        self.cfg = cfg
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.setpoint = cfg["pressure_setpoint_bar"]
        self.state = State.STOPPED
        self.fault = FAULT_NONE
        self._in_state_s = 0.0
        self._integral = min_speed

    def _enter(self, state: State) -> None:
        self.state = state
        self._in_state_s = 0.0
        if state is State.LOADED:
            self._integral = self.min_speed

    def _pi(self, pressure: float, dt: float) -> float:
        error = self.setpoint - pressure
        kp = self.cfg["kp_rpm_per_bar"]
        integral = self._integral + kp / self.cfg["ti_s"] * error * dt
        out = kp * error + integral
        saturated_high = out > self.max_speed and error > 0
        saturated_low = out < self.min_speed and error < 0
        if not (saturated_high or saturated_low):  # 적분 와인드업 방지
            self._integral = min(max(integral, self.min_speed), self.max_speed)
        return min(max(out, self.min_speed), self.max_speed)

    def step(self, pressure: float, element_temp: float, oil_temp: float, dt: float) -> Command:
        c = self.cfg
        self._in_state_s += dt

        if element_temp >= c["trip_element_temp_c"] and self.state is not State.ALARM:
            self._enter(State.ALARM)
            self.fault = FAULT_TRIP_ELEMENT_TEMP
        if self.state is State.ALARM:  # 시뮬레이터를 다시 시작할 때까지 유지
            return Command(0.0, False)
        self.fault = (
            FAULT_WARN_ELEMENT_TEMP if element_temp >= c["warn_element_temp_c"] else FAULT_NONE
        )

        speed = self.min_speed
        if self.state is State.STOPPED:
            if self._in_state_s >= c["start_delay_s"]:
                self._enter(State.STARTING)
        elif self.state is State.STARTING:
            warm = oil_temp >= c["warmup_oil_temp_c"] and self._in_state_s >= c["warmup_min_s"]
            if warm or self._in_state_s >= c["warmup_max_s"]:
                self._enter(State.LOADED)
        elif self.state is State.LOADED:
            speed = self._pi(pressure, dt)
            if speed <= self.min_speed and pressure > self.setpoint + c["unload_band_bar"]:
                self._enter(State.UNLOADED)
        elif self.state is State.UNLOADED:
            if pressure < self.setpoint - c["reload_band_bar"]:
                self._enter(State.LOADED)
            elif self._in_state_s >= c["unload_max_s"]:
                self._enter(State.SLEEP)
        elif self.state is State.SLEEP:
            if pressure < self.setpoint - c["restart_band_bar"]:
                self._enter(State.STARTING)

        if self.state in (State.STOPPED, State.SLEEP):
            return Command(0.0, False)
        return Command(speed, self.state is State.LOADED)
