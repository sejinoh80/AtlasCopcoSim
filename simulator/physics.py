"""컴프레서 본체의 집중정수 모델.

정확한 열역학 해석이 아니라 신호 간 상관관계와 시간 응답을 재현하는 것이 목적이다.
"""

import math
from dataclasses import dataclass

from simulator.controller import Command
from simulator.faults import Wear

ATM_BAR = 1.013


def _lag(value: float, target: float, dt: float, tau: float) -> float:
    """1차 지연의 정확한 이산해."""
    return target + (value - target) * math.exp(-dt / tau)


@dataclass
class PlantState:
    speed: float  # rpm
    load_fraction: float  # 흡입 밸브 개도 0~1
    net_pressure: float  # 리시버 압력 bar(g)
    sump_pressure: float  # 오일 분리기 탱크 압력 bar(g)
    oil_temp: float  # 분사 오일 온도 °C
    element_temp: float  # 엘리먼트 출구 온도 °C
    valve_open: float = 0.0  # 오일 온도 조절 밸브(쿨러 쪽) 개도 0~1
    fad: float = 0.0  # m³/min
    power: float = 0.0  # kW
    running_hours: float = 0.0


class Compressor:
    def __init__(self, cfg: dict, ambient: float):
        self.cfg = cfg
        self.wear = Wear()  # 고장 주입기가 매 스텝 갱신한다
        self.state = PlantState(
            speed=0.0,
            load_fraction=0.0,
            net_pressure=cfg["pneumatic"]["initial_pressure_bar"],
            sump_pressure=0.0,
            oil_temp=ambient,
            element_temp=ambient,
            running_hours=cfg["initial_running_hours"],
        )

    def full_load_fad(self, speed: float, pressure: float) -> float:
        """흡입 밸브가 완전히 열렸을 때의 토출량 [m³/min]."""
        m = self.cfg["machine"]
        leak = m["leakage_fraction"]
        ratio = speed / m["max_speed_rpm"]
        flow = (1 + leak) * ratio - leak * pressure / m["reference_pressure_bar"]
        return m["fad_max_m3min"] * max(flow, 0.0)

    def full_load_power(self, speed: float, pressure: float) -> float:
        """흡입 밸브가 완전히 열렸을 때의 소비 전력 [kW]."""
        m, p = self.cfg["machine"], self.cfg["power"]
        ratio = speed / m["max_speed_rpm"]
        ref = m["reference_pressure_bar"]
        specific = p["specific_power_min"] * (
            1 + p["specific_power_curvature"] * (ratio - p["specific_power_opt_ratio"]) ** 2
        )
        pressure_factor = 1 + p["pressure_sensitivity"] * (pressure - ref)
        return specific * self.full_load_fad(speed, ref) * max(pressure_factor, 0.3)

    def step(self, cmd: Command, demand: float, ambient: float, dt: float) -> None:
        m, p = self.cfg["machine"], self.cfg["power"]
        th, pn = self.cfg["thermal"], self.cfg["pneumatic"]
        ref = m["reference_pressure_bar"]
        s, w = self.state, self.wear

        # 회전수, 흡입 밸브
        max_change = m["speed_ramp_rpm_s"] * dt
        s.speed += min(max(cmd.speed_rpm - s.speed, -max_change), max_change)
        running = s.speed > 0
        s.load_fraction = _lag(s.load_fraction, 1.0 if cmd.loaded else 0.0, dt, 2.0)

        # 토출량과 동력
        s.fad = self.full_load_fad(s.speed, s.net_pressure) * s.load_fraction * (1 - w.intake_loss)
        if s.fad < 1e-3:
            s.fad = 0.0
        if running:
            unload = p["unload_power_fraction"]
            s.power = self.full_load_power(s.speed, s.net_pressure) * (
                unload + (1 - unload) * s.load_fraction
            ) * (1 + w.friction)
            s.running_hours += dt / 3600
        else:
            s.power = 0.0
        shaft_heat = s.power
        s.power += p["standby_power_kw"]

        # 리시버: 공급량 - 수요량의 적분. 실제 소비는 압력에 비례해 줄어든다.
        consumption = demand * (s.net_pressure + ATM_BAR) / (ref + ATM_BAR)
        s.net_pressure += ATM_BAR * (s.fad - consumption) / 60 / pn["receiver_volume_m3"] * dt
        s.net_pressure = max(s.net_pressure, 0.0)

        # 오일 분리기 탱크
        if cmd.loaded and running:
            dp = pn["separator_dp_bar"] * (s.fad / m["fad_max_m3min"]) ** 2
            s.sump_pressure = _lag(s.sump_pressure, s.net_pressure + dp, dt, pn["sump_fill_tau_s"])
        else:
            target = pn["unload_sump_pressure_bar"] if running else 0.0
            s.sump_pressure = _lag(s.sump_pressure, target, dt, pn["sump_blowdown_tau_s"])

        # 오일: 압축열을 받아 조절 밸브와 쿨러를 거쳐 식는다. 냉각팬은 모터와 함께 돈다.
        span = th["valve_open_full_c"] - th["valve_open_start_c"]
        opening = min(max((s.oil_temp - th["valve_open_start_c"]) / span, 0.0), 1.0)
        s.valve_open = _lag(s.valve_open, opening, dt, th["valve_tau_s"])
        cooler_ua = th["cooler_ua_kw_k"] * (1 - w.cooler_loss)
        ua = th["ambient_loss_kw_k"] + (cooler_ua * s.valve_open if running else 0.0)
        s.oil_temp += (shaft_heat - ua * (s.oil_temp - ambient)) / th["heat_capacity_kj_k"] * dt

        # 엘리먼트 출구 = 분사 오일 온도 + 압축열에 의한 상승. 오일 유량은 탱크 압력의 제곱근에 비례.
        if running:
            flow_cap = th["oil_flow_capacity_kw_k"] * math.sqrt(max(s.sump_pressure, 0.5) / ref)
            flow_cap *= 1 - w.oil_flow_loss
            target = s.oil_temp + shaft_heat / flow_cap
            s.element_temp = _lag(s.element_temp, target, dt, th["element_tau_s"])
        else:
            s.element_temp = _lag(s.element_temp, s.oil_temp, dt, th["element_tau_stopped_s"])

    def signals(self) -> dict[str, float]:
        """센서 잡음이 없는 참값."""
        s, p = self.state, self.cfg["power"]
        v, m = self.cfg["vibration"], self.cfg["machine"]
        w = self.wear
        running = s.speed > 0
        current = vibration = 0.0
        if running:
            active = s.power * 1000 / (math.sqrt(3) * p["voltage_v"] * p["power_factor"])
            current = math.hypot(active, p["magnetizing_current_a"])
            vibration = (
                v["base_mm_s"]
                + (v["speed_gain_mm_s"] + w.vibration_mm_s) * (s.speed / m["max_speed_rpm"]) ** 1.5
                + v["load_gain_mm_s"] * s.load_fraction
            )
        oil_dp = self.cfg["pneumatic"]["oil_circuit_dp_bar"] + w.oil_dp_bar if running else 0.0
        return {
            "discharge_pressure": s.net_pressure,
            "element_outlet_temp": s.element_temp,
            "motor_speed": s.speed,
            "motor_current": current,
            "power": s.power,
            "oil_temp": s.oil_temp,
            "oil_pressure": max(s.sump_pressure - oil_dp, 0.0),
            "fad": s.fad,
            "vibration": vibration,
            "running_hours": math.floor(s.running_hours),
        }
