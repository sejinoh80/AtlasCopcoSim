"""운전 시나리오: 공장 공기 수요와 주위 온도."""

import math

import numpy as np


class Scenario:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.start_s = cfg["start_hour"] * 3600
        self.demand_cfg = cfg["demand"]
        self.ambient_cfg = cfg["ambient"]
        points = sorted(self.demand_cfg["profile"])
        self._hours = [p[0] for p in points]
        self._flows = [p[1] for p in points]
        self._rng = rng
        self._fluct = 0.0  # 평균 0, 표준편차 1인 1차 자기회귀 잡음

    def hour(self, t_s: float) -> float:
        """시뮬레이션 경과 시간 -> 하루 중 시각(0~24)."""
        return (self.start_s + t_s) / 3600 % 24

    def base_demand(self, hour: float) -> float:
        return float(np.interp(hour, self._hours, self._flows, period=24))

    def ambient(self, hour: float) -> float:
        a = self.ambient_cfg
        phase = 2 * math.pi * (hour - a["peak_hour"]) / 24
        return a["mean_c"] + a["amplitude_c"] * math.cos(phase)

    def step(self, t_s: float, dt: float) -> tuple[float, float]:
        """(공기 수요 [m³/min], 주위 온도 [°C])"""
        alpha = math.exp(-dt / self.demand_cfg["fluctuation_tau_s"])
        self._fluct = alpha * self._fluct + math.sqrt(1 - alpha**2) * self._rng.normal()
        hour = self.hour(t_s)
        demand = self.base_demand(hour) * (1 + self.demand_cfg["fluctuation"] * self._fluct)
        return max(demand, 0.0), self.ambient(hour)
