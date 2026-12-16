"""운전 시나리오: 공장 공기 수요와 주위 온도.

하루 주기(수요 프로필, 기온의 하루 변화) 위에 느린 변동 둘과 요일을 얹는다.
  생산량  날마다 바뀌는 공장 가동 수준 (demand.level_sd, 상대값)
  날씨    며칠에 걸친 기온 변화 (ambient.weather_sd_c)
  주말    weekend_days에는 수요가 weekend_factor배
공장마다 다른 값(평균 기온, 수요 수준, 주말 가동)은 config/variation.yaml의 site가 개체마다 정한다.
설정에 항목이 없으면 그 변동은 없다.
"""

import math

import numpy as np


class _Drift:
    """평균 0, 표준편차 sd인 1차 자기회귀 과정 (시정수 tau_s). 시작값도 같은 분포에서 뽑는다."""

    def __init__(self, sd: float, tau_s: float, rng: np.random.Generator | None):
        self.sd, self.tau_s = sd, tau_s
        self._rng = rng if sd > 0 else None
        self.value = sd * self._rng.normal() if self._rng else 0.0

    def step(self, dt: float) -> float:
        if self._rng:
            alpha = math.exp(-dt / self.tau_s)
            self.value = alpha * self.value + self.sd * math.sqrt(1 - alpha**2) * self._rng.normal()
        return self.value


class Scenario:
    def __init__(
        self, cfg: dict, rng: np.random.Generator, slow_rng: np.random.Generator | None = None,
    ):
        """rng: 수요의 빠른 변동. slow_rng: 생산량·날씨 변동 (없으면 둘 다 끈다)."""
        self.start_s = cfg["start_hour"] * 3600
        self.start_weekday = cfg.get("start_weekday", 0)
        self.demand_cfg = d = cfg["demand"]
        self.ambient_cfg = a = cfg["ambient"]
        points = sorted(d["profile"])
        self._hours = [p[0] for p in points]
        self._flows = [p[1] for p in points]
        self._scale = d.get("scale", 1.0)
        self._weekend_days = set(d.get("weekend_days", []))
        self._weekend_factor = d.get("weekend_factor", 1.0)
        self._rng = rng
        self._fluct = 0.0  # 평균 0, 표준편차 1인 1차 자기회귀 잡음
        # 생산량을 먼저, 날씨를 다음에 뽑는다 (순서를 바꾸면 같은 시드라도 값이 바뀐다)
        self._level = _Drift(d.get("level_sd", 0.0), d.get("level_tau_h", 72) * 3600, slow_rng)
        self._weather = _Drift(a.get("weather_sd_c", 0.0), a.get("weather_tau_h", 48) * 3600, slow_rng)

    def hour(self, t_s: float) -> float:
        """시뮬레이션 경과 시간 -> 하루 중 시각(0~24)."""
        return (self.start_s + t_s) / 3600 % 24

    def weekday(self, t_s: float) -> int:
        """요일. 0 월요일 ~ 6 일요일."""
        return (self.start_weekday + int((self.start_s + t_s) // 86400)) % 7

    def base_demand(self, hour: float) -> float:
        return float(np.interp(hour, self._hours, self._flows, period=24))

    def ambient(self, hour: float) -> float:
        """시각 hour의 기온. 날씨 변동은 지금 값을 더한다."""
        a = self.ambient_cfg
        phase = 2 * math.pi * (hour - a["peak_hour"]) / 24
        return a["mean_c"] + a["amplitude_c"] * math.cos(phase) + self._weather.value

    def step(self, t_s: float, dt: float) -> tuple[float, float]:
        """(공기 수요 [m³/min], 주위 온도 [°C])"""
        alpha = math.exp(-dt / self.demand_cfg["fluctuation_tau_s"])
        self._fluct = alpha * self._fluct + math.sqrt(1 - alpha**2) * self._rng.normal()
        level = 1 + self._level.step(dt)
        self._weather.step(dt)
        hour = self.hour(t_s)
        scale = self._scale * (self._weekend_factor if self.weekday(t_s) in self._weekend_days else 1.0)
        demand = self.base_demand(hour) * scale * max(level, 0.0) * (1 + self.demand_cfg["fluctuation"] * self._fluct)
        return max(demand, 0.0), self.ambient(hour)
