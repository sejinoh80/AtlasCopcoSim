"""저장된 측정값에서 가동률·가용률, 에너지 지표, 이벤트, 정비 상태를 계산한다.

time_scale은 시뮬레이터의 시간 배속이다. 저장 시각은 실제 시각이므로 시간·전력량·공기량에
배속을 곱해야 컴프레서 기준 값이 된다. 실물 GA는 1이다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOADED, UNLOADED, ALARM = 2, 3, 9
MOTOR_ON = (1, 2, 3)  # 기동, 부하, 무부하


@dataclass(frozen=True)
class Summary:
    hours: float  # 기록이 있는 시간
    state_hours: dict[int, float]  # 운전 상태별 시간
    starts: int  # 모터 기동 횟수
    energy_kwh: float
    unload_energy_kwh: float
    air_m3: float

    @property
    def motor_hours(self) -> float:
        return sum(self.state_hours.get(s, 0.0) for s in MOTOR_ON)

    @property
    def running_ratio(self) -> float | None:
        """가동률: 기록 시간 중 모터가 돈 비율."""
        return self.motor_hours / self.hours if self.hours else None

    @property
    def availability(self) -> float | None:
        """가용률: 기록 시간 중 알람 정지가 아닌 비율. 슬립과 정지 명령은 가용으로 본다."""
        return 1 - self.state_hours.get(ALARM, 0.0) / self.hours if self.hours else None

    @property
    def starts_per_hour(self) -> float | None:
        return self.starts / self.hours if self.hours else None

    @property
    def specific_energy(self) -> float | None:
        """평균 비에너지 [J/l]. 1 kW/(m³/min) = 60 J/l."""
        return None if self.specific_power is None else self.specific_power * 60

    @property
    def load_ratio(self) -> float | None:
        """부하율: 모터가 돈 시간 중 부하 운전 비율."""
        return self.state_hours.get(LOADED, 0.0) / self.motor_hours if self.motor_hours else None

    @property
    def specific_power(self) -> float | None:
        """평균 비동력 [kW/(m³/min)]. 무부하·대기 전력까지 포함한다."""
        return self.energy_kwh * 60 / self.air_m3 if self.air_m3 else None


def summarize(df: pd.DataFrame, gap_s: float, time_scale: float = 1.0) -> Summary:
    """각 측정값이 다음 측정까지 유지된다고 본다. gap_s보다 긴 공백은 집계에서 뺀다."""
    dt = df["ts"].diff().shift(-1).fillna(0.0).to_numpy()
    hours = np.where(dt > gap_s, 0.0, dt) * time_scale / 3600
    state = df["state"].to_numpy()
    motor = np.isin(state, MOTOR_ON)
    energy = df["power"].to_numpy() * hours
    by_state = pd.Series(hours).groupby(state).sum()
    return Summary(
        hours=float(hours.sum()),
        state_hours={int(s): float(h) for s, h in by_state.items()},
        starts=int((motor[1:] & ~motor[:-1]).sum()),
        energy_kwh=float(energy.sum()),
        unload_energy_kwh=float(energy[state == UNLOADED].sum()),
        air_m3=float((df["fad"].to_numpy() * hours).sum() * 60),
    )


def merge(parts: list[Summary]) -> Summary:
    """여러 구간의 집계를 하나로 합친다."""
    state_hours: dict[int, float] = {}
    for p in parts:
        for state, hours in p.state_hours.items():
            state_hours[state] = state_hours.get(state, 0.0) + hours
    return Summary(
        hours=sum(p.hours for p in parts),
        state_hours=state_hours,
        starts=sum(p.starts for p in parts),
        energy_kwh=sum(p.energy_kwh for p in parts),
        unload_energy_kwh=sum(p.unload_energy_kwh for p in parts),
        air_m3=sum(p.air_m3 for p in parts),
    )


@dataclass(frozen=True)
class Service:
    name: str
    interval_h: float
    last_h: float
    remaining_h: float
    status: str  # future | due | overdue


def service_status(running_hours: float, services: list[dict], due_soon_h: float) -> list[Service]:
    """운전 시간 기준 정비 상태를 급한 순서로."""
    result = []
    for s in services:
        remaining = s["last_h"] + s["interval_h"] - running_hours
        status = "overdue" if remaining <= 0 else "due" if remaining <= due_soon_h else "future"
        result.append(Service(s["name"], s["interval_h"], s["last_h"], remaining, status))
    return sorted(result, key=lambda s: s.remaining_h)


def find_events(
    df: pd.DataFrame, gap_s: float, state_codes: dict[int, str], fault_codes: dict[int, str]
) -> pd.DataFrame:
    """상태 변화, 경고·고장, 데이터 끊김을 최신순으로. 열: ts, kind, detail"""

    def state_name(code: float) -> str:
        return state_codes.get(int(code), f"코드 {code:.0f}")

    def fault_name(code: float) -> str:
        return f"{fault_codes.get(int(code), '알 수 없는 코드')} ({code:.0f})"

    ts, state, fault = (df[c].to_numpy() for c in ("ts", "state", "fault_code"))
    events: list[tuple[float, str, str]] = []
    for i in np.flatnonzero(np.diff(ts) > gap_s):
        events.append((ts[i], "통신", f"데이터 끊김 ({ts[i + 1] - ts[i]:.0f}초)"))
    for i in np.flatnonzero(np.diff(state)):
        events.append((ts[i + 1], "운전", f"{state_name(state[i])} → {state_name(state[i + 1])}"))
    for i in np.flatnonzero(np.diff(fault)):
        before, after = fault[i], fault[i + 1]
        detail = f"발생: {fault_name(after)}" if after else f"해제: {fault_name(before)}"
        events.append((ts[i + 1], "경고·고장", detail))
    events.sort(key=lambda e: e[0], reverse=True)
    return pd.DataFrame(events, columns=["ts", "kind", "detail"])
