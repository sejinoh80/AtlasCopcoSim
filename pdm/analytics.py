"""저장된 측정값에서 가동률·가용률, 에너지 지표, 이벤트, 정비 상태를 계산한다.

time_scale은 시뮬레이터의 시간 배속이다. 저장 시각은 실제 시각이므로 시간·전력량·공기량에
배속을 곱해야 컴프레서 기준 값이 된다. 실물 GA는 1이다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOADED, UNLOADED, ALARM = 2, 3, 9
MOTOR_ON = (1, 2, 3)  # 기동, 부하, 무부하
J_PER_KWH, L_PER_M3 = 3.6e6, 1000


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


def _held_hours(df: pd.DataFrame, gap_s: float, time_scale: float) -> np.ndarray:
    """각 측정값이 유지된 시간. 다음 측정까지로 보되 gap_s보다 긴 공백은 0."""
    dt = df["ts"].diff().shift(-1).fillna(0.0).to_numpy()
    return np.where(dt > gap_s, 0.0, dt) * time_scale / 3600


def summarize(df: pd.DataFrame, gap_s: float, time_scale: float = 1.0) -> Summary:
    """df 전체의 집계. 데이터가 끊긴 시간은 뺀다."""
    hours = _held_hours(df, gap_s, time_scale)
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


def bucketize(df: pd.DataFrame, gap_s: float, bucket_s: float) -> pd.DataFrame:
    """bucket_s(실제 시각)마다 가용률과 비에너지. 열: start, end, availability, specific_energy

    비율만 구하므로 시간 배속은 필요 없다. 데이터가 없는 칸은 행이 없고,
    토출이 없는 칸의 비에너지는 NaN이다.
    """
    hours = _held_hours(df, gap_s, 1.0)
    table = pd.DataFrame(
        {
            "start": df["ts"].to_numpy() // bucket_s * bucket_s,
            "hours": hours,
            "alarm": hours * (df["state"].to_numpy() == ALARM),
            "kwh": hours * df["power"].to_numpy(),
            "m3": hours * df["fad"].to_numpy() * 60,
        }
    )
    sums = table.groupby("start", as_index=False).sum()
    sums = sums[sums["hours"] > 0]
    air = sums["m3"].where(sums["m3"] > 0)
    return pd.DataFrame(
        {
            "start": sums["start"],
            "end": sums["start"] + bucket_s,
            "availability": 1 - sums["alarm"] / sums["hours"],
            "specific_energy": sums["kwh"] * J_PER_KWH / (air * L_PER_M3),
        }
    ).reset_index(drop=True)


@dataclass(frozen=True)
class Service:
    name: str
    remaining_h: float
    status: str  # future | due | overdue


def service_status(running_hours: float, services: list[dict], due_soon_h: float) -> list[Service]:
    """운전 시간 기준 정비 상태를 급한 순서로."""
    result = []
    for s in services:
        remaining = s["last_h"] + s["interval_h"] - running_hours
        status = "overdue" if remaining <= 0 else "due" if remaining <= due_soon_h else "future"
        result.append(Service(s["name"], remaining, status))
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
