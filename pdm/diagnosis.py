"""탐지기 결과 → 화면에 보일 고장별 상태와 알림. 그리기와 나눠 시험할 수 있게 한다.

단계: 판정 준비 중(아직 구간이 없음) → 정상 → 관찰(점수가 알람 해제 기준 이상, 알람은 아님) → 이상 징후(알람).
점수는 평활한 잔차를 기준값으로 나눈 값이며, 1을 30분 넘게 넘으면 알람이 켜진다 (config/anomaly.yaml).
"""

from dataclasses import dataclass

import pandas as pd

from common.register_map import RegisterMap
from pdm.detector import Results

FAULTS = {  # 모델의 fault 이름 → 화면 이름. 화면에 보이는 순서
    "air_filter": "에어 필터 막힘",
    "oil_filter": "오일 필터 막힘",
    "cooler": "쿨러 오염",
    "bearing": "베어링 열화",
    "oil": "오일 열화",
}
LEVELS = {  # 단계 → (화면 이름, style.css의 ov-* 이름), 급한 순서
    "alarm": ("이상 징후", "bad"),
    "watch": ("관찰", "warn"),
    "normal": ("정상", "good"),
    "ready": ("판정 준비 중", "info"),
    "none": ("판정 대상 없음", "info"),
}
RANK = {level: i for i, level in enumerate(LEVELS)}


@dataclass
class TargetStatus:
    name: str
    label: str  # 신호 이름 (차이 신호는 "a − b")
    unit: str
    fault: str
    level: str
    score: float | None = None
    measured: float | None = None  # 마지막 구간 평균
    expected: float | None = None  # 같은 운전점의 정상 예상값
    ts: float | None = None  # 마지막 구간 끝 시각
    alarm_start: float | None = None

    @property
    def diff(self) -> str:
        """정상 예상값과의 차이. 온도는 %로 말하지 않는다."""
        if self.measured is None:
            return "-"
        d = self.measured - self.expected
        text = f"{d:+.2f} {self.unit}".strip()
        if self.unit != "°C" and self.expected:
            text += f" ({d / abs(self.expected):+.0%})"
        return text


@dataclass
class FaultStatus:
    fault: str
    name: str
    level: str
    targets: list[TargetStatus]

    @property
    def main(self) -> TargetStatus | None:
        """대표 대상: 알람이면 먼저 켜진 것, 아니면 점수가 가장 높은 것."""
        if not self.targets:
            return None
        alarmed = [t for t in self.targets if t.alarm_start is not None]
        if alarmed:
            return min(alarmed, key=lambda t: t.alarm_start)
        return max(self.targets, key=lambda t: -1e9 if t.score is None else t.score)


def target_label(signal: str, regmap: RegisterMap) -> tuple[str, str]:
    names = [c.strip() for c in signal.split(" - ")]
    regs = [regmap.by_name.get(n) for n in names]
    labels = [r.label if r else n for r, n in zip(regs, names)]
    return " − ".join(labels), (regs[0].unit if regs[0] else "")


def target_status(results: Results, regmap: RegisterMap) -> list[TargetStatus]:
    latest = results.latest()
    release = results.model_cfg.get("release_ratio", 0.7)
    active = results.active.set_index("target")["start_ts"] if not results.active.empty else pd.Series(dtype=float)
    out = []
    for t in results.targets:
        label, unit = target_label(t["signal"], regmap)
        name = t["name"]
        if name not in latest.index:
            # 다른 대상은 점수가 있는데 이 대상만 없으면 신호가 없는 것이다
            level = "none" if not latest.empty else "ready"
            out.append(TargetStatus(name, label, unit, t["fault"], level))
            continue
        row = latest.loc[name]
        start = float(active[name]) if name in active.index else None
        level = "alarm" if start is not None else ("watch" if row["score"] >= release else "normal")
        out.append(TargetStatus(
            name, label, unit, t["fault"], level, float(row["score"]), float(row["measured"]),
            float(row["expected"]), float(row["ts"]), start,
        ))
    return out


def fault_status(results: Results, regmap: RegisterMap) -> list[FaultStatus]:
    targets = target_status(results, regmap)
    out = []
    for fault, name in FAULTS.items():
        mine = [t for t in targets if t.fault == fault and t.level != "none"]
        level = min((t.level for t in mine), key=RANK.get, default="none")
        out.append(FaultStatus(fault, name, level, mine))
    return out


def compressor_hours(results: Results, start: float, now: float) -> float:
    """실제 시각 차이 → 컴프레서 기준 시간 [h]."""
    return (now - start) * results.time_scale / 3600


def notices(results: Results | None, regmap: RegisterMap, now: float) -> list[tuple[str, str, str]]:
    """홈 화면 알림 카드 (종류, 제목, 설명). 알람이 켜진 고장만."""
    if results is None:
        return []
    out = []
    for f in fault_status(results, regmap):
        if f.level != "alarm":
            continue
        t = f.main
        hours = compressor_hours(results, t.alarm_start, now)
        out.append((
            "bad", f"이상 징후: {f.name} 의심",
            f"{t.label} 정상 예상 대비 {t.diff}, {hours:,.1f}시간째",
        ))
    return out
