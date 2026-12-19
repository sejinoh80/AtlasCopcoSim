"""탐지기 결과 → 화면에 보일 고장별 상태, 잔여 수명, 알림. 그리기와 나눠 시험할 수 있게 한다.

단계: 판정 준비 중(아직 구간이 없음) → 정상 → 관찰(점수가 알람 해제 기준 이상, 알람은 아님) → 이상 징후(알람).
점수는 평활한 잔차를 기준값으로 나눈 값이며, 1을 30분 넘게 넘으면 알람이 켜진다 (config/anomaly.yaml).
잔여 수명(RUL)은 관찰 단계(점수 0.7)부터 건강 지표의 추세로 추정한다 (config/rul.yaml, docs/rul.md).
쿨러처럼 no_estimate에 적은 고장은 탐지만 하고, 잔여 수명 자리에 예측하지 않는다고 적는다.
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


@dataclass
class HealthTarget:
    """RUL 건강 지표 하나. 화면 값 = 지표 × factor (상대값은 %로 보인다)."""

    name: str
    fault: str
    label: str
    unit: str
    factor: float
    threshold: float | None


def health_targets(results: Results, regmap: RegisterMap) -> dict[str, HealthTarget]:
    """RUL 대상별 건강 지표 이름과 단위. 클수록 고장에 가깝다."""
    by_name = {t["name"]: t.get("direction", 1) for t in results.targets}
    by_signal = {t["signal"]: t.get("direction", 1) for t in results.targets}
    out = {}
    for t in results.rul_targets:
        label, unit = target_label(t["signal"], regmap)
        direction = by_name.get(t.get("anomaly"), by_signal.get(t["signal"], 1))
        label += " 감소" if direction < 0 else " 상승"
        factor = 1.0
        if t["hi"] == "relative":
            unit, factor = "%", 100.0
        elif t["hi"] == "speed":
            label += " (최대 회전수 환산)"
        out[t["name"]] = HealthTarget(t["name"], t["fault"], label, unit, factor, t.get("threshold"))
    return out


@dataclass
class RulStatus:
    """지금 보일 잔여 수명. 시간은 컴프레서 기준 [h], due_ts는 예상 시점의 실제 시각."""

    fault: str
    name: str  # 고장 화면 이름
    target: HealthTarget
    rul_h: float
    lo_h: float
    hi_h: float
    due_ts: float
    estimate: dict  # 탐지기의 마지막 추정 (추세선 그리기용)


def rul_status(results: Results | None, regmap: RegisterMap, now: float) -> RulStatus | None:
    """추정 중이면 그 고장과 잔여 수명, 아니면 None."""
    if results is None or not results.rul_model_name:
        return None
    e = results.rul(now)
    if e is None:
        return None
    target = health_targets(results, regmap).get(e["target"]) or HealthTarget(
        e["target"], e["fault"], e["target"], "", 1.0, None)
    due = now + e["rul_h"] * 3600 / results.time_scale
    return RulStatus(e["fault"], FAULTS.get(e["fault"], e["fault"]), target, e["rul_h"], e["lo_h"], e["hi_h"], due, e)


NO_ESTIMATE_TEXT = "잔여 수명은 예측하지 않음"


def no_estimate(results: Results | None) -> list[str]:
    """탐지만 하고 잔여 수명은 예측하지 않는 고장 (config/rul.yaml의 no_estimate. 이 항목이 없는 이전 모델은 빈 목록)."""
    if results is None or not results.rul_model_name:
        return []
    return results.rul_cfg.get("no_estimate", [])


def rul_text(results: Results | None, f: FaultStatus, rul: RulStatus | None) -> str:
    """고장 하나의 잔여 수명 문구. 추정 중이면 남은 시간, 이상이 보이는데 예측하지 않는 고장이면 그 사실, 아니면 빈 문자열."""
    if rul and rul.fault == f.fault:
        return f"잔여 수명 약 {hours_text(rul.rul_h)}"
    if f.level in ("alarm", "watch") and f.fault in no_estimate(results):
        return NO_ESTIMATE_TEXT
    return ""


def hours_text(h: float) -> str:
    """잔여 수명 표시: 10시간 미만은 소수 한 자리, 이틀 넘으면 일도 함께."""
    if h <= 0:
        return "0 h (기준선 도달)"
    text = f"{h:.1f} h" if h < 10 else f"{h:,.0f} h"
    return text + (f" (약 {h / 24:.0f}일)" if h >= 48 else "")


def notices(results: Results | None, regmap: RegisterMap, now: float) -> list[tuple[str, str, str]]:
    """홈 화면 알림 카드 (종류, 제목, 설명). 알람이 켜진 고장과, 알람 전이라도 잔여 수명을 추정 중인 고장."""
    if results is None:
        return []
    rul = rul_status(results, regmap, now)
    out = []
    for f in fault_status(results, regmap):
        if f.level != "alarm":
            continue
        t = f.main
        hours = compressor_hours(results, t.alarm_start, now)
        text = f"{t.label} 정상 예상 대비 {t.diff}, {hours:,.1f}시간째"
        if left := rul_text(results, f, rul):
            text += f". {left}"
        out.append(("bad", f"이상 징후: {f.name} 의심", text))
    if rul and not any(rul.name in title for _, title, _ in out):
        out.append((
            "warn", f"잔여 수명 추정: {rul.name}",
            f"약 {hours_text(rul.rul_h)} 남음 (구간 {rul.lo_h:,.0f}~{rul.hi_h:,.0f} h), {rul.target.label} 추세",
        ))
    return out
