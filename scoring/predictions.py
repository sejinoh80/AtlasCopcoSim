"""RUL 모델이 내는 예측 형식. 모델은 이 모듈만 쓰면 된다 (정답과 무관).

실행마다 CSV 하나: data/predictions/<데이터셋>/<모델>/<run_id>.csv
    ts,rul_h,lo_h,hi_h,fault
    1767800000,52.5,40,70,bearing
    1767803600,,,,
- 한 줄은 "시각 ts에 낸 예측"이다. 다음 줄이 나올 때까지 그 예측이 이어지며, 시간이 흐른 만큼 RUL이 줄어든다
  (ts + 1시간에는 rul_h - 1). 그래서 예측이 바뀔 때만 줄을 써도 된다.
- rul_h: 고장 시점까지 남은 시간 [h]. 컴프레서 기준 달력 시간이다 (모델 안에서는 운전 시간으로 계산해도 된다).
  비워 두면 "추정 불가"이고, 그 뒤로는 예측을 거둔 것으로 본다.
- lo_h, hi_h: 예측 구간 (선택, 기본 80%). fault: 원인으로 추정한 고장 종류 (선택).
- 기계 한 대에 고장이 여럿이면 가장 짧은 RUL을 적는다.
- 예측이 한 번도 없으면 머리줄만 있는 파일을 만든다. 파일이 없으면 채점하지 않는다.
- 시각 t의 예측은 t까지의 데이터로만 내야 한다 (실물에서는 미래 데이터를 볼 수 없다).
"""

import bisect
import csv
from dataclasses import dataclass
from pathlib import Path

FIELDS = ["ts", "rul_h", "lo_h", "hi_h", "fault"]


@dataclass(frozen=True)
class Prediction:
    ts: float
    rul_h: float | None = None  # None이면 추정 불가
    lo_h: float | None = None
    hi_h: float | None = None
    fault: str = ""

    def aged(self, t: float) -> "Prediction":
        """시각 t(≥ ts)까지 이어진 예측. 흐른 시간만큼 줄이고 0 아래로는 내리지 않는다."""
        dt_h = (t - self.ts) / 3600

        def age(v: float | None) -> float | None:
            return None if v is None else max(0.0, v - dt_h)

        return Prediction(t, age(self.rul_h), age(self.lo_h), age(self.hi_h), self.fault)


def _num(text: str | None) -> float | None:
    return float(text) if text not in (None, "") else None


def _str(v: float | None) -> str:
    return "" if v is None else f"{v:.4f}"


def write_predictions(path: Path, preds: list[Prediction]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for p in preds:
            writer.writerow([f"{p.ts:.3f}", _str(p.rul_h), _str(p.lo_h), _str(p.hi_h), p.fault])


def read_predictions(path: Path) -> list[Prediction]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not set(FIELDS[:2]) <= set(reader.fieldnames):
            raise ValueError(f"{path}: 머리줄은 {','.join(FIELDS)}")
        preds = [
            Prediction(float(r["ts"]), _num(r["rul_h"]), _num(r.get("lo_h")), _num(r.get("hi_h")), r.get("fault") or "")
            for r in reader
        ]
    for p in preds:
        if p.rul_h is not None and p.rul_h < 0:
            raise ValueError(f"{path}: rul_h가 음수 ({p.ts})")
        if p.rul_h is None and (p.lo_h is not None or p.hi_h is not None):
            raise ValueError(f"{path}: rul_h 없이 구간만 있음 ({p.ts})")
        if p.lo_h is not None and p.hi_h is not None and p.lo_h > p.hi_h:
            raise ValueError(f"{path}: lo_h가 hi_h보다 큼 ({p.ts})")
    return sorted(preds, key=lambda p: p.ts)


class Timeline:
    """예측 목록을 시각별로 찾아보기 위한 도구."""

    def __init__(self, preds: list[Prediction]):
        self.preds = sorted(preds, key=lambda p: p.ts)
        self._ts = [p.ts for p in self.preds]

    def at(self, t: float) -> Prediction | None:
        """시각 t에 이어지고 있는 예측(흐른 시간 반영). 그 전에 예측이 없었거나 추정 불가면 None."""
        i = bisect.bisect_right(self._ts, t)
        if not i or self.preds[i - 1].rul_h is None:
            return None
        return self.preds[i - 1].aged(t)

    def active_h(self, start: float, end: float) -> float:
        """start ~ end 중 RUL 추정이 켜져 있던 시간 [h]."""
        total = 0.0
        for i, p in enumerate(self.preds):
            if p.rul_h is None:
                continue
            seg_end = self.preds[i + 1].ts if i + 1 < len(self.preds) else end
            total += max(0.0, min(seg_end, end) - max(p.ts, start))
        return total / 3600
