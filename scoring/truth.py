"""정답 시점: 일괄 생성 데이터의 manifest.csv와 정답 라벨에서 실행마다 채점 기준 시점을 정한다.

채점 프로그램만 읽는다. 탐지 모델은 이 모듈을 쓰면 안 된다 (정답이 샌다).

- 고장 시작 t_start: 가장 이른 fault_start (진행률 0%)
- 고장 시점 t_fail: 어느 고장이든 진행률 100%에 도달한 때와 알람 정지(trip) 중 먼저 오는 쪽.
  진행률 100%를 "부품 교체가 필요한 시점"으로 본다. 둘 다 없으면 None (실행이 먼저 끝났다)
- 정상 구간: 실행 시작 ~ t_start (고장이 없으면 t_fail 또는 실행 끝까지)
"""

import bisect
import csv
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RunTruth:
    run_id: str
    split: str
    unit: int
    scenario: str
    run_start: float
    run_end: float
    t_start: float | None = None
    t_fail: float | None = None
    fail_reason: str = ""  # severity, trip, "" (고장 시점 전에 실행이 끝남)
    faults: set[str] = field(default_factory=set)
    # 고장별 진행률 기록 [(ts, 진행률)]. 시각 순서
    severity_log: dict[str, list[tuple[float, float]]] = field(default_factory=dict)

    @property
    def has_fault(self) -> bool:
        return self.t_start is not None

    @property
    def normal_end(self) -> float:
        """정상 구간의 끝."""
        for t in (self.t_start, self.t_fail):
            if t is not None:
                return t
        return self.run_end

    @property
    def window_end(self) -> float:
        """탐지를 인정하는 구간의 끝. 고장 시점이 없으면 실행 끝."""
        return self.t_fail if self.t_fail is not None else self.run_end

    def severity(self, ts: float) -> float:
        """시각 ts의 진행률. 고장이 여럿이면 가장 큰 값. 라벨의 1% 단위 기록을 따른다."""
        best = 0.0
        for log in self.severity_log.values():
            i = bisect.bisect_right([t for t, _ in log], ts)
            if i:
                best = max(best, log[i - 1][1])
        return best


def read_labels(path: Path, run_id: str, split: str, unit: int, scenario: str) -> RunTruth:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or rows[0]["event"] != "run_start" or rows[-1]["event"] != "run_end":
        raise ValueError(f"{path}: run_start로 시작해 run_end로 끝나야 함 (끊긴 실행?)")
    truth = RunTruth(run_id, split, unit, scenario, float(rows[0]["ts"]), float(rows[-1]["ts"]))
    fail = []  # (ts, 이유)
    for row in rows[1:-1]:
        ts, event, fault = float(row["ts"]), row["event"], row["fault"]
        if event == "fault_start":
            truth.faults.add(fault)
            truth.t_start = ts if truth.t_start is None else min(truth.t_start, ts)
            truth.severity_log.setdefault(fault, []).append((ts, 0.0))
        elif event == "progress":
            severity = float(row["severity"])
            truth.severity_log.setdefault(fault, []).append((ts, severity))
            if severity >= 1.0:
                fail.append((ts, "severity"))
        elif event == "fault_clear":  # 실시간 실행의 정비. 일괄 생성 데이터에는 없다
            truth.severity_log.setdefault(fault, []).append((ts, 0.0))
        elif event == "trip":
            fail.append((ts, "trip"))
    if fail:
        truth.t_fail, truth.fail_reason = min(fail)
    return truth


def read_batch(batch_dir: Path, split: str | None = None) -> list[RunTruth]:
    """끝난 실행의 정답. split이 None이면 전부."""
    with open(batch_dir / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "done"]
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return [
        read_labels(batch_dir / r["labels"], r["run_id"], r["split"], int(r["unit"]), r["scenario"])
        for r in rows
    ]
