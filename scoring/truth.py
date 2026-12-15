"""정답 시점: 일괄 생성 데이터의 manifest.csv와 정답 라벨에서 실행마다 채점 기준 시점을 정한다.

채점 프로그램만 읽는다. 탐지 모델은 이 모듈을 쓰면 안 된다 (정답이 샌다).

- 고장 시작 t_start: 가장 이른 fault_start (진행률 0%)
- 고장 시점 t_fail: 정의(rule)에 따라 다르다. 둘 다 없으면 None (실행이 먼저 끝났다)
  limit     실물에서 정비·고장으로 보는 때 (docs/rul.md 6-5). 다음 중 먼저 오는 쪽:
            - 고장의 실제 열화량이 한계에 닿은 때 (라벨의 limit 이벤트). 실물의 필터 차압 경고처럼 고정 한계다.
              쿨러는 빼고 본다: 오염 정도에는 실물에서 볼 한계가 없고, 대신 아래 온도 경고가 정비 시점이다
            - 컨트롤러 온도 경고(warning)가 처음 켜진 때
            - 알람 정지(trip)
  severity  (이전 정의) 어느 고장이든 진행률 100%에 도달한 때와 알람 정지 중 먼저. 영향 크기(0.8~1.2배)와 무관하게
            100%를 고장으로 봐서, 기계마다 다른 신호 크기에서 고장이 난다
  데이터셋의 기본 정의는 만들 때의 설정으로 정한다: faults.yaml의 after_full이 continue면 limit, 아니면 severity.
  v0, v0_curves에는 limit·warning 이벤트가 없어 limit 정의를 쓸 수 없다.
- 정상 구간: 실행 시작 ~ t_start (고장이 없으면 t_fail 또는 실행 끝까지)
"""

import bisect
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

RULES = ("limit", "severity")
NO_LIMIT = {"cooler"}  # limit 정의에서 열화량 한계를 보지 않는 고장 (실물에서 볼 수 없다. 온도 경고로 본다)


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
    fail_reason: str = ""  # limit, warning, trip, severity, "" (고장 시점 전에 실행이 끝남)
    faults: set[str] = field(default_factory=set)
    # 고장별 진행률 기록 [(ts, 진행률)]. 시각 순서
    severity_log: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    # 고장별 실제 열화량이 한계에 닿은 시각 (limit 이벤트. 정의와 무관하게 남긴다)
    limit_ts: dict[str, float] = field(default_factory=dict)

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


def read_labels(
    path: Path, run_id: str, split: str, unit: int, scenario: str, rule: str = "severity",
) -> RunTruth:
    if rule not in RULES:
        raise ValueError(f"고장 시점 정의는 {', '.join(RULES)} 중 하나: {rule!r}")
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
            if rule == "severity" and severity >= 1.0:
                fail.append((ts, "severity"))
        elif event == "limit":
            truth.limit_ts.setdefault(fault, ts)
            if rule == "limit" and fault not in NO_LIMIT:
                fail.append((ts, "limit"))
        elif event == "warning":
            if rule == "limit":
                fail.append((ts, "warning"))
        elif event == "fault_clear":  # 실시간 실행의 정비. 일괄 생성 데이터에는 없다
            truth.severity_log.setdefault(fault, []).append((ts, 0.0))
        elif event == "trip":
            fail.append((ts, "trip"))
    if fail:
        truth.t_fail, truth.fail_reason = min(fail)
    return truth


def batch_rule(batch_dir: Path) -> str:
    """데이터셋의 기본 고장 시점 정의: 만들 때 faults.yaml의 after_full이 continue였으면 limit."""
    sources = json.loads((batch_dir / "sources.json").read_text(encoding="utf-8"))
    return "limit" if sources["faults"].get("after_full", "hold") == "continue" else "severity"


def read_batch(batch_dir: Path, split: str | None = None, rule: str | None = None) -> list[RunTruth]:
    """끝난 실행의 정답. split이 None이면 전부. rule이 None이면 데이터셋의 기본 정의."""
    default = batch_rule(batch_dir)
    rule = rule or default
    if rule == "limit" and default != "limit":
        raise SystemExit(
            f"{batch_dir.name}은(는) after_full: hold로 만들어 limit·warning 이벤트가 없습니다. --failure severity를 쓰세요"
        )
    with open(batch_dir / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "done"]
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return [
        read_labels(batch_dir / r["labels"], r["run_id"], r["split"], int(r["unit"]), r["scenario"], rule)
        for r in rows
    ]
