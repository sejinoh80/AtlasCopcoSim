"""정답 라벨 로그 (CSV). 이상탐지 채점용이며 예지보전 시스템의 입력으로 쓰면 안 된다.

열: ts(실제 시각, 수집기의 ts와 같은 기준), sim_h(시뮬레이션 경과 시간), event, fault, severity,
seed(난수 시드, run_start에만)
event: run_start(fault 열에 시나리오 이름), fault_start, progress, limit(실제 열화량이 한계에 닿음), fault_clear,
       warning(컨트롤러 온도 경고가 켜짐, 켜질 때마다), trip(알람 정지), run_end

같은 이름의 JSON에는 이 실행의 조건을 남긴다: 시나리오, 시드, 개체 번호와 뽑은 기계 파라미터,
고장마다 뽑은 진행 계획(시작 시각, 진행 기간, 진행 곡선, 영향 크기).
"""

import csv
import json
from datetime import datetime
from pathlib import Path

from simulator.faults import FaultEvent


class LabelLog:
    """실행 한 번에 파일 하나. run_id가 같은 측정 DB와 짝이다. 없으면 시작 시각으로 정한다."""

    def __init__(
        self, directory: Path, scenario: str, ts: float, seed: int | None = None,
        run_id: str | None = None, conditions: dict | None = None,
    ):
        directory.mkdir(parents=True, exist_ok=True)
        run_id = run_id or f"{datetime.fromtimestamp(ts):%Y%m%d_%H%M%S_%f}"
        self.path = directory / f"{run_id}_{scenario}.csv"
        self.conditions_path = self.path.with_suffix(".json")
        with open(self.conditions_path, "x", encoding="utf-8") as f:
            json.dump(
                {"run_id": run_id, "scenario": scenario, "seed": seed} | (conditions or {}),
                f, ensure_ascii=False, indent=2,
            )
        self._file = open(self.path, "x", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["ts", "sim_h", "event", "fault", "severity", "seed"])
        self._write(ts, 0.0, "run_start", scenario, "", "" if seed is None else str(seed))

    def _write(
        self, ts: float, sim_s: float, event: str, fault: str, severity: str, seed: str = ""
    ) -> None:
        self._writer.writerow([f"{ts:.3f}", f"{sim_s / 3600:.4f}", event, fault, severity, seed])
        self._file.flush()  # 강제 종료되어도 남도록

    def write(self, ts: float, events: list[FaultEvent]) -> None:
        for e in events:
            self._write(ts, e.sim_s, e.event, e.fault, f"{e.severity:.4f}")

    def mark(self, ts: float, sim_s: float, event: str) -> None:
        """고장 주입기 밖에서 생긴 이벤트. 예: warning(온도 경고), trip(온도 알람으로 정지)."""
        self._write(ts, sim_s, event, "", "")

    def close(self, ts: float, sim_s: float) -> None:
        self._write(ts, sim_s, "run_end", "", "")
        self._file.close()
