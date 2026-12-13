"""정답 라벨 로그 (CSV). 이상탐지 채점용이며 예지보전 시스템의 입력으로 쓰면 안 된다.

열: ts(실제 시각, 수집기의 ts와 같은 기준), sim_h(시뮬레이션 경과 시간), event, fault, severity
event: run_start(fault 열에 시나리오 이름), fault_start, progress, fault_clear, run_end
"""

import csv
from datetime import datetime
from pathlib import Path

from simulator.faults import FaultEvent


class LabelLog:
    """실행 한 번에 파일 하나."""

    def __init__(self, directory: Path, scenario: str, ts: float):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{datetime.fromtimestamp(ts):%Y%m%d_%H%M%S_%f}_{scenario}.csv"
        self._file = open(self.path, "x", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["ts", "sim_h", "event", "fault", "severity"])
        self._write(ts, 0.0, "run_start", scenario, "")

    def _write(self, ts: float, sim_s: float, event: str, fault: str, severity: str) -> None:
        self._writer.writerow([f"{ts:.3f}", f"{sim_s / 3600:.4f}", event, fault, severity])
        self._file.flush()  # 강제 종료되어도 남도록

    def write(self, ts: float, events: list[FaultEvent]) -> None:
        for e in events:
            self._write(ts, e.sim_s, e.event, e.fault, f"{e.severity:.4f}")

    def close(self, ts: float, sim_s: float) -> None:
        self._write(ts, sim_s, "run_end", "", "")
        self._file.close()
