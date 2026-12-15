"""탐지 모델이 내는 알람 형식. 모델은 이 모듈만 쓰면 된다 (정답과 무관).

실행마다 CSV 하나: data/detections/<데이터셋>/<모델>/<run_id>.csv
    start_ts,end_ts,fault
    1767800000,1767803600,cooler
- 알람이 켜진 구간을 한 줄에 하나씩. end_ts가 비어 있으면 실행 끝까지 켜져 있다.
- fault는 모델이 추정한 고장 종류 (선택, 비워 둬도 된다).
- 알람이 한 번도 없으면 머리줄만 있는 파일을 만든다. 파일이 없으면 채점하지 않는다.
- 시각 t의 알람은 t까지의 데이터로만 판단해야 한다 (실물에서는 미래 데이터를 볼 수 없다).
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIELDS = ["start_ts", "end_ts", "fault"]


@dataclass(frozen=True)
class Alarm:
    start: float
    end: float = math.inf  # 끝까지 켜져 있으면 inf
    fault: str = ""


def write_alarms(path: Path, alarms: list[Alarm]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for a in alarms:
            writer.writerow([f"{a.start:.3f}", "" if math.isinf(a.end) else f"{a.end:.3f}", a.fault])


def read_alarms(path: Path) -> list[Alarm]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not set(FIELDS[:2]) <= set(reader.fieldnames):
            raise ValueError(f"{path}: 머리줄은 {','.join(FIELDS)}")
        alarms = [
            Alarm(float(r["start_ts"]), float(r["end_ts"]) if r["end_ts"] else math.inf, r.get("fault") or "")
            for r in reader
        ]
    for a in alarms:
        if a.end < a.start:
            raise ValueError(f"{path}: end_ts가 start_ts보다 이름 ({a.start})")
    return sorted(alarms, key=lambda a: a.start)


def from_flags(ts: np.ndarray, flags: np.ndarray, fault: str = "") -> list[Alarm]:
    """샘플마다의 알람 여부 → 알람 구간. 구간의 끝은 알람이 꺼진 첫 샘플의 시각."""
    flags = np.asarray(flags, dtype=bool)
    if not flags.any():
        return []
    padded = np.concatenate([[False], flags, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    alarms = []
    for start, stop in zip(edges[::2], edges[1::2]):
        end = float(ts[stop]) if stop < len(ts) else math.inf
        alarms.append(Alarm(float(ts[start]), end, fault))
    return alarms


def merge(alarms: list[Alarm], gap_s: float) -> list[Alarm]:
    """간격이 gap_s 미만인 알람을 한 건으로 묶는다. 깜빡이는 알람을 여러 건으로 세지 않기 위해서다."""
    merged: list[Alarm] = []
    for a in sorted(alarms, key=lambda a: a.start):
        if merged and a.start - merged[-1].end < gap_s:
            last = merged[-1]
            merged[-1] = Alarm(last.start, max(last.end, a.end), last.fault or a.fault)
        else:
            merged.append(a)
    return merged
