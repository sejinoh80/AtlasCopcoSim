"""학습 데이터 생성기: 가짜 GA 한 대를 Modbus 없이 최대 속도로 돌려 수집기와 같은 형식의 DB를 만든다.

CLAUDE.md의 "Modbus TCP 하나로만 연결" 원칙의 유일한 예외다. 학습 데이터를 빠르게 만드는 데만 쓴다.
- 측정값은 레지스터 맵으로 인코딩한 뒤 수집기와 같은 함수(pdm.collector.to_record)로 되돌린다.
  그래서 Modbus를 거쳐 수집기가 저장하는 값과 같다 (tests/test_datagen.py가 확인).
- 저장 시각은 기준 날짜 + 시뮬레이션 경과 시간이다. 샘플 간격이 정확히 지켜지고, 같은 조건이면
  언제 돌려도 같은 데이터가 나온다.
- simulator/와 pdm/은 여전히 서로 import하지 않는다. 이 폴더만 양쪽을 쓴다.
"""

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from common.register_map import RegisterMap
from pdm.collector import to_record
from pdm.storage import Storage
from simulator.controller import FAULT_WARN_ELEMENT_TEMP, State
from simulator.labels import LabelLog
from simulator.machine import create_machine

COMMIT_ROWS = 3600  # 이만큼 모아서 한 번에 커밋한다
CHECK_EVERY_S = 60  # 고장이 모두 끝났는지(100%, after_full: continue면 한계까지) 확인하는 간격 [s]


@dataclass(frozen=True)
class RunSpec:
    """실행 한 번의 조건. run_id는 측정 DB 파일 이름이라 정답(개체, 시나리오)을 드러내지 않는다."""

    run_id: str
    split: str  # train, test 등
    unit: int
    scenario: str
    repeat: int
    seed: int


@dataclass(frozen=True)
class EndRule:
    """실행을 끝내는 시점. 아래 중 먼저 오는 쪽 [h]."""

    after_faults_h: float  # 모든 고장이 끝난 뒤 더 돌리는 시간 (100%, after_full: continue면 한계에도 닿은 뒤)
    after_trip_h: float  # 알람으로 정지한 뒤 더 돌리는 시간 (리셋할 사람이 없어 계속 멈춰 있다)
    normal_h: float  # 고장이 없는 시나리오의 길이
    max_h: float  # 어떤 경우에도 여기서 끝낸다


@dataclass(frozen=True)
class RunResult:
    run_id: str
    end_reason: str  # faults_done, trip, normal, max
    sim_h: float
    rows: int
    wall_s: float


def record(regmap: RegisterMap, values: dict[str, float]) -> dict[str, float]:
    """시뮬레이터가 레지스터에 올린 값을 수집기가 읽어 저장하는 것과 같은 변환."""
    return to_record(regmap, regmap.encode(values))


def paths(out_dir: Path, run_id: str) -> tuple[Path, Path]:
    """(완성된 측정 DB, 만드는 중인 측정 DB). 완성 파일이 있으면 끝난 실행이다."""
    db = out_dir / "runs" / f"{run_id}.sqlite"
    return db, db.with_name(db.name + ".part")


def clean(out_dir: Path, run_id: str) -> None:
    """중간에 끊긴 실행의 파일을 지운다."""
    db, part = paths(out_dir, run_id)
    for p in [db, *part.parent.glob(f"{part.name}*"), *(out_dir / "labels").glob(f"{run_id}_*")]:
        p.unlink(missing_ok=True)


def start_ts(start_date: str, start_hour: float) -> float:
    """시뮬레이션 시작 시각(유닉스 시각). 이 PC 시간대의 start_date 0시 + start_hour."""
    return datetime.fromisoformat(start_date).timestamp() + start_hour * 3600


def generate(
    spec: RunSpec, end: EndRule, out_dir: Path, start_date: str, sample_s: int, sources: dict,
) -> RunResult:
    """실행 한 번. sources: ga_vsd, variation, scenario, faults, register_map 설정 내용.

    기준값을 옮긴 기계(가상 실물)면 ga_vsd는 이미 옮긴 값이고, 무엇을 옮겼는지 shift에 있다 (정답 기록용).
    """
    wall0 = time.perf_counter()
    clean(out_dir, spec.run_id)
    db_path, part = paths(out_dir, spec.run_id)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    machine, conditions = create_machine(spec.scenario, spec.seed, spec.unit, sources)
    faults = machine.faults
    regmap = RegisterMap(sources["register_map"])
    ts0 = start_ts(start_date, sources["scenario"]["start_hour"])
    labels = LabelLog(
        out_dir / "labels", spec.scenario, ts0, spec.seed, spec.run_id,
        conditions | {"split": spec.split, "repeat": spec.repeat, "start_ts": ts0, "sample_s": sample_s}
        | ({"shift": sources["shift"]} if sources.get("shift") else {}),
    )
    storage = Storage(part, [r.name for r in regmap.registers], time_scale=1)

    names = list(faults.faults)
    limit_s = (end.max_h if names else min(end.normal_h, end.max_h)) * 3600
    done_at = trip_at = None
    warned = False  # 직전 스텝에 온도 경고 중이었나
    rows: list[tuple[float, dict[str, float]]] = []
    count = 0
    step = 0
    while True:
        if step % sample_s == 0:
            rows.append((ts0 + machine.t, record(regmap, machine.read_sensors())))
            if len(rows) >= COMMIT_ROWS:
                storage.write_many(rows)
                count += len(rows)
                rows.clear()
        if trip_at is None and machine.controller.state is State.ALARM:
            trip_at = machine.t
            labels.mark(ts0 + machine.t, machine.t, "trip")
        warning = machine.controller.fault == FAULT_WARN_ELEMENT_TEMP
        if warning and not warned:  # 경고가 새로 켜질 때마다
            labels.mark(ts0 + machine.t, machine.t, "warning")
        warned = warning
        if names and done_at is None and step % CHECK_EVERY_S == 0:
            if all(faults.finished(n) for n in names):
                done_at = machine.t
        reason = _end_reason(machine.t, limit_s, bool(names), done_at, trip_at, end)
        if reason:
            break
        machine.step()
        step += 1
        for e in faults.pop_events():
            labels.write(ts0 + e.sim_s, [e])

    storage.write_many(rows)
    count += len(rows)
    storage.close()
    labels.close(ts0 + machine.t, machine.t)
    part.replace(db_path)  # 마지막에 이름을 바꿔, 완성 파일이 있으면 끝난 실행이 되게 한다
    return RunResult(spec.run_id, reason, machine.t / 3600, count, time.perf_counter() - wall0)


def _end_reason(
    t: float, limit_s: float, has_faults: bool, done_at: float | None, trip_at: float | None,
    end: EndRule,
) -> str | None:
    if trip_at is not None and t >= trip_at + end.after_trip_h * 3600:
        return "trip"
    if done_at is not None and t >= done_at + end.after_faults_h * 3600:
        return "faults_done"
    if t >= limit_s:
        return "max" if has_faults else "normal"
    return None
