"""학습 데이터 생성기: Modbus 경로와 같은 값, 재현성, 종료 조건, 일괄 실행과 이어서 하기."""

import asyncio
import csv
import json
import sqlite3

import pytest

from common.config import load_yaml
from common.register_map import RegisterMap
from datagen.batch import (
    MIN_DUTY, check_weekday, load_sources, longest_h, plan, read_manifest, run_batch, run_seed, shifted_sources,
)
from datagen.generate import EndRule, RunSpec, generate, paths, record, start_ts
from pdm.collector import Collector
from simulator.controller import State
from simulator.faults import GIVE_UP_RATIO
from simulator.machine import create_machine
from tests.test_pipeline import compressor_server, free_port
from tests.test_register_map import VALUES

START = "2026-01-05"
LONG = EndRule(after_faults_h=24, after_trip_h=1, normal_h=168, max_h=336)


def sources_with(**scenarios) -> dict:
    """설정 파일에 시험용 고장 시나리오를 더한 것."""
    src = load_sources()
    src["faults"]["scenarios"] |= scenarios
    return src


def spec(scenario: str, run_id: str = "run0001", seed: int = 1, unit: int = 3) -> RunSpec:
    return RunSpec(run_id, "train", unit, scenario, 0, seed)


def measurements(path) -> list[tuple]:
    db = sqlite3.connect(path)
    try:
        return db.execute("SELECT * FROM measurements ORDER BY ts").fetchall()
    finally:
        db.close()


def test_same_values_as_modbus_path():
    """생성기가 저장하는 값 == 시뮬레이터 서버 → Modbus TCP → 수집기가 읽는 값.

    수집기에 변환이 더해졌는데 생성기가 따라가지 않으면 여기서 실패한다.
    """
    regmap, port = RegisterMap.load(), free_port()
    machine, _ = create_machine("mixed", 7, 3)
    samples = [VALUES, VALUES | {"state": int(State.ALARM), "fault_code": 201, "oil_temp": -5.0}]
    for t in range(20 * 3600):  # 오전 기동부터 야간 슬립까지
        machine.step()
        if t % 120 == 0:
            samples.append(machine.read_sensors())
    assert {s["state"] for s in samples} >= {0, 1, 2, 3, 4, 9}

    async def scenario():
        device, server = compressor_server(regmap, port, samples[0])
        await server.start()
        collector = Collector(regmap, "127.0.0.1", port, 1, 1.0)
        try:
            for values in samples:
                device.update(values)
                assert await asyncio.to_thread(collector.poll) == record(regmap, values)
        finally:
            collector.close()
            await server.stop()

    asyncio.run(scenario())


def test_reproducible_and_on_simulation_clock(tmp_path):
    src = sources_with(quick=[{"fault": "air_filter", "start_h": 0.1, "duration_h": 0.3}])
    end = EndRule(after_faults_h=0.1, after_trip_h=1, normal_h=1, max_h=5)
    a = generate(spec("quick"), end, tmp_path / "a", START, 1, src)
    b = generate(spec("quick"), end, tmp_path / "b", START, 1, src)
    assert a.end_reason == "faults_done"
    rows = measurements(paths(tmp_path / "a", "run0001")[0])
    assert rows == measurements(paths(tmp_path / "b", "run0001")[0])
    assert len(rows) == a.rows
    ts0 = start_ts(START, src["scenario"]["start_hour"])
    assert rows[0][0] == ts0
    assert {round(r2[0] - r1[0], 6) for r1, r2 in zip(rows, rows[1:])} == {1.0}

    labels = (tmp_path / "a" / "labels" / "run0001_quick.csv").read_text(encoding="utf-8")
    assert labels == (tmp_path / "b" / "labels" / "run0001_quick.csv").read_text(encoding="utf-8")
    events = list(csv.DictReader(labels.splitlines()))
    start = next(e for e in events if e["event"] == "fault_start")
    assert float(start["ts"]) == pytest.approx(ts0 + float(start["sim_h"]) * 3600, abs=0.01)
    assert any(e["event"] == "progress" and float(e["severity"]) == 1.0 for e in events)

    # 다른 시드는 다른 데이터
    c = generate(spec("quick", seed=2), end, tmp_path / "c", START, 1, src)
    assert measurements(paths(tmp_path / "c", "run0001")[0]) != rows
    assert c.rows > 0


def test_end_conditions(tmp_path):
    src = sources_with(
        hot=[{"fault": "cooler", "start_h": 0, "duration_h": 0.2, "scale": 1.3}],
        slow=[{"fault": "air_filter", "start_h": 0, "duration_h": 100}],
    )
    trip = generate(spec("hot"), EndRule(24, 0.1, 1, 6), tmp_path, START, 1, src)
    assert trip.end_reason == "trip"
    rows = measurements(paths(tmp_path, "run0001")[0])
    assert rows[-1][list(RegisterMap.load().by_name).index("state") + 1] == int(State.ALARM)
    # 정답 라벨: 온도 경고가 켜질 때마다 warning, 그 뒤 알람 정지 trip
    events = [e["event"] for e in csv.DictReader(open(tmp_path / "labels" / "run0001_hot.csv", encoding="utf-8"))]
    assert "warning" in events and events.index("warning") < events.index("trip")
    code = list(RegisterMap.load().by_name).index("fault_code") + 1
    onsets = sum(1 for a, b in zip(rows, rows[1:]) if a[code] != 101 and b[code] == 101)
    assert events.count("warning") == onsets + (rows[0][code] == 101)

    normal = generate(spec("normal", "run0002"), EndRule(24, 1, 0.5, 6), tmp_path, START, 1, src)
    assert (normal.end_reason, normal.sim_h) == ("normal", 0.5)

    capped = generate(spec("slow", "run0003"), EndRule(24, 1, 168, 0.5), tmp_path, START, 1, src)
    assert (capped.end_reason, capped.sim_h) == ("max", 0.5)

    sparse = generate(spec("normal", "run0004"), EndRule(24, 1, 0.5, 6), tmp_path, START, 10, src)
    assert sparse.rows == normal.rows // 10 + 1


def batch_cfg(**changes) -> dict:
    return {
        "name": "t", "seed": 5, "start_date": START, "sample_s": 1, "workers": None,
        "units": {"train": [0, 1], "test": [2, 2]}, "scenarios": ["normal"], "repeats": 1,
        "end": {"after_faults_h": 1, "after_trip_h": 1, "normal_h": 0.05, "max_h": 1},
    } | changes


def test_plan():
    scenarios = load_sources()["faults"]["scenarios"]
    runs = plan(batch_cfg(scenarios=["normal", "cooler"], repeats=2), scenarios)
    assert len(runs) == 3 * 2 * 2
    assert [r.run_id for r in runs[:2]] == ["run0001", "run0002"]
    assert {r.split for r in runs if r.unit == 2} == {"test"}
    assert len({r.seed for r in runs}) == len(runs)
    # 시나리오를 더해도 기존 조합의 시드는 그대로
    assert runs[0].seed == run_seed(5, 0, "normal", 0)
    with pytest.raises(ValueError, match="없는 시나리오"):
        plan(batch_cfg(scenarios=["없음"]), scenarios)
    with pytest.raises(ValueError, match="모두 있음"):
        plan(batch_cfg(units={"train": [0, 3], "test": [3, 4]}), scenarios)


def test_plan_with_scenarios_per_split():
    """v1 형식: 구분마다 다른 시나리오. 시드는 구분과 무관하게 (개체, 시나리오, 반복)으로 정한다."""
    scenarios = load_sources()["faults"]["scenarios"]
    cfg = batch_cfg(splits={
        "train": {"units": [0, 1], "scenarios": ["normal", "cooler"]},
        "test_curves": {"units": [5, 5], "scenarios": ["cooler_s_curve"]},
    })
    del cfg["units"], cfg["scenarios"]
    runs = plan(cfg, scenarios)
    assert [(r.split, r.unit, r.scenario) for r in runs] == [
        ("train", 0, "normal"), ("train", 0, "cooler"), ("train", 1, "normal"), ("train", 1, "cooler"),
        ("test_curves", 5, "cooler_s_curve"),
    ]
    assert runs[-1].seed == run_seed(5, 5, "cooler_s_curve", 0)
    with pytest.raises(ValueError, match="함께"):
        plan(cfg | {"scenarios": ["normal"]}, scenarios)
    cfg["splits"]["test_curves"]["units"] = [1, 2]
    with pytest.raises(ValueError, match="모두 있음"):
        plan(cfg, scenarios)
    cfg["splits"]["test_curves"] = {"units": [5, 5], "scenarios": ["cooler", "cooler"]}
    with pytest.raises(ValueError, match="겹침"):
        plan(cfg, scenarios)


def test_start_date_must_match_scenario_weekday():
    src = load_sources()
    check_weekday(batch_cfg(), src)  # 2026-01-05는 월요일
    with pytest.raises(ValueError, match="요일"):
        check_weekday(batch_cfg(start_date="2026-01-06"), src)


def test_longest_run_estimate():
    end = EndRule(after_faults_h=24, after_trip_h=1, normal_h=168, max_h=1000)
    assert longest_h([], end) == 168
    faults = [{"start_h": [12, 48], "duration_h": [48, 120]}, {"start_h": 10, "duration_h": 20}]
    assert longest_h(faults, end) == pytest.approx(48 + 120 * GIVE_UP_RATIO / MIN_DUTY + 24)
    assert longest_h([{"start_h": 0, "duration_h": 5000}], end) == 1000


def test_batch_and_resume(tmp_path):
    src = load_sources()
    made = run_batch(batch_cfg(), tmp_path, workers=1, sources=src)
    assert sorted(r.run_id for r in made) == ["run0001", "run0002", "run0003"]
    manifest = read_manifest(tmp_path / "manifest.csv")
    assert {m["status"] for m in manifest.values()} == {"done"}
    assert manifest["run0003"]["split"] == "test"
    assert (tmp_path / manifest["run0002"]["database"]).exists()
    assert (tmp_path / manifest["run0002"]["labels"]).exists()
    # 측정 DB에는 정답이 없다: 파일 이름에도, 표에도
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == [
        "run0001.sqlite", "run0002.sqlite", "run0003.sqlite"
    ]
    db = sqlite3.connect(tmp_path / "runs" / "run0001.sqlite")
    assert {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")} == {
        "measurements", "run_info"
    }
    db.close()

    assert run_batch(batch_cfg(), tmp_path, workers=1, sources=src) == []  # 모두 끝남

    # 중간에 끊긴 실행: 완성 파일이 없으면 그것만 다시 만든다
    first = (tmp_path / "runs" / "run0001.sqlite").stat().st_mtime_ns
    paths(tmp_path, "run0002")[0].unlink()
    (tmp_path / "runs" / "run0002.sqlite.part").write_text("끊긴 파일")
    again = run_batch(batch_cfg(), tmp_path, workers=1, sources=src)
    assert [r.run_id for r in again] == ["run0002"]
    assert not (tmp_path / "runs" / "run0002.sqlite.part").exists()
    assert (tmp_path / "runs" / "run0001.sqlite").stat().st_mtime_ns == first

    # 설정이 다르면 이어서 하지 않는다. workers는 예외
    run_batch(batch_cfg(workers=8), tmp_path, workers=1, sources=src)
    with pytest.raises(SystemExit):
        run_batch(batch_cfg(seed=6), tmp_path, workers=1, sources=src)


def test_parallel_matches_sequential(tmp_path):
    src = load_sources()
    run_batch(batch_cfg(), tmp_path / "seq", workers=1, sources=src)
    made = run_batch(batch_cfg(), tmp_path / "par", workers=2, sources=src)
    assert len(made) == 3
    for run_id in ("run0001", "run0002", "run0003"):
        assert measurements(paths(tmp_path / "seq", run_id)[0]) == measurements(
            paths(tmp_path / "par", run_id)[0]
        )


def test_shifted_split_changes_only_that_machine(tmp_path):
    """shift가 있는 구분만 기준값이 옮겨지고, 무엇을 옮겼는지 실행 조건에 남는다."""
    shift = {"vibration.base_mm_s": {"scale": 3}}
    cfg = {
        "name": "t", "seed": 1, "start_date": START, "sample_s": 60, "repeats": 1,
        "splits": {"plain": {"units": [0, 0], "scenarios": ["normal"]},
                   "moved": {"units": [1, 1], "scenarios": ["normal"], "shift": shift}},
        "end": {"after_faults_h": 1, "after_trip_h": 1, "normal_h": 1, "max_h": 2},
    }
    run_batch(cfg, tmp_path / "t", 1)
    plain, moved = (json.loads(next((tmp_path / "t" / "labels").glob(f"{r}_*.json")).read_text(encoding="utf-8"))
                    for r in ("run0001", "run0002"))
    base = load_yaml("ga_vsd.yaml")["vibration"]["base_mm_s"]
    assert "shift" not in plain and plain["parameters"]["vibration.base_mm_s"]["base"] == base
    assert moved["shift"] == shift
    assert moved["parameters"]["vibration.base_mm_s"]["base"] == pytest.approx(base * 3)
    with pytest.raises(ValueError):
        cfg["splits"]["moved"]["shift"] = {"vibration.none": {"scale": 3}}
        run_batch(cfg, tmp_path / "bad", 1)
    assert not (tmp_path / "bad").exists()  # 잘못된 설정은 만들기 전에 거부한다


def test_pseudo_real_config_is_valid():
    cfg, sources = load_yaml("batch_pseudo_real.yaml"), load_sources()
    by_split = shifted_sources(cfg, sources)
    assert by_split["pr_same"] is sources
    parts = [set(by_split[k]["shift"]) for k in ("pr_hot", "pr_gap", "pr_oil", "pr_vib")]
    assert set(by_split["pr_all"]["shift"]) == set().union(*parts)
    assert len(plan(cfg, sources["faults"]["scenarios"])) == 6 * 3 * 7
