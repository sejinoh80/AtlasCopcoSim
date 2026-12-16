"""채점 프로그램: 정답 시점, 알람 형식, 지표 계산, 기준선까지 처음부터 끝까지."""

import math

import numpy as np
import pytest

from datagen.batch import load_sources, run_batch
from scoring import baseline
from scoring.alarms import Alarm, from_flags, merge, read_alarms, write_alarms
from scoring.score import score_batch, score_run, summarize
from scoring.truth import RunTruth, batch_rule, read_batch, read_labels
from simulator.faults import FaultEvent
from simulator.labels import LabelLog

H = 3600.0


def cooler_truth(**changes) -> RunTruth:
    """100시간 실행, 20 h에 쿨러 고장 시작, 50 h에 진행률 50%, 80 h에 100%."""
    truth = RunTruth(
        "run0001", "test", 1, "cooler", run_start=0.0, run_end=100 * H, t_start=20 * H,
        t_fail=80 * H, fail_reason="severity", faults={"cooler"},
        severity_log={"cooler": [(20 * H, 0.0), (50 * H, 0.5), (80 * H, 1.0)]},
    )
    for key, value in changes.items():
        setattr(truth, key, value)
    return truth


def test_detection_and_false_alarms():
    alarms = [
        Alarm(5.0 * H, 5.1 * H),
        Alarm(5.12 * H, 5.2 * H),  # 72초 뒤 다시 켜짐 → 앞의 알람과 한 건
        Alarm(10 * H, 11 * H),
        Alarm(60 * H, 61 * H, "cooler"),  # 탐지
        Alarm(65 * H, 66 * H, "bearing"),  # 두 번째 알람은 탐지 시각에 영향 없음
        Alarm(90 * H, 91 * H),  # 고장 시점 이후: 세지 않는다
    ]
    s = score_run(cooler_truth(), alarms)
    assert (s.normal_h, s.false_alarms) == (20, 2)
    assert s.normal_alarm_h == pytest.approx(1.2)
    assert s.detected and s.detect_ts == 60 * H
    assert (s.delay_h, s.lead_h, s.severity) == (40, 20, 0.5)
    assert (s.predicted_fault, s.fault_correct) == ("cooler", True)

    s = score_run(cooler_truth(), [Alarm(60 * H, 61 * H, "bearing")])
    assert s.fault_correct is False
    s = score_run(cooler_truth(), [Alarm(60 * H, 61 * H)])
    assert (s.predicted_fault, s.fault_correct) == ("", None)


def test_rules_at_the_edges():
    # 고장 전부터 켜져 있던 알람은 오탐이고 탐지가 아니다
    s = score_run(cooler_truth(), [Alarm(19 * H)])
    assert (s.detected, s.false_alarms, s.normal_alarm_h) == (False, 1, 1.0)
    # 오탐 직후에 시작한 탐지는 묶이지 않는다
    s = score_run(cooler_truth(), [Alarm(19.9 * H, 19.95 * H), Alarm(20.01 * H, 21 * H)])
    assert s.detected and s.false_alarms == 1
    # 고장 시점 이후에 처음 켜졌으면 놓친 것
    s = score_run(cooler_truth(), [Alarm(80 * H, 90 * H)])
    assert s.detected is False and s.false_alarms == 0
    # 고장 시점이 없으면(실행이 먼저 끝남) 실행 끝까지 인정하고, 선행 시간은 없다
    s = score_run(cooler_truth(t_fail=None, fail_reason=""), [Alarm(90 * H, 91 * H)])
    assert s.detected and s.lead_h is None and s.severity == 1.0
    # 고장 없는 실행: 탐지 지표 없음. 알람 정지가 있으면 그 전까지만 정상 구간
    normal = cooler_truth(t_start=None, t_fail=None, faults=set(), severity_log={})
    s = score_run(normal, [Alarm(50 * H, 50.5 * H)])
    assert (s.detected, s.normal_h, s.false_alarms) == (None, 100, 1)
    s = score_run(cooler_truth(t_start=None, t_fail=30 * H, fail_reason="trip"), [Alarm(50 * H)])
    assert (s.normal_h, s.false_alarms) == (30, 0)


def test_summary():
    scores = [
        score_run(cooler_truth(), [Alarm(60 * H, 61 * H)]),
        score_run(cooler_truth(), [Alarm(5 * H, 6 * H)]),
    ]
    row = summarize(scores, "cooler")
    assert (row["fault_runs"], row["detected"], row["detection_rate"]) == (2, 1, 0.5)
    assert (row["lead_h_median"], row["normal_h"], row["false_alarms"]) == (20, 40, 1)
    assert row["fa_per_1000h"] == pytest.approx(25)
    assert row["normal_alarm_ratio"] == pytest.approx(1 / 40)
    assert row["fault_accuracy"] is None


def test_alarm_file_and_flags(tmp_path):
    ts = np.arange(10.0)
    flags = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1], dtype=bool)
    alarms = from_flags(ts, flags, "cooler")
    assert alarms == [Alarm(1, 3, "cooler"), Alarm(5, 6, "cooler"), Alarm(8, math.inf, "cooler")]
    assert from_flags(ts, np.zeros(10, dtype=bool)) == []
    write_alarms(tmp_path / "a.csv", alarms)
    assert read_alarms(tmp_path / "a.csv") == alarms
    assert merge(alarms, 2.5) == [Alarm(1, math.inf, "cooler")]
    assert merge(alarms, 2) == alarms  # 간격이 기준과 같으면 묶지 않는다
    (tmp_path / "bad.csv").write_text("ts,alarm\n1,1\n")
    with pytest.raises(ValueError, match="머리줄"):
        read_alarms(tmp_path / "bad.csv")


def test_read_labels(tmp_path):
    log = LabelLog(tmp_path, "cooler", 1000.0, 7, "run0001")
    log.write(1000 + 20 * H, [FaultEvent(20 * H, "fault_start", "cooler", 0.0)])
    log.write(1000 + 50 * H, [FaultEvent(50 * H, "progress", "cooler", 0.5)])
    log.mark(1000 + 60 * H, 60 * H, "trip")
    log.write(1000 + 80 * H, [FaultEvent(80 * H, "progress", "cooler", 1.0)])
    log.close(1000 + 90 * H, 90 * H)
    truth = read_labels(log.path, "run0001", "test", 3, "cooler")
    assert (truth.t_start, truth.t_fail, truth.fail_reason) == (1000 + 20 * H, 1000 + 60 * H, "trip")
    assert truth.severity(1000 + 49 * H) == 0.0 and truth.severity(1000 + 55 * H) == 0.5

    # limit 정의: 열화량 한계(쿨러는 빼고), 온도 경고, 알람 정지 중 먼저
    log = LabelLog(tmp_path, "mixed", 1000.0, 7, "run0002")
    log.write(1000 + 10 * H, [FaultEvent(10 * H, "fault_start", "cooler", 0.0)])
    log.write(1000 + 12 * H, [FaultEvent(12 * H, "fault_start", "bearing", 0.0)])
    log.write(1000 + 40 * H, [FaultEvent(40 * H, "limit", "cooler", 0.9)])  # 쿨러 한계는 보지 않는다
    log.mark(1000 + 45 * H, 45 * H, "warning")
    log.write(1000 + 50 * H, [FaultEvent(50 * H, "limit", "bearing", 0.8)])
    log.write(1000 + 52 * H, [FaultEvent(52 * H, "progress", "bearing", 1.0)])
    log.mark(1000 + 60 * H, 60 * H, "trip")
    log.close(1000 + 90 * H, 90 * H)
    read = lambda rule: read_labels(log.path, "run0002", "test", 3, "mixed", rule)  # noqa: E731
    truth = read("limit")
    assert (truth.t_fail, truth.fail_reason) == (1000 + 45 * H, "warning")
    assert truth.limit_ts == {"cooler": 1000 + 40 * H, "bearing": 1000 + 50 * H}
    assert (read("severity").t_fail, read("severity").fail_reason) == (1000 + 52 * H, "severity")
    with pytest.raises(ValueError):
        read("progress")

    cut = tmp_path / "cut.csv"
    cut.write_text("\n".join(log.path.read_text(encoding="utf-8").splitlines()[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="run_end"):
        read_labels(cut, "run0001", "test", 3, "cooler")


def test_end_to_end_with_baselines(tmp_path):
    """작은 일괄 생성 → 기준선 알람 → 채점. 기준선 결과가 채점 규칙대로 나오는지 본다."""
    src = load_sources()
    src["faults"]["scenarios"] |= {
        "quick": [{"fault": "air_filter", "start_h": 0.1, "duration_h": 0.2}],
        "hot": [{"fault": "cooler", "start_h": 0.1, "duration_h": 2, "scale": 1.3}],  # 100% 전에 과열 정지
    }
    cfg = {
        "name": "t", "seed": 5, "start_date": "2026-01-05", "sample_s": 1, "workers": None,
        "units": {"train": [0, 0], "test": [1, 1]}, "scenarios": ["normal", "quick", "hot"], "repeats": 1,
        "end": {"after_faults_h": 0.1, "after_trip_h": 0.1, "normal_h": 0.3, "max_h": 4},
    }
    # 컨트롤러 경고를 탐지로 쓰는 기준선을 보므로 이전 정의(진행률 100%)로 만든다.
    # limit 정의에서는 온도 경고가 곧 고장 시점이라 controller 기준선이 미리 탐지할 수 없다
    src["faults"]["after_full"] = "hold"
    src["variation"]["site"] = {}  # 공장 기온이 다르면 hot이 과열 정지에 닿지 않을 수 있다. 채점 규칙만 본다
    batch = tmp_path / "batch"
    run_batch(cfg, batch, workers=1, sources=src)
    assert batch_rule(batch) == "severity"
    with pytest.raises(SystemExit, match="limit"):
        read_batch(batch, rule="limit")  # hold 데이터에는 limit·warning 이벤트가 없다
    truths = read_batch(batch)
    assert len(truths) == 6 and len(read_batch(batch, "test")) == 3
    hot = [t for t in truths if t.scenario == "hot"]
    assert {t.fail_reason for t in hot} == {"trip"}  # 정답 라벨에 알람 정지가 남는다

    results = {}
    for kind in baseline.BASELINES:
        assert baseline.run(batch, tmp_path / kind, kind) == 6
        scores, summary = score_batch(truths, tmp_path / kind, 600)
        results[kind] = {row["group"]: row for row in summary}

    controller = results["controller"]
    assert controller["hot"]["detection_rate"] == 1.0  # 과열 경고가 정지보다 먼저
    assert controller["hot"]["lead_h_min"] > 0
    assert controller["quick"]["detection_rate"] == 0.0  # 에어 필터 막힘은 컨트롤러가 모른다
    assert controller["전체"]["false_alarms"] == 0
    assert (results["none"]["전체"]["detected"], results["none"]["전체"]["false_alarms"]) == (0, 0)
    always = results["always"]["전체"]
    assert (always["detected"], always["false_alarms"], always["normal_alarm_ratio"]) == (0, 6, 1.0)

    (tmp_path / "none" / "run0001.csv").unlink()
    with pytest.raises(SystemExit):
        score_batch(truths, tmp_path / "none", 600)
