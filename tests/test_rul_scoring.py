"""RUL 채점: 예측 형식, 시점별 지표, 예측 지평, 정상 구간 추정, 기준선까지 처음부터 끝까지."""

import json
import math

import pytest

from datagen.batch import load_sources, run_batch
from scoring import baseline, baseline_rul, score_rul
from scoring.alarms import Alarm
from scoring.predictions import Prediction, Timeline, read_predictions, write_predictions
from scoring.score_rul import Rules, report, score_batch, score_run, summarize
from scoring.truth import RunTruth, read_batch

H = 3600.0
RULES = Rules()  # α 0.3, 하한 1 h, λ 0.5/0.7/0.8/0.9


def truth(**changes) -> RunTruth:
    """100시간 실행, 20 h에 고장 시작, 80 h에 고장 시점 (수명 60 h).

    λ 0.5/0.7/0.8/0.9 시점은 50/62/68/74 h이고, 정답 RUL은 30/18/12/6 h다.
    """
    t = RunTruth(
        "run0001", "test", 1, "cooler", run_start=0.0, run_end=100 * H, t_start=20 * H,
        t_fail=80 * H, fail_reason="severity", faults={"cooler"},
        severity_log={"cooler": [(20 * H, 0.0), (80 * H, 1.0)]},
    )
    for key, value in changes.items():
        setattr(t, key, value)
    return t


def test_prediction_file_and_timeline(tmp_path):
    preds = [Prediction(10 * H, 30.0, 20.0, 40.0, "bearing"), Prediction(15 * H), Prediction(20 * H, 5.0)]
    write_predictions(tmp_path / "p.csv", preds)
    assert read_predictions(tmp_path / "p.csv") == preds
    line = Timeline(preds)
    assert line.at(9 * H) is None  # 첫 예측 전
    assert line.at(12 * H) == Prediction(12 * H, 28.0, 18.0, 38.0, "bearing")  # 흐른 2시간만큼 준다
    assert line.at(16 * H) is None  # 거둔 뒤
    assert line.at(30 * H).rul_h == 0.0  # 0 아래로 내리지 않는다
    assert line.active_h(0, 100 * H) == pytest.approx(5 + 80)
    assert line.active_h(12 * H, 22 * H) == pytest.approx(3 + 2)

    (tmp_path / "bad.csv").write_text("ts,rul_h,lo_h,hi_h,fault\n1,,1,2,\n")
    with pytest.raises(ValueError, match="구간만"):
        read_predictions(tmp_path / "bad.csv")
    (tmp_path / "bad.csv").write_text("ts,rul_h,lo_h,hi_h,fault\n1,5,6,4,\n")
    with pytest.raises(ValueError, match="lo_h"):
        read_predictions(tmp_path / "bad.csv")
    (tmp_path / "bad.csv").write_text("ts,rul\n1,5\n")
    with pytest.raises(ValueError, match="머리줄"):
        read_predictions(tmp_path / "bad.csv")


def test_perfect_prediction():
    # 고장 시작 때 정답 60 h를 한 번 내면 이후 모든 시점이 정확하다
    run, points = score_run(truth(), [Prediction(20 * H, 60.0, 50.0, 70.0, "cooler")], RULES)
    assert [p.true_h for p in points] == pytest.approx([30, 18, 12, 6])
    assert all(p.err_h == pytest.approx(0) and p.within and not p.late for p in points)
    assert all(p.in_interval and p.fault_correct for p in points)
    assert (run.life_h, run.first_lambda, run.horizon_h) == (60, 0, 60)
    assert (run.normal_h, run.normal_estimate_h) == (20, 0)


def test_errors_horizon_and_withdrawal():
    # 50 h(λ 0.5)에 36 h로 예측 (정답 30): λ 0.5는 허용(±9), λ 0.7은 정답 18에 예측 24로 벗어남(±5.4)
    run, points = score_run(truth(), [Prediction(50 * H, 36.0, fault="bearing")], RULES)
    by_lam = {p.lam: p for p in points}
    assert by_lam[0.5].within and by_lam[0.5].late and by_lam[0.5].err_h == pytest.approx(6)
    assert not by_lam[0.7].within and by_lam[0.7].fault_correct is False
    assert by_lam[0.5].in_interval is None  # 구간을 내지 않았다
    assert run.first_lambda == 0.5 and run.horizon_h == 0  # 마지막까지 벗어나 있다

    # 50 h에 정확히 예측하면 예측 지평은 그때부터 30 h
    run, _ = score_run(truth(), [Prediction(30 * H, 10.0), Prediction(50 * H, 30.0)], RULES)
    assert run.horizon_h == pytest.approx(30)
    assert run.first_lambda == pytest.approx(10 / 60)

    # 70 h에 예측을 거두면 λ 0.9는 예측 없음이고 예측 지평은 0
    run, points = score_run(truth(), [Prediction(50 * H, 30.0), Prediction(70 * H)], RULES)
    assert [p.rul_h is not None for p in points] == [True, True, True, False]
    assert points[-1].within is False and run.horizon_h == 0


def test_floor_near_failure():
    # 79.5 h에 정답 0.5 h. 0.3 × 0.5 = 0.15 h지만 하한 1 h 덕분에 1.4 h 예측도 허용
    run, _ = score_run(truth(), [Prediction(20 * H, 60.0), Prediction(79.5 * H, 1.4)], RULES)
    assert run.horizon_h == pytest.approx(60)
    run, _ = score_run(truth(), [Prediction(20 * H, 60.0), Prediction(79.5 * H, 1.6)], RULES)
    assert run.horizon_h == 0
    # 오차 +2 h는 그대로인데 허용 범위가 줄어든다: 정답 12 h(±3.6)에서는 안, 6 h(±1.8)에서는 밖.
    # 예측이 한 번뿐이라 구간 끝에서 벗어나면 예측 지평은 0이다
    run, points = score_run(truth(), [Prediction(20 * H, 62.0)], RULES)
    assert [p.within for p in points] == [True, True, True, False]
    assert run.horizon_h == 0


def test_normal_runs_and_no_failure():
    preds = [Prediction(5 * H, 100.0), Prediction(10 * H)]
    run, points = score_run(truth(), preds, RULES)
    assert run.normal_estimate_h == pytest.approx(5)
    normal = truth(scenario="normal", t_start=None, t_fail=None, faults=set(), severity_log={})
    run, points = score_run(normal, preds, RULES)
    assert (run.normal_h, run.normal_estimate_h, run.life_h, points) == (100, 5, None, [])
    # 고장은 있는데 고장 시점 전에 실행이 끝났으면 시점별 RUL 지표에서 뺀다
    run, points = score_run(truth(t_fail=None, fail_reason=""), preds, RULES)
    assert (run.life_h, points, run.normal_h) == (None, [], 20)
    assert run.nofail_h == 80 and run.nofail_estimate_h == 0 and run.nofail_wrong_h == 0
    assert normal_run_has_no_nofail(normal, preds)


def normal_run_has_no_nofail(normal, preds) -> bool:
    run, _ = score_run(normal, preds, RULES)
    return run.nofail_h is None


def test_no_failure_wrong_estimates():
    """고장 시점 없이 100 h에 끝난 고장 실행 (20 h에 고장 시작). 100 h 전을 가리킨 예측만 틀린 것이 확실하다."""
    stalled = truth(t_fail=None, fail_reason="")
    preds = [
        Prediction(30 * H, 50.0),   # 80 h에 고장 예상 → 30~60 h 틀림
        Prediction(60 * H, 50.0),   # 110 h 예상 → 실행 끝 뒤라 모름
        Prediction(70 * H, 10.0),   # 80 h 예상 → 70~90 h 틀림 (80 h 뒤 0이 되어도 계속 틀림)
        Prediction(90 * H),         # 거둠
    ]
    run, points = score_run(stalled, preds, RULES)
    assert points == [] and run.nofail_h == 80
    assert run.nofail_estimate_h == pytest.approx(60)
    assert run.nofail_wrong_h == pytest.approx(30 + 20)
    point_rows, run_rows = summarize([run], [], RULES)
    assert run_rows["cooler"]["nofail_wrong_ratio"] == pytest.approx(50 / 80)
    assert run_rows["cooler"]["nofail_estimate_ratio"] == pytest.approx(60 / 80)
    text = report([run], point_rows, run_rows, RULES, {"model": "m", "batch": "b", "split": "test", "failure": "limit"})
    assert "고장 시점 없이 끝난" in text and "| cooler | 1 | 80 h | 75% | 62% |" in text


def test_summary_and_report():
    results = [
        score_run(truth(), [Prediction(20 * H, 60.0)], RULES),
        score_run(truth(run_id="run0002"), [], RULES),
        score_run(truth(run_id="run0003", scenario="normal", t_start=None, t_fail=None),
                  [Prediction(50 * H, 10.0)], RULES),
    ]
    runs = [r for r, _ in results]
    points = [p for _, pts in results for p in pts]
    point_rows, run_rows = summarize(runs, points, RULES)
    total = {r["lam"]: r for r in point_rows if r["group"] == "전체"}
    assert (total[0.5]["runs"], total[0.5]["estimated"], total[0.5]["within_rate"]) == (2, 1, 0.5)
    assert total[0.5]["mae_h"] == pytest.approx(0) and total[0.5]["late_rate"] == 0
    assert {r["group"] for r in point_rows} == {"cooler", "전체"}  # 고장 없는 시나리오는 시점 지표가 없다
    assert (run_rows["cooler"]["scored"], run_rows["cooler"]["never"]) == (2, 1)
    assert run_rows["normal"]["normal_estimate_ratio"] == pytest.approx(0.5)
    assert run_rows["전체"]["horizon_h_median"] == pytest.approx(30)
    text = report(runs, point_rows, run_rows, RULES, {"model": "m", "batch": "b", "split": "test", "failure": "limit"})
    assert "run0002" in text and "| 0.9 |" in text


def test_no_estimate_runs_are_left_out_of_target_group():
    rules = Rules(no_estimate=frozenset({"cooler"}))
    bearing = dict(scenario="bearing", faults={"bearing"})
    results = [
        score_run(truth(), [], rules),  # 쿨러만: 예측 대상에서 뺀다
        score_run(truth(run_id="run0002", **bearing), [Prediction(20 * H, 60.0)], rules),
        score_run(truth(run_id="run0003", scenario="mixed", faults={"cooler", "bearing"}), [], rules),  # 다른 고장도 있으면 남긴다
        score_run(truth(run_id="run0004", scenario="normal", t_start=None, t_fail=None, faults=set()), [], rules),
    ]
    runs = [r for r, _ in results]
    point_rows, run_rows = summarize(runs, [p for _, pts in results for p in pts], rules)
    assert [r.skipped for r in runs] == [True, False, False, False]
    rate = {r["group"]: (r["runs"], r["within_rate"]) for r in point_rows if r["lam"] == 0.5}
    assert rate["예측 대상"] == (2, 0.5) and rate["전체"] == (3, pytest.approx(1 / 3))
    assert run_rows["예측 대상"]["runs"] == 3 and list(run_rows)[-1] == "전체"
    text = report(runs, point_rows, run_rows, rules, {"model": "m", "batch": "b", "split": "test", "failure": "limit"})
    assert "## 시점별 (예측 대상)" in text and "## 시점별 (전체)" in text


def test_mean_baseline_predictions():
    table = baseline_rul.fit_mean({"": [10.0, 20.0, 30.0], "cooler": [40.0]})
    assert table[""]["rul_h"] == 20 and table["cooler"] == {"rul_h": 40, "lo_h": 40, "hi_h": 40, "n": 1}
    alarms = [Alarm(1 * H, 3 * H, "cooler"), Alarm(2 * H, 4 * H, "bearing"), Alarm(10 * H, math.inf, "bearing")]
    preds = baseline_rul.predict_mean(alarms, table)
    # 겹친 두 알람은 한 번의 이상: 먼저 켜진 쪽(cooler)의 평균, 4 h에 거둔다. 모르는 종류는 전체 평균
    assert [(p.ts / H, p.rul_h, p.fault) for p in preds] == [(1, 40, "cooler"), (4, None, ""), (10, 20, "bearing")]


def test_end_to_end_with_baselines(tmp_path):
    """작은 일괄 생성 → 컨트롤러 알람 → mean 기준선 → 채점."""
    src = load_sources()
    src["faults"]["scenarios"] |= {
        "hot": [{"fault": "cooler", "start_h": 0.1, "duration_h": 2, "scale": 1.3}],  # 100% 전에 과열 정지
    }
    cfg = {
        "name": "t", "seed": 5, "start_date": "2026-01-05", "sample_s": 1, "workers": None,
        "units": {"train": [0, 0], "test": [1, 1]}, "scenarios": ["normal", "hot"], "repeats": 1,
        "end": {"after_faults_h": 0.1, "after_trip_h": 0.1, "normal_h": 0.3, "max_h": 4},
    }
    src["faults"]["after_full"] = "hold"  # 컨트롤러 경고를 탐지로 쓰므로 이전 정의로 (test_scoring의 같은 시험 참고)
    batch = tmp_path / "batch"
    run_batch(cfg, batch, workers=1, sources=src)
    assert baseline.run(batch, tmp_path / "det", "controller") == 4

    assert baseline_rul.run(batch, tmp_path / "det", tmp_path / "mean", "mean") == 4
    lead = json.loads((tmp_path / "mean" / "_model.json").read_text(encoding="utf-8"))["lead_h"][""]
    assert lead["n"] == 1 and lead["rul_h"] > 0  # 학습용 개체 0의 hot 실행 하나
    truths = read_batch(batch, "test")
    runs, points = score_batch(truths, tmp_path / "mean", RULES)
    hot = next(r for r in runs if r.scenario == "hot")
    assert hot.life_h > 0 and hot.first_lambda is not None  # 과열 경고가 정지보다 먼저 켜져 예측이 나온다
    assert next(r for r in runs if r.scenario == "normal").normal_estimate_h == 0

    assert baseline_rul.run(batch, None, tmp_path / "none", "none") == 4
    runs, points = score_batch(truths, tmp_path / "none", RULES)
    assert all(p.rul_h is None for p in points) and all(r.horizon_h in (None, 0) for r in runs)
    with pytest.raises(ValueError):
        baseline_rul.run(batch, None, tmp_path / "x", "mean")
    (tmp_path / "none" / f"{truths[0].run_id}.csv").unlink()
    with pytest.raises(SystemExit):
        score_batch(truths, tmp_path / "none", RULES)


def test_skip_normal_scores_predictions_without_normal_runs(tmp_path, monkeypatch):
    """재보정 시험의 예측처럼 정상 실행이 없으면 기본은 멈추고, --skip-normal이면 고장 실행만 채점한다."""
    normal = truth(run_id="run0002", scenario="normal", t_start=None, t_fail=None, fail_reason="", faults=set(), severity_log={})
    (tmp_path / "b").mkdir()
    monkeypatch.setattr(score_rul, "read_batch", lambda *_: [truth(), normal])
    monkeypatch.setattr(score_rul, "batch_rule", lambda _: "limit")
    monkeypatch.setattr("scoring.score.batch_rule", lambda _: "limit")
    for name, folder in (("BATCH_DIR", ""), ("PREDICTION_DIR", "pred"), ("SCORE_DIR", "scores")):
        monkeypatch.setattr(score_rul, name, tmp_path / folder)
    write_predictions(tmp_path / "pred" / "b" / "m" / "run0001.csv", [Prediction(20 * H, 60.0)])
    argv = ["score_rul", "--batch", "b", "--predictions", "m"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="run0002"):
        score_rul.main()
    monkeypatch.setattr("sys.argv", [*argv, "--skip-normal"])
    score_rul.main()
    text = (tmp_path / "scores" / "b" / "rul_m_test_faults" / "report.md").read_text(encoding="utf-8")
    assert "고장 없는 실행 제외" in text and "실행 1회" in text
