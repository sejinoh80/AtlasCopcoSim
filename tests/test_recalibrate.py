"""재보정: 방법별 예측식, 남기는 기록, 실물용 명령의 기간·배속, 가상 실물 시험의 처음부터 끝까지."""

import numpy as np
import pytest

from common.config import ROOT
from datagen.batch import load_sources, run_batch
from pdm.anomaly.model import MIN_RECALIB_WINDOWS, RECALIBRATIONS, NormalBehaviorModel
from pdm.recalibrate import period, recalibrate_db, suspects
from pdm.storage import Storage
from scoring import recalib_test
from tests.test_anomaly import cfg, frame, training_windows

SIGNALS = ["state", "motor_speed", "discharge_pressure", "fad", "vibration"]


@pytest.fixture(scope="module")
def base() -> NormalBehaviorModel:
    model = NormalBehaviorModel(cfg())
    model.fit(training_windows(model))
    return model


def rms(model, win, name="vibration") -> float:
    t = next(t for t in model.targets if t.name == name)
    return float(np.sqrt(np.mean(model._residual(win, t) ** 2))) / t.sigma


@pytest.mark.parametrize("method", RECALIBRATIONS)
def test_offset_machine_becomes_normal(base, method):
    """통째로 치우친 기계: 공통 모델은 정상인데도 알람을 내고, 하루로 재보정하면 정상이 되며 고장은 그대로 잡는다."""
    shift = 10 * base.targets[1].sigma
    normal = frame(72, seed=80, offset=shift)
    assert base.detect(normal)
    before = base.to_dict()
    new = base.recalibrate(base.windows(normal[normal.ts < 86400]), method)
    assert base.to_dict() == before  # 공통 모델은 그대로
    assert [(t.sigma, t.threshold) for t in new.targets] == [(t.sigma, t.threshold) for t in base.targets]
    assert new.detect(normal) == []
    later = new.windows(normal[normal.ts >= 86400])
    assert rms(new, later) < 1 < rms(base, later)
    (alarm,) = new.detect(frame(40, seed=81, offset=shift, step_at_h=10, step={"vibration": shift}))
    assert alarm.fault == "bearing" and alarm.start >= 10 * 3600


def test_linear_follows_speed_dependent_change(base):
    """회전수에 비례해 달라진 기계는 상수항만 옮겨서는 안 맞고 1차항까지 고쳐야 맞는다."""
    df = frame(48, seed=82)
    df["vibration"] += 0.3 * df["motor_speed"] / 1000
    win = base.windows(df)
    offset, linear, refit = (rms(base.recalibrate(win, m), win) for m in RECALIBRATIONS)
    assert offset > 3 * linear
    assert refit <= linear + 1e-9


def test_record_and_errors(base):
    win = base.windows(frame(24, seed=83, offset=0.2))
    info = base.recalibrate(win, "offset").info
    r = info["recalibration"]
    assert r["base_fingerprint"] == base.fingerprint() and r["method"] == "offset" and r["windows"] == len(win)
    assert info["cv_peak"] == base.info["cv_peak"]  # 공통 모델의 학습 기록도 남는다
    v = r["targets"]["vibration"]
    assert v["bias"] > 3 and v["rms_after"] < 1 < v["rms_before"]
    with pytest.raises(ValueError, match="최소"):
        base.recalibrate(win.iloc[: MIN_RECALIB_WINDOWS - 1], "offset")
    with pytest.raises(ValueError, match="방법"):
        base.recalibrate(win, "none")
    # 실물에 없는 신호의 대상은 그대로 둔다
    part = base.recalibrate(win.drop(columns="vibration"), "refit")
    assert part.targets[1].coef == base.targets[1].coef and part.targets[0].coef != base.targets[0].coef


def test_period():
    assert period(100.0, 1, None, None, None) == (100.0, None)
    assert period(100.0, 60, None, None, 2) == (100.0, 100.0 + 2 * 86400 / 60)
    assert period(100.0, 1, 500.0, 900.0, None) == (500.0, 900.0)
    with pytest.raises(ValueError):
        period(100.0, 1, None, 900.0, 2)
    with pytest.raises(ValueError):
        period(100.0, 1, 500.0, 400.0, None)


@pytest.mark.parametrize("scale", [1, 60])
def test_recalibrate_from_database(tmp_path, base, scale):
    """배속 기록도 컴프레서 시간으로 바꿔 쓴다. 정한 기간 밖(뒤쪽 고장)은 섞이지 않는다."""
    t0 = 1_767_000_000.0
    df = frame(48, seed=84, offset=0.5, step_at_h=24, step={"vibration": 5.0}, t0=t0 * scale)
    df = df.iloc[::scale].reset_index(drop=True)
    db = tmp_path / "m.sqlite"
    storage = Storage(db, SIGNALS, scale)
    storage.write_many([(r.ts / scale, {s: getattr(r, s) for s in SIGNALS}) for r in df.itertuples()])
    storage.close()
    got = recalibrate_db(base, db, "offset", scale, days=1)
    early = df[df.ts < t0 * scale + 86400]
    want = base.recalibrate(base.windows(early), "offset")
    np.testing.assert_allclose(got.targets[1].coef, want.targets[1].coef)
    assert suspects(base, got) == ["vibration"]  # 고장 방향으로 크게 치우친 대상은 점검하라고 알린다


def test_end_to_end_on_pseudo_real(tmp_path):
    """진동이 큰 가상 실물: 공통 모델은 정상 구간 내내 알람이고, 재보정하면 알람 없이 고장을 잡는다."""
    sources = load_sources()
    sources["faults"]["scenarios"]["quick"] = [{"fault": "bearing", "start_h": 14, "duration_h": 20}]
    shift = {f"vibration.{k}": {"scale": 2.5} for k in ("base_mm_s", "speed_gain_mm_s", "load_gain_mm_s")}
    batch = {
        "name": "t", "seed": 5, "start_date": "2026-01-05", "sample_s": 10, "repeats": 1,
        "splits": {"pr": {"units": [900, 900], "scenarios": ["normal", "quick"], "shift": shift}},
        "end": {"after_faults_h": 1, "after_trip_h": 1, "normal_h": 36, "max_h": 60},
    }
    run_batch(batch, tmp_path / "t", 1, sources)
    model = NormalBehaviorModel.load(ROOT / "models" / "nbm_v3.json")
    args = (tmp_path / "t", tmp_path / "t", model, ROOT / "models" / "rul_v4.json", None)
    runs, results, models = recalib_test.run(*args, ["offset"], [1], hold_days=1)
    assert set(models[900]) == {"none", "offset_1d"}
    rows = recalib_test.evaluate_all(
        tmp_path / "out", runs, results, recalib_test.combos(["offset"], [1]),
        {"model": "nbm_v3", "batch": "t", "normal_batch": "t", "rul": "rul_v4", "hold_days": 1},
    )
    none, offset = rows
    assert none["normal_alarm_ratio"] > 0.5 and none["detected"] == 0  # 처음부터 켜져 있는 알람은 탐지가 아니다
    assert offset["normal_alarm_ratio"] == 0 and offset["detected"] == 1 and offset["fault_accuracy"] == 1
    assert offset["residual_max"] < none["residual_max"]
    assert offset["rul_within_0.5"] is not None
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"summary.csv", "runs.csv", "residuals.csv", "report.md"}
    with pytest.raises(SystemExit):  # 재보정에 쓴 구간에서 오탐을 세지 않는다
        recalib_test.run(*args, ["offset"], [2], hold_days=1)
