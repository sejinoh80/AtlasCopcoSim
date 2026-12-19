"""이상탐지 모델(NBM 방법론의 다항 회귀): 구간 평균, 학습, 판정, 저장, 처음부터 끝까지."""

import math

import numpy as np
import pandas as pd
import pytest

from common.config import load_yaml
from datagen.batch import load_sources, run_batch
from pdm.anomaly.features import windows
from pdm.anomaly.model import NormalBehaviorModel, design
from scoring import detect
from scoring.score import score_batch
from scoring.train_anomaly import train
from scoring.truth import read_batch

H = 3600.0
COEF = {  # 합성 데이터의 참값: design()의 [1, s, s², s³, p, p·s] 계수
    "fad": [0.5, 3.0, 0.4, -0.05, -0.3, 0.1],
    "vibration": [0.8, 0.6, 0.1, 0.0, 0.0, 0.0],
}


def cfg(**changes) -> dict:
    c = {
        "window_s": 600, "steady_s": 600, "min_coverage": 0.5, "persist_windows": 3, "release_ratio": 0.7,
        "threshold": {"margin": 1.3, "floor": 3.0},
        "targets": {
            "fad": {"signal": "fad", "direction": -1, "fault": "air_filter", "tau_h": 2},
            "vibration": {"signal": "vibration", "direction": 1, "fault": "bearing", "tau_h": 2},
        },
    }
    return c | changes


def frame(hours: float, seed: int, offset: float = 0.0, step_at_h: float | None = None,
          step: dict | None = None, t0: float = 0.0) -> pd.DataFrame:
    """1초 간격 합성 측정값. 회전수는 천천히 오르내리고, 신호 = 참값 식 + 개체 치우침 + 잡음."""
    rng = np.random.default_rng(seed)
    n = int(hours * H)
    ts = t0 + np.arange(n, dtype=float)
    speed = 2500 + 1200 * np.sin(2 * np.pi * ts / (5 * H)) + rng.normal(0, 20, n)
    pressure = 7 + 0.05 * np.sin(2 * np.pi * ts / (3 * H)) + rng.normal(0, 0.01, n)
    df = pd.DataFrame({"ts": ts, "state": 2, "motor_speed": speed, "discharge_pressure": pressure})
    X = design(df)
    for name, c in COEF.items():
        df[name] = X @ np.asarray(c) + offset + rng.normal(0, 0.05, n)
    if step_at_h is not None:
        after = ts >= t0 + step_at_h * H
        for name, size in step.items():
            df.loc[after, name] += size
    return df


def training_windows(model, units=4) -> pd.DataFrame:
    parts = []
    for u in range(units):
        w = model.windows(frame(24, seed=u, offset=0.02 * (u - 1.5)))
        w["run"], w["unit"] = f"r{u}", u
        parts.append(w)
    return pd.concat(parts)


@pytest.fixture(scope="module")
def fitted() -> NormalBehaviorModel:
    model = NormalBehaviorModel(cfg())
    model.fit(training_windows(model))
    return model


def test_windows_use_only_steady_loaded_samples():
    df = frame(2, seed=0)
    df.loc[(df["ts"] >= 3000) & (df["ts"] < 3100), "state"] = 3  # 100초 무부하
    w = windows(df, ["fad"], 600, 600, 0.5)
    # 처음 600초는 부하 직후라 버리고, 무부하 뒤 600초(3100~3700)도 버린다
    # → 3000~3600 구간은 샘플 0개로 빠지고, 3600~4200 구간은 500개(≥ 300)라 남는다
    assert list(w.index) == [1200, 1800, 2400, 3000, 4200, 4800, 5400, 6000, 6600, 7200]
    assert w.loc[1200, "fad"] == pytest.approx(df.loc[(df.ts >= 600) & (df.ts < 1200), "fad"].mean())
    # 덜 찬 마지막 구간(200개 < 300)은 버려지고, 끝난 구간 값은 나중에 읽어도 같다 (미래를 안 씀)
    part = windows(df[df.ts < 6800], ["fad"], 600, 600, 0.5)
    assert list(part.index) == list(w.index[:-1])
    pd.testing.assert_frame_equal(part, w.iloc[:-1])
    assert windows(df.iloc[:0], ["fad"], 600, 600, 0.5).empty


def test_fit_recovers_relation_and_calibrates(fitted):
    fad, vib = fitted.targets
    # 예측식: 잡음이 구간 평균으로 줄어 참값을 거의 그대로 찾는다
    win = fitted.windows(frame(24, seed=99))
    pred = design(win) @ np.asarray(fad.coef)
    true = design(win) @ np.asarray(COEF["fad"])
    assert np.max(np.abs(pred - true)) < 0.05
    # σ에는 개체 치우침(±0.03)이 들어가 구간 평균의 잡음(0.05/√600 ≈ 0.002)보다 훨씬 크다
    assert 0.01 < fad.sigma < 0.06
    assert fad.threshold >= 3.0 and vib.threshold >= 3.0
    assert set(fitted.info["cv_peak"]) == {"fad", "vibration"}
    assert fitted.info["skipped_targets"] == []
    with pytest.raises(ValueError, match="2대"):
        NormalBehaviorModel(cfg()).fit(training_windows(fitted, units=1))


def test_detects_step_in_fault_direction_only(fitted):
    vib = fitted.targets[1]
    step = 8 * vib.sigma
    alarms = fitted.detect(frame(30, seed=50, step_at_h=10, step={"vibration": step}))
    assert len(alarms) == 1
    a = alarms[0]
    assert (a.fault, a.target, a.end) == ("bearing", "vibration", math.inf)
    # 기준 초과가 3구간(30분) 이어져야 켜진다. 평활(τ 2 h) 때문에 몇 시간 늦다
    assert 10.5 * H <= a.start < 16 * H
    # 반대 방향(진동 감소)과 정상 데이터는 알람 없음
    assert fitted.detect(frame(30, seed=50, step_at_h=10, step={"vibration": -step})) == []
    assert fitted.detect(frame(30, seed=51)) == []


def test_alarm_turns_off_after_recovery(fitted):
    fad = fitted.targets[0]
    df = frame(40, seed=60, step_at_h=5, step={"fad": -8 * fad.sigma})
    df.loc[df.ts >= 15 * H, "fad"] += 8 * fad.sigma  # 15 h에 원래대로
    (a,) = fitted.detect(df)
    assert a.fault == "air_filter" and 15 * H < a.end < 25 * H


def test_detection_is_causal(fitted):
    vib = fitted.targets[1]
    df = frame(30, seed=70, step_at_h=10, step={"vibration": 8 * vib.sigma})
    full = fitted.detect(df)
    cut = 20 * H
    assert full[0].start < cut
    part = fitted.detect(df[df.ts < cut])
    assert [a.start for a in part] == [a.start for a in full if a.start < cut]


def test_save_load_roundtrip(fitted, tmp_path):
    path = tmp_path / "m.json"
    fitted.save(path)
    loaded = NormalBehaviorModel.load(path)
    df = frame(12, seed=80, step_at_h=3, step={"vibration": 1.0})
    pd.testing.assert_frame_equal(loaded.scores(df), fitted.scores(df))
    assert loaded.detect(df) == fitted.detect(df)
    path.write_text(path.read_text().replace('"version": 2', '"version": 1'))
    with pytest.raises(ValueError, match="버전"):
        NormalBehaviorModel.load(path)


def test_missing_signal_skips_target():
    model = NormalBehaviorModel(cfg())
    model.fit(training_windows(model).drop(columns="vibration"))
    assert [t.name for t in model.targets] == ["fad"]
    assert model.info["skipped_targets"] == ["vibration"]
    # 진동 열이 없는 측정값에도 그대로 쓸 수 있다
    assert list(model.scores(frame(6, seed=1).drop(columns="vibration")).columns) == ["fad"]


def test_end_to_end_on_small_batch(tmp_path):
    """작은 일괄 생성 → 학습(학습용 개체 정상 구간) → 적용 → 채점."""
    src = load_sources()
    src["faults"]["scenarios"] |= {
        "wear": [{"fault": "bearing", "start_h": 2, "duration_h": 3, "scale": 2}],
    }
    batch_cfg = {
        "name": "t", "seed": 11, "start_date": "2026-01-05", "sample_s": 1, "workers": None,
        "units": {"train": [0, 2], "test": [3, 3]}, "scenarios": ["normal", "wear"], "repeats": 1,
        "end": {"after_faults_h": 0.5, "after_trip_h": 0.1, "normal_h": 6, "max_h": 8},
    }
    batch = tmp_path / "batch"
    run_batch(batch_cfg, batch, workers=1, sources=src)

    acfg = load_yaml("anomaly.yaml")
    for t in acfg["targets"].values():
        t["tau_h"] = 1  # 짧은 실행이라 평활을 줄인다
    # 학습용 개체가 3대뿐이라 개체 간 차이를 다 보지 못한다 (시험용 개체의 진동이 그 범위 밖).
    # 이 시험은 성능이 아니라 학습 → 적용 → 채점 연결을 보므로 기준값 바닥을 올린다
    acfg["threshold"]["floor"] = 8.0
    model = train(batch, acfg, workers=1)
    assert model.info["units"] == [0, 1, 2]
    assert all(t.sigma > 0 and t.threshold >= 8.0 for t in model.targets)
    path = tmp_path / "model.json"
    model.save(path)

    out = tmp_path / "det"
    detect.run(batch, path, out, workers=1)
    truths = read_batch(batch, "test")
    scores, summary = score_batch(truths, out, 600)
    rows = {r["group"]: r for r in summary}
    assert rows["wear"]["detected"] == 1
    assert rows["wear"]["fault_accuracy"] == 1.0
    assert rows["전체"]["false_alarms"] == 0


def test_windows_follow_time_not_sample_count():
    """샘플 간격이 60초여도(×60 운전) 구간·부하 판정은 시간 기준이라 1초 샘플과 같은 구간이 나온다."""
    df = frame(6, seed=3)
    df.loc[(df["ts"] >= 7200) & (df["ts"] < 7800), "state"] = 3
    fine = windows(df, ["fad"], 600, 600, 0.5)
    coarse = windows(df.iloc[::60], ["fad"], 600, 600, 0.5)
    assert list(coarse.index) == list(fine.index)
    assert np.allclose(coarse["fad"], fine["fad"], atol=0.1)
    # 측정이 끊기면 그 뒤는 새 부하 운전으로 본다 (부하 직후 600초는 쓰지 않음)
    gap = df[(df["ts"] < 3000) | (df["ts"] >= 4000)]
    cut = windows(gap, ["fad"], 600, 600, 0.5)
    assert 4200 not in cut.index  # 4000~4200은 부하 직후
    assert 4800 not in cut.index and 4800 in fine.index  # 4600~4800의 200개뿐 (< 300)
    assert 5400 in cut.index
