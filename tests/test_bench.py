"""7단계 비교 모델 (bench.anomaly): 학습, 고장 방향 판정, 미래를 안 씀, 저장, 적용 스크립트."""

import pandas as pd
import pytest

from bench.anomaly import GbrModel, IForestModel, load
from common.config import load_yaml
from scoring import detect
from tests.test_anomaly import cfg, frame, training_windows

GBR = {"inputs": ["motor_speed", "discharge_pressure"], "max_iter": 100, "learning_rate": 0.1,
       "max_leaf_nodes": 15, "min_samples_leaf": 20}
IFOREST = {"features": ["motor_speed", "discharge_pressure", "fad", "vibration"], "n_estimators": 100,
           "max_samples": 256, "tau_h": 2, "seed": 0}


@pytest.fixture(scope="module")
def gbr() -> GbrModel:
    model = GbrModel(cfg(), GBR)
    model.fit(training_windows(model))
    return model


@pytest.fixture(scope="module")
def iforest() -> IForestModel:
    model = IForestModel(cfg(), IFOREST)
    model.fit(training_windows(model))
    return model


def test_bench_yaml_matches_models():
    c = load_yaml("bench.yaml")
    assert set(c["gbr"]) == set(GBR) and set(c["iforest"]) == set(IFOREST)


def test_gbr_detects_fault_direction_only(gbr):
    assert [ch.name for ch in gbr.channels] == ["fad", "vibration"]
    assert all(ch.threshold >= 3.0 and ch.scale > 0 for ch in gbr.channels)
    assert gbr.detect(frame(24, seed=10)) == []  # 처음 보는 정상 기계
    alarms = gbr.detect(frame(24, seed=11, step_at_h=6, step={"fad": -0.5}))
    assert alarms and alarms[0].fault == "air_filter" and 6 * 3600 < alarms[0].start <= 10 * 3600
    assert gbr.detect(frame(24, seed=12, step_at_h=6, step={"fad": +0.5})) == []  # 토출량이 늘면 고장이 아니다


def test_iforest_scores_any_signal_without_fault_name(iforest):
    ch = iforest.channels[0]
    assert ch.name == "iforest" and ch.fault == "" and ch.scale > 0
    assert iforest.detect(frame(24, seed=10)) == []
    # 두 신호가 정상 범위(회전수에 따라 약 1.5 오르내림)를 함께 벗어나는 변화
    alarms = iforest.detect(frame(24, seed=11, step_at_h=6, step={"vibration": 3.0, "fad": -3.0}))
    assert alarms and alarms[0].fault == "" and alarms[0].start > 6 * 3600
    # Isolation Forest의 약점: 범위 안에서 운전점과의 관계만 어긋나거나 한 신호만 벗어나면 점수가 잘 오르지 않는다
    assert iforest.detect(frame(24, seed=11, step_at_h=6, step={"vibration": 0.5})) == []


@pytest.mark.parametrize("name", ["gbr", "iforest"])
def test_detection_is_causal(name, request):
    model = request.getfixturevalue(name)
    df = frame(24, seed=11, step_at_h=6, step={"fad": -0.5, "vibration": 0.5})
    full = model.score_windows(model.windows(df))
    part = model.score_windows(model.windows(df[df.ts < 10 * 3600]))
    pd.testing.assert_frame_equal(part, full.loc[part.index])


def test_save_load_and_detect_script(gbr, tmp_path, monkeypatch):
    monkeypatch.setattr(detect, "MODEL_DIR", tmp_path)
    gbr.save(tmp_path / "g.pkl")
    path = detect.model_path("g")
    assert path.suffix == ".pkl"
    again = detect.load_model(path)
    df = frame(24, seed=11, step_at_h=6, step={"fad": -0.5})
    assert again.detect(df) == gbr.detect(df)
    assert load(path).channels[0].threshold == gbr.channels[0].threshold
    with pytest.raises(SystemExit):
        detect.model_path("없음")


def test_needs_two_units():
    model = GbrModel(cfg(), GBR)
    win = training_windows(model, units=1)
    with pytest.raises(ValueError, match="2대"):
        model.fit(win)
    with pytest.raises(ValueError, match="입력 신호"):
        IForestModel(cfg(), IFOREST | {"features": ["fad", "oil_temp"]}).fit(training_windows(model))


# --- 딥러닝 (bench.deep) --------------------------------------------------------------------------

AE = {"features": ["motor_speed", "discharge_pressure", "fad", "vibration"], "hidden": [16], "latent": 2,
      "epochs": 60, "batch_size": 128, "learning_rate": 0.003, "weight_decay": 0.0, "seed": 0, "device": "cpu"}
LSTM = {"inputs": ["motor_speed", "discharge_pressure"], "history_h": 2, "hidden": 16, "epochs": 60,
        "batch_size": 128, "learning_rate": 0.003, "weight_decay": 0.0, "seed": 0, "device": "cpu"}


@pytest.fixture(scope="module")
def ae():
    pytest.importorskip("torch")  # PyTorch가 없는 PC에서는 딥러닝 시험만 건너뛴다
    from bench.deep import AeModel

    model = AeModel(cfg(), AE)
    model.fit(training_windows(model))
    return model


@pytest.fixture(scope="module")
def lstm():
    pytest.importorskip("torch")  # PyTorch가 없는 PC에서는 딥러닝 시험만 건너뛴다
    from bench.deep import LstmModel

    model = LstmModel(cfg(), LSTM)
    model.fit(training_windows(model))
    return model


def test_deep_yaml_matches_models():
    c = load_yaml("bench.yaml")
    assert set(c["ae"]) == set(AE) and set(c["lstm"]) == set(LSTM)


def test_lstm_detects_fault_direction_only(lstm):
    assert [ch.name for ch in lstm.channels] == ["fad", "vibration"]
    assert lstm.detect(frame(24, seed=10)) == []
    alarms = lstm.detect(frame(24, seed=11, step_at_h=6, step={"fad": -0.5}))
    assert alarms and alarms[0].fault == "air_filter" and 6 * 3600 < alarms[0].start <= 10 * 3600
    assert lstm.detect(frame(24, seed=12, step_at_h=6, step={"fad": +0.5})) == []


def test_lstm_context_columns(lstm):
    df = frame(3, seed=0)
    df.loc[(df.ts >= 3600) & (df.ts < 5400), ["state", "motor_speed"]] = [4, 0.0]  # 30분 슬립
    win = lstm.windows(df)
    n = lstm.steps()
    assert n == 12 and f"ctx_loaded_{n - 1}" in win
    last = win.iloc[-1]
    assert win.index[-1] == 10800 and last[f"ctx_loaded_{n - 1}"] == 1.0  # 지금 구간은 부하
    assert win.iloc[0]["ctx_speed_0"] == 0.0  # 기록 전은 정지로 본다
    # 마지막 구간의 운전 흐름은 4200~10800에 끝나는 12칸이고, 처음 세 칸(4200, 4800, 5400)이 슬립이다
    loaded = [last[f"ctx_loaded_{k}"] for k in range(n)]
    speed = [last[f"ctx_speed_{k}"] for k in range(n)]
    assert loaded[:3] == [0.0, 0.0, 0.0] and min(loaded[3:]) == 1.0 and speed[:3] == [0.0, 0.0, 0.0]


def test_ae_reconstruction_spreads_error(ae):
    """오토인코더는 잔차가 재구성 전체로 퍼져, 한 신호의 작은 변화에는 둔하다. 큰 변화는 고장 종류와 함께 잡는다."""
    assert ae.detect(frame(24, seed=10)) == []
    alarms = ae.detect(frame(24, seed=11, step_at_h=6, step={"vibration": 0.5}))
    assert alarms and alarms[0].fault == "bearing"


@pytest.mark.parametrize("name", ["ae", "lstm"])
def test_deep_detection_is_causal_and_saves(name, request, tmp_path, monkeypatch):
    model = request.getfixturevalue(name)
    df = frame(24, seed=11, step_at_h=6, step={"fad": -0.5, "vibration": 0.5})
    full = model.score_windows(model.windows(df))
    part = model.score_windows(model.windows(df[df.ts < 10 * 3600]))
    pd.testing.assert_frame_equal(part, full.loc[part.index], atol=1e-9)
    monkeypatch.setattr(detect, "MODEL_DIR", tmp_path)
    model.save(tmp_path / f"{name}.pkl")
    again = detect.load_model(detect.model_path(name))
    assert again.detect(df) == model.detect(df)
