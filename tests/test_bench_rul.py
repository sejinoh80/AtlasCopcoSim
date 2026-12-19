"""7단계 RUL 비교 모델 (bench.rul): 특징(켜짐 조건은 지금 쓰는 모델과 같음, 미래를 안 씀), 학습·추정, 저장, 적용 스크립트."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.rul import CnnRulModel, GbmModel, LstmRulModel, RfModel, load
from common.config import load_yaml
from pdm.rul.model import RulModel
from scoring import predict_rul
from scoring.predictions import read_predictions
from tests.test_rul import frame, nbm, rul_cfg

H = 3600.0
COMMON = {"smooth_h": 2, "seq_len": 12, "cv_folds": 2, "seed": 0}
PARAMS = {
    "rf": {"n_estimators": 50, "min_samples_leaf": 3, "max_features": 0.5} | COMMON,
    "gbm": {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 5} | COMMON,
    "lstm": {"hidden": 8, "epochs": 30, "batch_size": 64, "learning_rate": 0.005, "weight_decay": 0.0,
             "device": "cpu"} | COMMON,
    "cnn": {"channels": 8, "kernel": 3, "epochs": 30, "batch_size": 64, "learning_rate": 0.005, "weight_decay": 0.0,
            "device": "cpu"} | COMMON,
}
CLASSES = {"rf": RfModel, "gbm": GbmModel, "lstm": LstmRulModel, "cnn": CnnRulModel}
RATES = (0.0015, 0.002, 0.003, 0.004)  # 오일 압력 강하 rate × (t - 20)^2 [bar], 기준선 1 bar


def fail_h(rate: float, wear_from_h: float = 20.0) -> float:
    return wear_from_h + math.sqrt(1.0 / rate)


def base() -> RulModel:
    return RulModel(rul_cfg(), nbm())


@pytest.fixture(scope="module")
def training():
    """개체 넷(열화 속도만 다름)의 학습 행과 정답 RUL."""
    model = CLASSES["lstm"](base(), PARAMS["lstm"])  # 시퀀스까지 만든다
    parts = []
    for u, rate in enumerate(RATES):
        rows, seq, _ = model.features(frame(fail_h(rate) + 2, rate=rate, seed=u))
        keep = (rows["ts"] < fail_h(rate) * H).to_numpy()
        parts.append((rows[keep].reset_index(drop=True), seq[keep], (fail_h(rate) * H - rows["ts"][keep].to_numpy()) / H,
                      np.full(keep.sum(), u)))
    return (pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]))


def test_yaml_matches_models():
    c = load_yaml("bench.yaml")
    for kind, p in PARAMS.items():
        assert set(c[f"rul_{kind}"]) == set(p), kind


def test_features_follow_base_gating_and_are_causal():
    model = CLASSES["lstm"](base(), PARAMS["lstm"])
    rows, seq, grid = model.features(frame(30, wear_from_h=1000))
    assert rows.empty and len(grid) > 0  # 건강한 기계: 켜지지 않는다 (0점을 정한 뒤 구간은 있다)
    df = frame(fail_h(0.002))
    rows, seq, grid = model.features(df)
    assert not rows.empty and set(rows["target"]) == {"oil_pressure"} and set(rows["fault"]) == {"oil_filter"}
    assert seq.shape == (len(rows), 12, 4)
    first = RulModel(rul_cfg(), nbm()).estimate(df)
    first_on = next(e.ts for e in first if e.rul_h is not None)
    assert rows["ts"].min() <= first_on  # 지금 쓰는 모델(rul)과 같은 켜짐 조건 (rul은 추세를 맞출 수 있을 때부터 낸다)
    assert rows["frac"].iloc[-1] == pytest.approx(1.0, abs=0.1)  # 고장 시점에 기준선 근처
    cut = 35 * H
    part, part_seq, _ = model.features(df[df.ts < cut])
    pd.testing.assert_frame_equal(part, rows[rows.ts <= part.ts.max()].reset_index(drop=True))
    np.testing.assert_allclose(part_seq, seq[: len(part)])


@pytest.mark.parametrize("kind", ["rf", "gbm", "lstm", "cnn"])
def test_fit_and_estimate(kind, training, tmp_path):
    if kind in ("lstm", "cnn"):
        pytest.importorskip("torch")  # PyTorch가 없는 PC에서는 딥러닝 시험만 건너뛴다
    rows, seq, rul, units = training
    model = CLASSES[kind](base(), PARAMS[kind])
    model.fit(rows, seq if model.sequence else np.zeros((0, 12, 4)), rul, units)
    assert model.q[0] <= model.q[1] and model.info["rows"] == len(rul)
    rate = 0.0025  # 학습에 없던 속도
    preds = model.estimate(frame(fail_h(rate) + 2, rate=rate, seed=9))
    on = [p for p in preds if p.rul_h is not None]
    assert on and all(p.fault == "oil_filter" and p.lo_h <= p.rul_h <= p.hi_h for p in on)
    # 고장 10시간 전쯤의 예측이 정답의 절반~두 배 안 (작은 합성 데이터라 느슨하게 본다)
    near = min(on, key=lambda p: abs(p.ts - (fail_h(rate) - 10) * H))
    truth = fail_h(rate) - near.ts / H
    assert truth / 2 <= near.rul_h <= truth * 2
    model.save(tmp_path / "m.pkl")
    assert load(tmp_path / "m.pkl").estimate(frame(30, seed=9, rate=rate)) == model.estimate(frame(30, seed=9, rate=rate))


def test_predict_script_reads_pkl(training, tmp_path):
    rows, seq, rul, units = training
    model = GbmModel(base(), PARAMS["gbm"])
    model.fit(rows, seq, rul, units)
    model.save(tmp_path / "g.pkl")
    db = tmp_path / "runs" / "r.sqlite"
    db.parent.mkdir()
    from pdm.storage import Storage

    df = frame(40, rate=0.0025, seed=3)
    signals = [c for c in df.columns if c != "ts"]
    st = Storage(db, signals, 1)
    st.write_many([(row.ts, {s: getattr(row, s) for s in signals}) for row in df.iloc[::5].itertuples()])
    st.close()
    out = tmp_path / "p.csv"
    n = predict_rul.predict_run((Path(tmp_path / "g.pkl"), db, out, 1.0))
    assert n > 0 and len([p for p in read_predictions(out) if p.rul_h is not None]) == n
