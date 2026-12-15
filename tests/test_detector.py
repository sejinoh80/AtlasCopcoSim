"""탐지기: 조금씩 이어서 판정한 결과가 한 번에 판정한 결과와 같은지, 재시작과 모델 교체, 결과 읽기."""

import math

import numpy as np
import pandas as pd
import pytest

from pdm.anomaly.model import NormalBehaviorModel
from pdm.detector import Detector, read_results
from pdm.storage import Storage
from tests.test_anomaly import cfg, frame, training_windows

T0 = 1_767_000_000.0  # 구간 길이(600초)의 배수
SIGNALS = ["state", "motor_speed", "discharge_pressure", "fad", "vibration"]


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    model = NormalBehaviorModel(cfg())
    model.fit(training_windows(model))
    path = tmp_path_factory.mktemp("model") / "m.json"
    model.save(path)
    return path


def measurements(scale: float) -> pd.DataFrame:
    """컴프레서 시간 30시간, 10 h에 진동 상승. 배속이면 실제 시각 1초 = 컴프레서 시간 scale초로 샘플링."""
    df = frame(30, seed=5, step_at_h=10, step={"vibration": 1.5}, t0=T0 * scale)
    df = df.iloc[:: int(scale)].reset_index(drop=True)
    return df.assign(ts=df["ts"] / scale)  # DB에는 실제 시각


def write(path, scale: float) -> Storage:
    return Storage(path, SIGNALS, scale)


def feed(storage: Storage, df: pd.DataFrame) -> None:
    storage.write_many([(row.ts, {s: getattr(row, s) for s in SIGNALS}) for row in df.itertuples()])


def expected(model_file, df: pd.DataFrame, scale: float):
    """한 번에 판정한 결과 (scoring.detect와 같은 경로)."""
    model = NormalBehaviorModel.load(model_file)
    c = df.assign(ts=df["ts"] * scale)
    return model.detect(c), model.scores(c)


@pytest.mark.parametrize("scale", [1, 60])
def test_incremental_equals_batch(tmp_path, model_file, scale):
    df = measurements(scale)
    db = tmp_path / "m.sqlite"
    storage = write(db, scale)
    detector = None
    for idx in np.array_split(np.arange(len(df)), 37):  # 구간 경계와 맞지 않게 잘라 넣는다
        feed(storage, df.iloc[idx])
        detector = detector or Detector(db, model_file, scale)
        detector.step()
    alarms, scores = expected(model_file, df, scale)
    assert alarms, "시험 데이터에서 알람이 나야 비교가 의미 있다"

    res = read_results(db)
    want = pd.DataFrame(
        [(a.start / scale, math.nan if math.isinf(a.end) else a.end / scale, a.fault, a.target) for a in alarms],
        columns=["start_ts", "end_ts", "fault", "target"],
    )
    pd.testing.assert_frame_equal(res.alarms, want)
    # 마지막 구간은 다음 구간 데이터가 들어와야 끝난 것으로 본다. 한 번에 판정한 쪽은 덜 찬 구간도 쓰므로 그 앞까지 비교
    scores = scores[scores.index <= res.scores["ts"].max() * scale]
    pivot = res.scores.pivot(index="ts", columns="target", values="score")[list(scores.columns)]
    np.testing.assert_allclose(pivot.to_numpy(), scores.to_numpy())
    np.testing.assert_allclose(pivot.index.to_numpy() * scale, scores.index.to_numpy())
    alarm = res.active.iloc[0]
    assert (alarm["fault"], alarm["target"]) == ("bearing", "vibration")
    latest = res.latest()
    assert latest.loc["vibration", "score"] >= 1
    assert latest.loc["vibration", "measured"] > latest.loc["vibration", "expected"]
    storage.close()
    detector.close()


def test_restart_and_model_change(tmp_path, model_file):
    df = measurements(1)
    db = tmp_path / "m.sqlite"
    storage = write(db, 1)
    half = len(df) // 2
    feed(storage, df.iloc[:half])
    first = Detector(db, model_file)
    first.step()
    first.close()
    feed(storage, df.iloc[half:])
    second = Detector(db, model_file)  # 이어서 처리한다
    second.step()
    second.close()
    once = tmp_path / "once.sqlite"
    other = write(once, 1)
    feed(other, df)
    single = Detector(once, model_file)
    single.step()
    single.close()
    a, b = read_results(db), read_results(once)
    pd.testing.assert_frame_equal(a.scores, b.scores)
    pd.testing.assert_frame_equal(a.alarms, b.alarms)
    assert a.model_name == "m" and a.targets[1]["fault"] == "bearing"

    # 모델이 바뀌면 처음부터 다시 계산한다 (기준값을 크게 올리면 알람이 사라진다)
    changed = tmp_path / "m2.json"
    model = NormalBehaviorModel.load(model_file)
    for t in model.targets:
        t.threshold *= 100
    model.save(changed)
    third = Detector(db, changed)
    third.step()
    third.close()
    c = read_results(db)
    assert c.model_name == "m2" and c.alarms.empty
    assert len(c.scores) == len(a.scores)
    storage.close()
    other.close()


def test_missing_signal_and_empty_db(tmp_path, model_file):
    db = tmp_path / "m.sqlite"
    assert read_results(db) is None
    signals = [s for s in SIGNALS if s != "vibration"]
    storage = Storage(db, signals, 1)
    assert read_results(db) is None  # 탐지기가 아직 처리하지 않았다
    with pytest.raises(ValueError):
        Detector(tmp_path / "none.sqlite", model_file)  # 측정값 표가 없다
    detector = Detector(db, model_file)
    assert detector.step() == 0  # 측정값이 아직 없다
    df = measurements(1)
    storage.write_many([(row.ts, {s: getattr(row, s) for s in signals}) for row in df.itertuples()])
    assert detector.step() > 0
    res = read_results(db)
    assert set(res.scores["target"]) == {"fad"}  # 진동 신호가 없으면 그 대상은 건너뛴다
    storage.close()
    detector.close()
