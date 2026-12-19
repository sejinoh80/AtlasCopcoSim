"""탐지기: 조금씩 이어서 판정한 결과가 한 번에 판정한 결과와 같은지, 재시작과 모델 교체, 결과 읽기."""

import math

import numpy as np
import pandas as pd
import pytest

from pdm.anomaly.model import NormalBehaviorModel
from pdm.detector import Detector, read_results, run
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


# --- RUL -------------------------------------------------------------------------


@pytest.mark.parametrize("scale, offset_s, first", [(1, 0, 0), (60, 0, 0), (1, 90, 1), (60, 90, 1), (60, 90, 5)])
def test_rul_incremental_equals_batch(tmp_path, scale, offset_s, first):
    """탐지기가 조금씩 계산한 RUL이 RUL 모델로 한 번에 계산한 것(scoring.predict_rul 경로)과 같다.

    first: 실시간 실행처럼 샘플 몇 개만 쌓여 첫 구간이 아직 안 끝났을 때 탐지기가 처음 도는 경우. 기록은 구간 중간에 시작한다.
    """
    from pdm.rul.model import RulModel
    from tests.test_rul import frame as wear_frame, nbm, rul_cfg

    anomaly_file, rul_file = tmp_path / "a.json", tmp_path / "r.json"
    nbm().save(anomaly_file)
    RulModel(rul_cfg(), nbm()).save(rul_file)
    c = wear_frame(40, wear_from_h=15)
    c.loc[(c.ts >= 25 * 3600) & (c.ts < 28 * 3600), "state"] = 4  # 3시간 슬립: 운전 시간·가동률이 달력 시간과 달라진다
    c = c.iloc[::scale].reset_index(drop=True)
    c["ts"] += T0 * scale + offset_s  # 컴프레서 시간
    signals = [s for s in c.columns if s != "ts"]
    db = tmp_path / "m.sqlite"
    storage = Storage(db, signals, scale)
    detector = None
    for idx in [np.arange(first), *np.array_split(np.arange(first, len(c)), 23)]:
        if not len(idx):
            continue
        part = c.iloc[idx]
        storage.write_many([(row.ts / scale, {s: getattr(row, s) for s in signals}) for row in part.itertuples()])
        detector = detector or Detector(db, anomaly_file, scale, rul_file)
        detector.step()
    res = read_results(db)
    assert res.rul_model_name == "r" and {t["name"] for t in res.rul_targets} == {"oil_pressure", "fad", "vibration"}

    until = float(detector._state("rul_until"))
    want = [e for e in RulModel.load(rul_file).estimate(c) if e.ts <= until]
    got = res.estimates
    assert any(e.rul_h is not None for e in want), "추정이 나와야 비교가 의미 있다"
    np.testing.assert_allclose(got["ts"].to_numpy() * scale, [e.ts for e in want])
    for col in ("rul_h", "lo_h", "hi_h", "run_h", "util"):
        np.testing.assert_allclose(got[col].to_numpy(), [np.nan if getattr(e, col) is None else getattr(e, col)
                                                         for e in want], rtol=1e-9, err_msg=col)
    assert list(got["target"]) == [e.target for e in want]
    assert {"oil_pressure"} <= set(res.health["target"])
    # 슬립 3시간은 운전 시간에 들어가지 않는다
    assert res.health["run_h"].max() == pytest.approx((until - T0 * scale) / 3600 - 3, abs=0.2)
    now = float(got["ts"].iloc[-1]) + 3600 / scale  # 컴프레서 1시간 뒤
    shown = res.rul(now)
    if shown is not None:
        assert shown["rul_h"] == pytest.approx(max(got["rul_h"].iloc[-1] - 1, 0))
    storage.close()
    detector.close()


def test_rul_restarts_when_start_time_is_missing(tmp_path):
    """시작 시각 없이 처리된 DB(이전 탐지기의 버그)는 탐지기를 다시 켜면 처음부터 다시 계산한다."""
    from pdm.rul.model import RulModel
    from tests.test_rul import frame as wear_frame, nbm, rul_cfg

    anomaly_file, rul_file = tmp_path / "a.json", tmp_path / "r.json"
    nbm().save(anomaly_file)
    RulModel(rul_cfg(), nbm()).save(rul_file)
    c = wear_frame(40, wear_from_h=15).iloc[::60]
    signals = [s for s in c.columns if s != "ts"]
    db = tmp_path / "m.sqlite"
    with_rows = Storage(db, signals, 60)
    with_rows.write_many([((row.ts + T0) / 60, {s: getattr(row, s) for s in signals}) for row in c.itertuples()])
    detector = Detector(db, anomaly_file, 60, rul_file)
    detector.step()
    good = read_results(db).estimates
    with detector._db:
        detector._db.execute("DELETE FROM anomaly_state WHERE name = 'rul_start_ts'")
        for table in ("rul_clock", "rul_health", "rul_estimates"):
            detector._db.execute(f"DELETE FROM {table}")
    detector.close()
    again = Detector(db, anomaly_file, 60, rul_file)
    again.step()
    assert not good.empty
    pd.testing.assert_frame_equal(read_results(db).estimates, good)
    with_rows.close()
    again.close()


def test_rul_off_when_models_differ(tmp_path, model_file):
    from pdm.rul.model import RulModel
    from tests.test_rul import nbm, rul_cfg

    rul_file = tmp_path / "r.json"
    RulModel(rul_cfg(), nbm()).save(rul_file)  # 탐지기 모델(model_file)과 다른 이상탐지 모델
    db = tmp_path / "m.sqlite"
    storage = write(db, 1)
    feed(storage, measurements(1))
    detector = Detector(db, model_file, 1, rul_file)
    assert detector.rul is None
    detector.step()
    res = read_results(db)
    assert res.rul_model_name == "" and res.estimates.empty and res.rul(0) is None
    assert Detector(db, model_file, 1, tmp_path / "없음.json").rul is None
    storage.close()
    detector.close()


def test_rul_works_with_recalibrated_model(tmp_path, model_file):
    """RUL 모델 속 이상탐지 모델을 재보정한 것이면 바꿔 끼우고, 다른 모델을 재보정한 것이면 끈다."""
    from pdm.detector import load_rul
    from pdm.rul.model import RulModel
    from tests.test_rul import frame as wear_frame, nbm, rul_cfg

    rul_file = tmp_path / "r.json"
    base = nbm()
    RulModel(rul_cfg(), base).save(rul_file)
    win = base.windows(wear_frame(24, wear_from_h=1000))
    path = tmp_path / "recal.json"
    base.recalibrate(win, "offset").recalibrate(win, "linear").save(path)  # 두 번 재보정해도 처음 모델을 가리킨다
    recal = NormalBehaviorModel.load(path)
    assert recal.fingerprint() != base.fingerprint()
    rul = load_rul(rul_file, recal)
    assert rul is not None and rul.anomaly is recal
    other = NormalBehaviorModel.load(model_file)
    other = other.recalibrate(other.windows(frame(24, seed=3)), "offset")
    assert load_rul(rul_file, other) is None


@pytest.mark.parametrize("scale, warned", [(60, False), (600, False), (900, True)])
def test_warns_when_speed_leaves_windows_empty(tmp_path, model_file, caplog, scale, warned):
    """1초 폴링으로 10분 구간마다 측정이 하나도 없을 수 있는 배속이면 알린다."""
    db = tmp_path / "m.sqlite"
    storage = write(db, scale)
    feed(storage, measurements(scale))
    with caplog.at_level("INFO", logger="detector"):
        run(db, model_file, scale, once=True)
    storage.close()
    assert any("너무 빨라" in r.getMessage() for r in caplog.records) == warned
