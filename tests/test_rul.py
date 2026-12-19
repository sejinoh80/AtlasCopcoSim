"""RUL 모델: 추세 맞춤, 운전 시간, 건강 지표, 추정(미래를 안 씀), 저장, 학습 → 적용 → 채점."""

import math

import numpy as np
import pandas as pd
import pytest

from common.config import ROOT, load_yaml
from datagen.batch import load_sources, run_batch
from pdm.anomaly.model import NormalBehaviorModel, Target, design
from pdm.rul.model import RulModel, RulTarget, Trend, fit_trend, run_clock
from scoring import predict_rul
from scoring.score_rul import Rules, score_batch, summarize
from scoring.train_anomaly import train as train_anomaly
from scoring.train_rul import train as train_rul
from scoring.truth import read_batch

H = 3600.0
NBM_CFG = {"window_s": 600, "steady_s": 600, "min_coverage": 0.5, "persist_windows": 3, "release_ratio": 0.7,
           "threshold": {"margin": 1.3, "floor": 3.0}}


def rul_cfg(**changes) -> dict:
    c = load_yaml("rul.yaml")
    c["baseline_h"] = 2
    c["targets"] = {
        "oil_pressure": {"anomaly": "oil_pressure", "fault": "oil_filter", "hi": "absolute", "threshold": 1.0},
        "fad": {"anomaly": "fad", "fault": "air_filter", "hi": "relative", "threshold": 0.1},
        "vibration": {"anomaly": "vibration", "fault": "bearing", "hi": "speed", "ref_speed_rpm": 6000,
                      "speed_exponent": 1.5, "threshold": 4.0},
    }
    return c | changes


def nbm() -> NormalBehaviorModel:
    """정상값이 상수인 이상탐지 모델: 오일 압력 3 bar, 토출량 10 m³/min, 진동 2 mm/s. σ 0.02, 기준값 3σ."""
    def target(name, direction, fault, value):
        return Target(name, name, direction, fault, 1.0, coef=[value, 0, 0, 0, 0, 0], sigma=0.02, threshold=3.0)

    return NormalBehaviorModel(NBM_CFG, [
        target("oil_pressure", -1, "oil_filter", 3.0), target("fad", -1, "air_filter", 10.0),
        target("vibration", 1, "bearing", 2.0),
    ])


def frame(hours: float, wear_from_h: float = 20.0, rate: float = 0.002, power: float = 2.0,
          seed: int = 0) -> pd.DataFrame:
    """1초 간격, 계속 부하 운전. wear_from_h부터 오일 압력이 rate × (t - wear_from_h)^power [bar] 떨어진다."""
    rng = np.random.default_rng(seed)
    ts = np.arange(int(hours * H), dtype=float)
    drop = rate * np.clip(ts / H - wear_from_h, 0, None) ** power
    return pd.DataFrame({
        "ts": ts, "state": 2, "motor_speed": 3000.0, "discharge_pressure": 7.0,
        "oil_pressure": 3.0 - drop + rng.normal(0, 0.01, len(ts)),
        "fad": 10.0 + rng.normal(0, 0.02, len(ts)), "vibration": 2.0 + rng.normal(0, 0.01, len(ts)),
    })


def test_fit_trend_recovers_hinge_power():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 100, 600)
    y = 0.002 * np.clip(t - 30, 0, None) ** 2 + rng.normal(0, 0.005, len(t))
    tr = fit_trend(t, y, np.ones_like(t), [1, 1.5, 2, 3], 60, 6)
    assert tr.p == 2 and tr.t0 == pytest.approx(30, abs=2) and tr.b == pytest.approx(0.002, rel=0.1)
    assert tr.crossing(10.0) == pytest.approx(30 + math.sqrt(10 / 0.002), rel=0.03)
    # 고장 방향으로 커지지 않으면 맞추지 않는다
    assert fit_trend(t, -np.abs(y), np.ones_like(t), [1, 2], 60, 6) is None
    assert fit_trend(t[:4], y[:4], np.ones(4), [1], 10, 6) is None
    flat = Trend(t0=5, p=1, b=0.5, se=0.1)
    assert (flat.crossing(0.0), flat.crossing(1.0), flat.crossing(1.0, b=-1)) == (5, 7, math.inf)


def test_run_clock_counts_running_and_skips_gaps():
    df = pd.DataFrame({"ts": np.arange(0, 7200, 1.0), "state": 2})
    df.loc[(df.ts >= 1800) & (df.ts < 3600), "state"] = 4  # 30분 슬립 (모터 정지)
    df = df[(df.ts < 5000) | (df.ts >= 6000)]  # 1000초 측정 끊김
    ts, hours = run_clock(df, [1, 2, 3])
    assert hours[-1] == pytest.approx((7200 - 1800 - 1000 - 1) / H, abs=2 / H)
    assert np.all(np.diff(hours) >= 0)


def test_health_indicators():
    model = RulModel(rul_cfg(), nbm())
    win = pd.DataFrame({"motor_speed": [6000.0, 1500.0], "discharge_pressure": 7.0,
                        "oil_pressure": [2.5, 3.0], "fad": [9.0, 10.0], "vibration": [3.0, 2.5]}, index=[600.0, 1200.0])
    hi = model.health(win)
    assert list(hi["oil_pressure"]) == pytest.approx([0.5, 0.0])  # 3 - 실측 [bar]
    assert list(hi["fad"]) == pytest.approx([0.1, 0.0])  # 토출량 감소율
    # 진동은 최대 회전수(6000) 환산: 1500 rpm에서 0.5 증가 = 최대 회전수에서 0.5 / 0.25^1.5 = 4
    assert list(hi["vibration"]) == pytest.approx([1.0, 4.0])
    assert list(hi["vibration_w"]) == pytest.approx([1.0, 0.25**3])
    # 이상탐지 모델에 없는 대상은 건너뛴다
    partial = NormalBehaviorModel(NBM_CFG, [t for t in nbm().targets if t.name != "fad"])
    assert [t.name for t in RulModel(rul_cfg(), partial).usable()] == ["oil_pressure", "vibration"]
    with pytest.raises(ValueError, match="hi는"):
        RulModel(rul_cfg(targets={"x": {"anomaly": "fad", "fault": "f", "hi": "log"}}), nbm())
    with pytest.raises(ValueError, match="speed_exponent"):
        RulModel(rul_cfg(targets={"x": {"anomaly": "fad", "fault": "f", "hi": "speed"}}), nbm())


@pytest.fixture(scope="module")
def wear_run():
    """60시간, 20 h부터 오일 압력 강하 0.002 × (t-20)^2. 기준선 1 bar → 20 + √500 ≈ 42.4 h에 고장."""
    df = frame(60)
    return df, RulModel(rul_cfg(), nbm()).estimate(df)


def test_estimate_follows_the_trend(wear_run):
    df, est = wear_run
    fail_h = 20 + math.sqrt(1.0 / 0.002)
    assert est and all(e.fault == "oil_filter" and e.target == "oil_pressure" for e in est if e.rul_h is not None)
    first = next(e for e in est if e.rul_h is not None)
    assert 20 * H < first.ts < 30 * H  # 이상탐지 점수가 관찰 단계에 들면 켜진다
    for e in est:
        if e.rul_h is not None and 32 * H <= e.ts < fail_h * H:
            true_h = fail_h - e.ts / H
            assert e.rul_h == pytest.approx(true_h, abs=max(0.1 * true_h, 0.5))
            assert e.lo_h <= e.rul_h <= e.hi_h
    assert est[-1].rul_h == 0  # 기준선을 넘었다


def test_estimate_uses_only_past_data(wear_run):
    df, full = wear_run
    cut = 36 * H
    part = RulModel(rul_cfg(), nbm()).estimate(df[df.ts < cut])
    assert part == [e for e in full if e.ts <= cut]


def test_no_estimate_when_healthy():
    model = RulModel(rul_cfg(), nbm())
    assert [e for e in model.estimate(frame(30, wear_from_h=1000)) if e.rul_h is not None] == []
    # 기준선이 없는 대상(학습 전)은 추정하지 않는다
    cfg = rul_cfg()
    del cfg["targets"]["oil_pressure"]["threshold"]
    assert RulModel(cfg, nbm()).estimate(frame(40)) == []


def test_no_estimate_faults():
    with pytest.raises(ValueError, match="no_estimate"):
        RulModel(rul_cfg(no_estimate=["bearing"]), nbm())
    # 기본 설정과 기본 모델은 쿨러를 탐지만 하고 잔여 수명은 예측하지 않는다
    assert "cooler" not in {t["fault"] for t in load_yaml("rul.yaml")["targets"].values()}
    model = RulModel.load(ROOT / load_yaml("pdm.yaml")["rul_model"])
    assert model.cfg["no_estimate"] == ["cooler"]
    assert {t.fault for t in model.targets} == {"air_filter", "oil_filter", "bearing", "oil"}
    assert "cooler" in {t.fault for t in model.anomaly.targets}


def offset_frame(hours: float, offset_bar: float = 0.05, **kw) -> pd.DataFrame:
    """개체 간 차이: 처음부터 오일 압력이 offset_bar 낮은 기계 (2.5σ → 점수 0.83, 알람 기준 1 아래·관찰 0.7 위)."""
    df = frame(hours, **kw)
    df["oil_pressure"] -= offset_bar
    return df


def test_zeroed_scores_equal_smoothing_the_zeroed_residual():
    model = RulModel(rul_cfg(), nbm())
    win = model.anomaly.windows(offset_frame(10))
    start = 0.0
    zeroed = model.zeroed_scores(win, start)
    a = next(t for t in model.anomaly.targets if t.name == "oil_pressure")
    early = win[win.index < start + model.cfg["baseline_h"] * H]
    z0 = np.median(a.direction * (early["oil_pressure"].to_numpy() - 3.0) / a.sigma)
    shifted = win.copy()
    shifted["oil_pressure"] -= a.direction * z0 * a.sigma  # 잔차에서 z0을 뺀 것과 같은 입력
    want = model.anomaly.score_windows(shifted)["oil_pressure"]
    np.testing.assert_allclose(zeroed["oil_pressure"].to_numpy(), want.to_numpy(), atol=1e-9)
    assert model.zeroed_scores(win[win.index < 1.5 * H], start) is None  # 0점 구간이 아직 안 끝났다


def test_offset_machine_needs_wear_to_estimate():
    healthy = offset_frame(30, wear_from_h=1000)
    old = RulModel(rul_cfg(activate_zero=False), nbm())  # rul_v3까지: 보정 전 점수로 켠다
    assert any(e.rul_h is not None for e in old.estimate(healthy))
    new = RulModel(rul_cfg(), nbm())
    assert new.cfg["activate_zero"]
    assert [e for e in new.estimate(healthy) if e.rul_h is not None] == []
    # 같은 기계가 실제로 열화하면 추정한다
    worn = [e for e in new.estimate(offset_frame(40)) if e.rul_h is not None]
    assert worn and all(e.fault == "oil_filter" for e in worn)


def test_save_and_load(tmp_path, wear_run):
    df, est = wear_run
    model = RulModel(rul_cfg(), nbm(), info={"batch": "x"})
    model.save(tmp_path / "m.json")
    loaded = RulModel.load(tmp_path / "m.json")
    assert loaded.targets == model.targets and loaded.info == {"batch": "x"}
    assert loaded.estimate(df[df.ts < 30 * H]) == [e for e in est if e.ts <= 30 * H]
    assert RulTarget.from_cfg("a", {"anomaly": "fad", "fault": "f", "hi": "absolute"}).activate_with == ["fad"]


def test_end_to_end_on_small_batch(tmp_path):
    """작은 일괄 생성 → 이상탐지 학습 → RUL 기준선 학습 → 적용 → 채점."""
    src = load_sources()
    src["faults"]["scenarios"] |= {
        "clog": [{"fault": "oil_filter", "start_h": 2, "duration_h": [4, 5], "scale": [0.9, 1.1]}],
    }
    batch_cfg = {
        "name": "t", "seed": 7, "start_date": "2026-01-05", "sample_s": 1, "workers": None,
        "units": {"train": [0, 2], "test": [3, 3]}, "scenarios": ["normal", "clog"], "repeats": 1,
        "end": {"after_faults_h": 0.5, "after_trip_h": 0.1, "normal_h": 7, "max_h": 9},
    }
    batch = tmp_path / "batch"
    run_batch(batch_cfg, batch, workers=1, sources=src)
    acfg = load_yaml("anomaly.yaml")
    for t in acfg["targets"].values():
        t["tau_h"] = 0.5
    acfg["threshold"]["floor"] = 8.0  # 학습용 개체가 3대뿐이라 (test_anomaly의 같은 시험 참고)
    anomaly = train_anomaly(batch, acfg, workers=1)

    cfg = load_yaml("rul.yaml")
    cfg["baseline_h"] = 1
    cfg["targets"] = {k: v for k, v in cfg["targets"].items() if k in ("oil_pressure", "fad")}
    cfg["targets"]["fad"]["threshold"] = 0.1  # 설정에 적은 기준선은 학습하지 않는다
    cfg["targets"]["oil_pressure"].pop("threshold", None)  # 이것은 학습한다
    model = train_rul(batch, cfg, anomaly, workers=1)
    thr = {t.name: t.threshold for t in model.targets}
    assert thr["fad"] == 0.1 and list(model.info["learned_thresholds"]) == ["oil_pressure"]
    # 영향 크기 0.9~1.1이어도 한계(limit 이벤트) 때의 값이라 시뮬레이터의 한계 1.5 bar 근처다
    assert model.info["failure"] == "limit"
    assert thr["oil_pressure"] == pytest.approx(1.5, rel=0.1)
    path = tmp_path / "rul.json"
    model.save(path)

    assert predict_rul.run(batch, path, tmp_path / "pred", workers=1) > 0
    rules = Rules()
    runs, points = score_batch(read_batch(batch, "test"), tmp_path / "pred", rules)
    point_rows, run_rows = summarize(runs, points, rules)
    assert run_rows["clog"]["never"] == 0  # 고장 시점 전에 추정이 켜졌다
    assert run_rows["normal"]["normal_estimate_ratio"] == 0
    assert all(p.fault == "oil_filter" for p in points if p.rul_h is not None)
