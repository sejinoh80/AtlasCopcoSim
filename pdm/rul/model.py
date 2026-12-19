"""RUL 모델: 건강 지표의 추세를 고장 기준선까지 이어 남은 시간을 구한다(열화 추세 extrapolation).

1. 이상탐지 모델(NBM 방법론의 다항 회귀)의 잔차를 대상마다 물리적인 건강 지표로 바꾼다 (health).
   기록 처음 baseline_h 동안의 중앙값을 빼서 그 기계의 0점에 맞춘다.
2. 그 대상의 이상탐지 점수가 activate 이상이면 추정을 켠다. activate_zero면 이 점수도 같은 구간으로 0점 보정한다.
3. 지금까지의 건강 지표에 b × (운전 시간 - t0)^p 를 맞추고, 기준선에 닿는 운전 시간을 구한다 (fit_trend).
4. 남은 운전 시간을 최근 가동률로 나눠 달력 시간으로 바꾼다. 대상이 여럿이면 가장 짧은 RUL을 낸다.

학습(scoring.train_rul)은 기준선만 정한다. 시각 t의 추정에는 t까지의 데이터만 쓴다.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.anomaly.features import GAP_SAMPLES, evaluate
from pdm.anomaly.model import NormalBehaviorModel, design

MODEL_VERSION = 1
HI_KINDS = ("absolute", "relative", "speed")


@dataclass
class RulTarget:
    name: str
    anomaly: str  # 이상탐지 모델의 판정 대상
    fault: str
    hi: str  # absolute | relative | speed
    activate_with: list[str] = field(default_factory=list)
    ref_speed_rpm: float | None = None  # hi가 speed일 때만
    speed_exponent: float | None = None
    threshold: float | None = None  # 고장 기준선 (건강 지표 단위). None이면 아직 학습 전

    @classmethod
    def from_cfg(cls, name: str, c: dict) -> "RulTarget":
        if c["hi"] not in HI_KINDS:
            raise ValueError(f"{name}: hi는 {', '.join(HI_KINDS)} 중 하나")
        if c["hi"] == "speed" and ("ref_speed_rpm" not in c or "speed_exponent" not in c):
            raise ValueError(f"{name}: hi가 speed면 ref_speed_rpm과 speed_exponent가 필요")
        unknown = set(c) - {f for f in cls.__dataclass_fields__ if f != "name"}
        if unknown:
            raise ValueError(f"{name}: 알 수 없는 항목 {', '.join(sorted(unknown))}")
        c = {"activate_with": [c["anomaly"]]} | c
        return cls(name, **c)


@dataclass(frozen=True)
class Trend:
    t0: float  # 열화가 시작된 운전 시간 [h]
    p: float
    b: float
    se: float  # b의 표준오차

    def value(self, t: float) -> float:
        return self.b * max(t - self.t0, 0.0) ** self.p

    def crossing(self, level: float, b: float | None = None) -> float:
        """건강 지표가 level에 닿는 운전 시간. 기울기 b가 0 이하면 닿지 않는다(inf)."""
        b = self.b if b is None else b
        if level <= 0:
            return self.t0
        return self.t0 + (level / b) ** (1 / self.p) if b > 0 else math.inf


@dataclass(frozen=True)
class Estimate:
    """시각 ts의 추정. rul_h가 None이면 추정을 거둔 것이다. 시간은 컴프레서 기준 달력 시간 [h].

    run_h(그때까지의 운전 시간), util(달력 시간 환산에 쓴 가동률), trend(맞춘 추세)는 화면에 추세선을 그릴 때 쓴다.
    """

    ts: float
    rul_h: float | None = None
    lo_h: float | None = None
    hi_h: float | None = None
    fault: str = ""
    target: str = ""
    run_h: float | None = None
    util: float | None = None
    trend: Trend | None = None


def fit_trend(t: np.ndarray, y: np.ndarray, w: np.ndarray, powers, n_grid: int, min_points: int) -> Trend | None:
    """y ≈ b × (t - t0)_+^p 를 가중 최소제곱으로 맞춘다. t0은 t[0] ~ t[-1]의 n_grid개 후보, p는 powers 중에서.

    b > 0(고장 방향으로 커짐)인 것만 후보로 하며, 맞출 수 없으면 None.
    """
    if len(t) < min_points:
        return None
    t0s = np.linspace(t[0], t[-1], n_grid, endpoint=False)
    d = np.clip(t[None, :] - t0s[:, None], 0.0, None)  # (후보, 구간)
    enough = np.count_nonzero(d, axis=1) >= min_points
    syy = float(np.sum(w * y * y))
    best = None
    for p in powers:
        x = d**p
        sxx = np.sum(w * x * x, axis=1)
        sxy = np.sum(w * x * y, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.where(sxx > 0, sxy / sxx, 0.0)
        sse = syy - b * sxy
        sse[~(enough & (b > 0))] = np.inf
        i = int(np.argmin(sse))
        if np.isfinite(sse[i]) and (best is None or sse[i] < best[0]):
            best = (sse[i], t0s[i], p, b[i], sxx[i])
    if best is None:
        return None
    sse, t0, p, b, sxx = best
    dof = max(len(y) - 3, 1)
    return Trend(float(t0), float(p), float(b), float(math.sqrt(max(sse, 0.0) / dof / sxx)))


def clock_at(t, clock_ts: np.ndarray, clock_h: np.ndarray):
    """시각 t 직전 샘플까지의 운전 시간. t의 샘플은 쓰지 않아, t에 끝난 구간을 판정할 때 미래 데이터가 섞이지 않는다."""
    i = np.searchsorted(clock_ts, t, side="left") - 1
    return np.where(i >= 0, clock_h[np.clip(i, 0, None)], 0.0)


def run_clock(df: pd.DataFrame, running_states) -> tuple[np.ndarray, np.ndarray]:
    """(시각, 그때까지의 모터 운전 시간 [h]). 측정이 끊긴 동안은 세지 않는다."""
    ts = df["ts"].to_numpy(dtype=float)
    if len(ts) < 2:
        return ts, np.zeros(len(ts))
    dt = np.diff(ts)
    gap = GAP_SAMPLES * float(np.median(dt))
    running = df["state"].isin(running_states).to_numpy()[:-1]
    hours = np.concatenate([[0.0], np.cumsum(np.where((dt <= gap) & running, dt, 0.0))]) / 3600
    return ts, hours


class RulModel:
    def __init__(self, cfg: dict, anomaly: NormalBehaviorModel, targets: list[RulTarget] | None = None,
                 info: dict | None = None):
        self.cfg = {k: v for k, v in cfg.items() if k != "targets"}
        self.anomaly = anomaly
        if targets is None:
            targets = [RulTarget.from_cfg(name, c) for name, c in cfg["targets"].items()]
        self.targets = targets
        both = {t.fault for t in targets} & set(self.cfg.get("no_estimate", []))
        if both:
            raise ValueError(f"no_estimate에 적은 고장이 targets에도 있음: {', '.join(sorted(both))}")
        self.info = info or {}

    # ---- 건강 지표 ----
    def usable(self) -> list[RulTarget]:
        """이상탐지 모델에 판정 대상이 있는 대상 (실물에 없는 신호는 이상탐지 모델이 이미 뺐다)."""
        names = {t.name for t in self.anomaly.targets}
        return [t for t in self.targets if t.anomaly in names and set(t.activate_with) <= names]

    def health(self, win: pd.DataFrame) -> pd.DataFrame:
        """구간마다 대상별 건강 지표(0점 보정 전)와 가중치(<이름>_w). 클수록 고장에 가깝다."""
        nbm = {t.name: t for t in self.anomaly.targets}
        out = pd.DataFrame(index=win.index)
        if win.empty:
            return out
        X = design(win)
        for t in self.usable():
            a = nbm[t.anomaly]
            expected = X @ np.asarray(a.coef)
            hi = a.direction * (evaluate(win, a.signal).to_numpy() - expected)
            weight = np.ones(len(win))
            if t.hi == "relative":
                hi = hi / np.abs(expected)
            elif t.hi == "speed":
                ratio = np.clip(win["motor_speed"].to_numpy() / t.ref_speed_rpm, 1e-3, None) ** t.speed_exponent
                hi, weight = hi / ratio, ratio**2  # 저속 구간은 잡음이 커지므로 가볍게
            out[t.name] = hi
            out[f"{t.name}_w"] = weight
        return out

    def activation(self, scores: pd.DataFrame) -> pd.DataFrame:
        """대상별 추정 점수: activate_with 이상탐지 점수 중 가장 큰 값."""
        out = pd.DataFrame(index=scores.index)
        for t in self.usable():
            out[t.name] = scores[t.activate_with].max(axis=1)
        return out

    def zeroed_scores(self, win: pd.DataFrame, start_ts: float) -> pd.DataFrame | None:
        """0점 보정한 이상탐지 점수. 기록 처음 baseline_h의 잔차(σ 단위) 중앙값 z0을 뺀 잔차를 평활한 것과 같다.

        평활(지수 이동 평균)은 0에서 시작하므로 EMA(z - z0) = EMA(z) - z0 × (1 - exp(-흐른 시간/τ))로 정확히 구한다.
        개체 간 차이로 잔차가 원래 큰 기계가 고장 없이 추정을 켜지 않게 한다. 그 구간이 아직 안 끝났으면 None.
        """
        end = start_ts + self.cfg["baseline_h"] * 3600
        if win.empty or win.index[-1] < end:
            return None
        scores = self.anomaly.score_windows(win)
        early = win[win.index < end]
        ts = win.index.to_numpy(dtype=float)
        elapsed = ts - ts[0] + self.anomaly.cfg["window_s"]
        for a in self.anomaly.usable(win.columns):
            if a.name not in scores:
                continue
            z = a.direction * (evaluate(early, a.signal).to_numpy() - design(early) @ np.asarray(a.coef)) / a.sigma
            z0 = float(np.median(z)) if len(z) else 0.0
            scores[a.name] = scores[a.name] - z0 / a.threshold * (1 - np.exp(-elapsed / (a.tau_h * 3600)))
        return scores

    def baseline(self, hi: pd.DataFrame, start_ts: float) -> pd.Series | None:
        """기록 처음 baseline_h의 중앙값. 그 구간이 아직 안 끝났으면 None."""
        end = start_ts + self.cfg["baseline_h"] * 3600
        if hi.empty or hi.index[-1] < end:
            return None
        return hi[hi.index < end].median().fillna(0.0)

    def corrected_health(self, win: pd.DataFrame, start_ts: float) -> pd.DataFrame | None:
        """기준선이 있는 대상의 0점 보정한 건강 지표 (화면 표시용). 0점을 아직 못 정했으면 None."""
        names = [t.name for t in self.usable() if t.threshold is not None]
        hi = self.health(win)
        base = self.baseline(hi, start_ts) if names else None
        if base is None:
            return None
        return hi[names] - base[names]

    def on_states(self, win: pd.DataFrame, start_ts: float) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """구간마다 대상별 (추정 점수, 추정이 켜져 있는지). 기준선이 있는 대상만.

        점수가 activate 이상이면 켜고 activate × release 아래로 내려오면 끈다. activate_zero면 점수를 0점 보정하고,
        0점을 정하기 전(기록 처음 baseline_h)에는 켜지 않는다. 0점을 아직 못 정했으면 None.
        시각 t의 상태에는 t까지의 구간만 쓴다. 7단계 비교 모델(bench.rul)도 같은 켜짐 조건을 쓴다.
        """
        names = [t.name for t in self.usable() if t.threshold is not None]
        if self.cfg.get("activate_zero", False):  # 이 항목이 없는 이전 모델은 보정 전 점수로 켠다
            scores = self.zeroed_scores(win, start_ts)
            if scores is None:
                return None
            ready = win.index.to_numpy(dtype=float) >= start_ts + self.cfg["baseline_h"] * 3600
        else:
            scores = self.anomaly.score_windows(win)
            ready = np.ones(len(win), dtype=bool)
        act = self.activation(scores)[names]
        level, release = self.cfg["activate"], self.cfg["activate"] * self.cfg["release"]
        on = pd.DataFrame(False, index=win.index, columns=names)
        for name in names:
            state, col = False, act[name].to_numpy()
            flags = np.zeros(len(col), dtype=bool)
            for i, v in enumerate(col):
                if ready[i]:
                    state = v >= level if not state else v >= release
                flags[i] = state
            on[name] = flags
        return act, on

    # ---- 추정 ----
    def estimate(self, df: pd.DataFrame) -> list[Estimate]:
        """측정값(한 대의 시계열) → 추정 목록. 추정이 바뀔 때마다(10분 구간마다) 한 줄."""
        if df.empty:
            return []
        win = self.anomaly.windows(df)
        clock_ts, clock_h = run_clock(df, self.cfg["running_states"])
        return self.estimate_windows(win, lambda t: clock_at(t, clock_ts, clock_h), float(df["ts"].iloc[0]))

    def estimate_windows(self, win: pd.DataFrame, run_h_at, start_ts: float,
                         since: float = -math.inf, showing: bool = False) -> list[Estimate]:
        """구간 평균 → 추정 목록.

        run_h_at(t): 시각 t(배열 가능)까지의 운전 시간 [h]. start_ts: 기록 처음 시각.
        since 이후 구간의 추정만 낸다 (탐지기가 이어서 계산할 때). 그 앞 구간은 켜짐 상태만 따라가며,
        showing은 since 시점에 추정을 내고 있었는지다. 결과는 처음부터 한 번에 계산한 것과 같다.
        """
        targets = [t for t in self.usable() if t.threshold is not None]
        if win.empty or not targets:
            return []
        hi = self.health(win)
        base_end = start_ts + self.cfg["baseline_h"] * 3600
        states = self.on_states(win, start_ts)
        if states is None:  # 0점을 아직 못 정했다 (그 전에는 어차피 추정을 내지 않는다)
            return []
        flags = states[1]
        ts = win.index.to_numpy(dtype=float)
        run_h = np.asarray(run_h_at(ts), dtype=float)
        base = None
        out: list[Estimate] = []
        for i, now_ts in enumerate(ts):
            on = {t.name: bool(flags[t.name].iat[i]) for t in targets}
            if now_ts <= since:
                continue
            if base is None:
                if now_ts < base_end:
                    continue
                base = self.baseline(hi.iloc[: i + 1], start_ts)
            best = None
            for t in targets:
                if on[t.name]:
                    est = self._target_rul(t, hi.iloc[: i + 1], base[t.name], run_h[: i + 1])
                    if est is not None and (best is None or est[0] < best[0]):
                        best = (*est, t)
            if best is None:
                if showing:
                    out.append(Estimate(float(now_ts)))
                    showing = False
                continue
            util = self._utilization(now_ts, run_h_at, start_ts)
            cap = self.cfg["max_rul_h"]
            rul, lo, hi_, trend, t = best
            out.append(Estimate(float(now_ts), float(min(rul / util, cap)), float(min(lo / util, cap)),
                                float(min(hi_ / util, cap)), t.fault, t.name, float(run_h[i]), util, trend))
            showing = True
        return out

    def _target_rul(self, t: RulTarget, hi: pd.DataFrame, base: float, run_h: np.ndarray):
        """(RUL, 구간 아래, 구간 위, 추세) 운전 시간 [h]. 추세를 맞출 수 없으면 None."""
        y = hi[t.name].to_numpy() - base
        w = hi[f"{t.name}_w"].to_numpy()
        ok = np.isfinite(y)
        tr = self.cfg["trend"]
        trend = fit_trend(run_h[ok], y[ok], w[ok], tr["powers"], tr["t0_grid"], tr["min_points"])
        if trend is None:
            return None
        now = float(run_h[-1])
        iv = self.cfg["interval"]
        spread, dz = iv["threshold_spread"], iv["z"] * trend.se
        rul = trend.crossing(t.threshold) - now
        lo = trend.crossing(t.threshold * (1 - spread), trend.b + dz) - now
        hi_ = trend.crossing(t.threshold * (1 + spread), trend.b - dz) - now
        return max(rul, 0.0), max(lo, 0.0), max(hi_, 0.0), trend

    def _utilization(self, now_ts: float, run_h_at, start_ts: float) -> float:
        """최근 utilization_h 동안 모터가 돈 비율. 기록이 1시간도 안 되면 1."""
        start = max(now_ts - self.cfg["utilization_h"] * 3600, start_ts)
        span_h = (now_ts - start) / 3600
        if span_h < 1:
            return 1.0
        ran = float(run_h_at(now_ts) - run_h_at(start))
        return max(ran / span_h, 0.05)

    # ---- 저장 ----
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": MODEL_VERSION, "cfg": self.cfg, "info": self.info,
                "targets": [asdict(t) for t in self.targets], "anomaly": self.anomaly.to_dict()}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RulModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != MODEL_VERSION:
            raise ValueError(f"{path}: RUL 모델 형식 버전이 다름 ({data.get('version')} != {MODEL_VERSION}). 다시 학습하세요")
        anomaly = NormalBehaviorModel.from_dict(data["anomaly"], f"{path}의 이상탐지 모델")
        return cls(data["cfg"], anomaly, [RulTarget(**t) for t in data["targets"]], data["info"])
