"""정상 거동 모델링(NBM) 방법론의 다항 회귀(Polynomial Regression) 모델: 운전점으로 정상값을 예측하고, 잔차를 평활해 고장 방향으로 기준을 넘으면 알람.

학습(fit)은 정상 데이터만 받는다. 어떤 데이터가 정상인지 고르는 일은 이 모듈 밖에서 한다
(scoring.train_anomaly). 판정(detect)은 측정값만 쓰며, 시각 t의 판정에는 t까지의 데이터만 쓴다.

재보정(recalibrate): 공통 모델을 기계 한 대의 정상 데이터 며칠로 그 기계에 맞춘다. 예측식만 고치고 σ와 기준값은
공통 모델 것을 그대로 쓴다. 실물 연결 절차는 pdm.recalibrate, 시험은 scoring.recalib_test.
"""

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.anomaly.features import evaluate, signal_columns, windows

MODEL_VERSION = 2
# 재보정 방법. 실물에는 linear를 권한다 (docs/anomaly.md "가상 실물 재보정")
#   offset  잔차 평균을 상수항에 더한다
#   linear  잔차를 [1, 회전수]로 맞춰 상수항과 1차항만 고친다
#   refit   계수를 모두 그 기계 데이터로 다시 맞춘다 (주말 하루처럼 회전수 범위가 좁으면 다른 운전점에서 크게 어긋난다)
RECALIBRATIONS = ("offset", "linear", "refit")
MIN_RECALIB_WINDOWS = 36  # 재보정에 필요한 최소 구간 수 (부하 운전 6시간)


def smooth(z: np.ndarray, ts: np.ndarray, tau_h: float, window_s: float) -> np.ndarray:
    """구간 점수의 지수 이동 평균. 구간 사이 시간 간격을 반영하고, 처음에는 0(정상)에서 시작한다."""
    if len(z) == 0:
        return np.zeros(0)
    dt = np.diff(ts, prepend=ts[0] - window_s)
    alpha = 1 - np.exp(-dt / (tau_h * 3600))
    out = np.empty(len(z))
    level = 0.0
    for i, (a, v) in enumerate(zip(alpha, z)):
        level += a * (v - level)
        out[i] = level
    return out


def hysteresis(ts: np.ndarray, score: np.ndarray, persist: int, release: float) -> list[tuple[float, float]]:
    """점수(기준값 대비) → 알람 구간 (시작, 끝). 1 이상이 persist구간 이어지면 켜고, release 아래로 내려오면 끈다.

    끝이 inf면 끝까지 켜져 있다.
    """
    out: list[tuple[float, float]] = []
    above, start = 0, None
    for t_end, v in zip(ts, score):
        if start is None:
            above = above + 1 if v >= 1.0 else 0
            if above >= persist:
                start = t_end
        elif v < release:
            out.append((float(start), float(t_end)))
            start, above = None, 0
    if start is not None:
        out.append((float(start), math.inf))
    return out


def design(win: pd.DataFrame) -> np.ndarray:
    """운전점 → 예측식의 입력. 회전수(천 rpm)의 3차식과 설정 압력에서 벗어난 정도."""
    s = win["motor_speed"].to_numpy() / 1000
    p = win["discharge_pressure"].to_numpy() - 7.0
    return np.column_stack([np.ones_like(s), s, s**2, s**3, p, p * s])


@dataclass
class Target:
    name: str
    signal: str
    direction: int
    fault: str
    tau_h: float
    coef: list[float] = field(default_factory=list)
    sigma: float = math.nan
    threshold: float = math.nan


@dataclass
class Alarm:
    """알람 구간. end가 inf면 끝까지 켜져 있다."""

    start: float
    end: float
    fault: str
    target: str


class NormalBehaviorModel:
    def __init__(self, cfg: dict, targets: list[Target] | None = None, info: dict | None = None):
        self.cfg = {k: v for k, v in cfg.items() if k != "targets"}
        self.targets = targets if targets is not None else [
            Target(name, t["signal"], int(t["direction"]), t["fault"], float(t["tau_h"]))
            for name, t in cfg["targets"].items()
        ]
        self.info = info or {}  # 학습 기록 (데이터셋, 개체, 건너뛴 대상 등)

    # ---- 데이터 준비 ----
    def columns(self) -> list[str]:
        return list(dict.fromkeys(c for t in self.targets for c in signal_columns(t.signal)))

    def windows(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        cols = [col for col in self.columns() if col in df.columns]
        return windows(df, cols, c["window_s"], c["steady_s"], c["min_coverage"])

    def usable(self, columns) -> list[Target]:
        """주어진 열로 계산할 수 있는 대상."""
        return [t for t in self.targets if set(signal_columns(t.signal)) <= set(columns)]

    # ---- 학습 ----
    def fit(self, win: pd.DataFrame) -> None:
        """정상 구간 평균(win)으로 예측식, 정상 잔차 크기(σ), 기준값을 정한다.

        win에는 'unit'(개체)과 'run'(실행) 열이 있어야 한다. 전체 공통 모델이므로 σ와 기준값은
        개체 하나씩 빼고 학습한 예측식을 빠진 개체에 적용해(처음 보는 기계 역할) 정한다.
        그래서 σ에는 측정 잡음뿐 아니라 개체 간 차이도 들어간다. 예측식은 모든 개체로 다시 학습한다.
        """
        skipped = [t.name for t in self.targets if t not in self.usable(win.columns)]
        self.targets = self.usable(win.columns)
        if not self.targets:
            raise ValueError("학습 데이터에 판정 대상 신호가 하나도 없음")
        units = sorted(win["unit"].unique())
        if len(units) < 2:
            raise ValueError("개체가 2대 이상 있어야 처음 보는 기계 역할로 기준값을 정할 수 있음")
        X = design(win)
        th = self.cfg["threshold"]
        peaks = {}  # 교차 검증에서 본 평활 잔차 최댓값 (σ 단위). 기준값의 근거
        for t in self.targets:
            y = evaluate(win, t.signal).to_numpy()
            held = []  # (빠진 개체의 구간, 그 개체 없이 학습한 계수)
            for u in units:
                out = (win["unit"] == u).to_numpy()
                coef = np.linalg.lstsq(X[~out], y[~out], rcond=None)[0]
                held.append((win[out], coef))
            res = np.concatenate([self._residual(w, t, c) for w, c in held])
            t.sigma = float(np.sqrt(np.mean(res**2)))  # 개체 치우침까지 포함 (평균을 빼지 않음)
            peak = max(self._smoothed(run, t, c).max() for w, c in held for _, run in w.groupby("run"))
            t.threshold = max(th["floor"], th["margin"] * float(peak))
            peaks[t.name] = round(float(peak), 3)
            t.coef = np.linalg.lstsq(X, y, rcond=None)[0].tolist()
        self.info |= {"skipped_targets": skipped, "cv_peak": peaks}

    def recalibrate(self, win: pd.DataFrame, method: str) -> "NormalBehaviorModel":
        """기계 한 대의 정상 구간 평균(win)으로 예측식을 그 기계에 맞춘 새 모델. 이 모델은 바꾸지 않는다.

        σ와 기준값(σ 단위)은 공통 모델 것이므로 건강 지표와 알람 기준의 뜻이 그대로다. win에 없는 신호의 대상은 고치지 않는다.
        info["recalibration"]에 기준 모델의 지문, 방법, 기간, 대상별 재보정 전후 잔차 크기(σ 대비)를 남긴다.
        """
        if method not in RECALIBRATIONS:
            raise ValueError(f"재보정 방법은 {', '.join(RECALIBRATIONS)} 중 하나: {method!r}")
        if len(win) < MIN_RECALIB_WINDOWS:
            raise ValueError(f"정상 부하 운전 구간이 {len(win)}개뿐입니다 (최소 {MIN_RECALIB_WINDOWS}개). 기간을 늘리세요")
        new = NormalBehaviorModel(copy.deepcopy(self.cfg), copy.deepcopy(self.targets), copy.deepcopy(self.info))
        X = design(win)
        done = {}
        for t in new.usable(win.columns):
            before = self._residual(win, t)
            coef = np.asarray(t.coef, dtype=float)
            if method == "refit":
                coef = np.linalg.lstsq(X, evaluate(win, t.signal).to_numpy(), rcond=None)[0]
            else:
                k = 1 if method == "offset" else 2  # design의 앞쪽 열이 [1, 회전수]다
                coef[:k] += np.linalg.lstsq(X[:, :k], before, rcond=None)[0]
            t.coef = coef.tolist()
            after = self._residual(win, t)
            done[t.name] = {
                "bias": round(float(before.mean()) / t.sigma, 3),
                "rms_before": round(float(np.sqrt(np.mean(before**2))) / t.sigma, 3),
                "rms_after": round(float(np.sqrt(np.mean(after**2))) / t.sigma, 3),
            }
        previous = self.info.get("recalibration")
        new.info["recalibration"] = {
            # 재보정한 모델을 다시 재보정해도 처음의 공통 모델을 가리킨다
            "base_fingerprint": previous["base_fingerprint"] if previous else self.fingerprint(),
            "method": method, "start_ts": float(win.index[0]) - self.cfg["window_s"], "end_ts": float(win.index[-1]),
            "windows": len(win),
            "speed_rpm": [round(float(win["motor_speed"].min())), round(float(win["motor_speed"].max()))],
            "targets": done,
        }
        return new

    def _residual(self, win: pd.DataFrame, t: Target, coef=None) -> np.ndarray:
        coef = t.coef if coef is None else coef
        return evaluate(win, t.signal).to_numpy() - design(win) @ np.asarray(coef)

    def _smoothed(self, win: pd.DataFrame, t: Target, coef=None) -> np.ndarray:
        """고장 방향으로 잰 잔차(σ 단위)의 지수 이동 평균. 구간 사이 시간 간격을 반영한다."""
        if win.empty:
            return np.zeros(0)
        z = t.direction * self._residual(win, t, coef) / t.sigma
        return smooth(z, win.index.to_numpy(dtype=float), t.tau_h, self.cfg["window_s"])

    # ---- 판정 ----
    def scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """구간마다 대상별 평활 점수 (기준값으로 나눈 값, 1 이상이면 기준 초과)."""
        return self.score_windows(self.windows(df))

    def score_windows(self, win: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=win.index)
        for t in self.usable(win.columns):
            out[t.name] = self._smoothed(win, t) / t.threshold
        return out

    def explain(self, win: pd.DataFrame) -> pd.DataFrame:
        """구간마다 대상별 실측값, 정상 예상값, 점수. 열: ts, target, measured, expected, score"""
        parts = []
        for t in self.usable(win.columns):
            expected = design(win) @ np.asarray(t.coef)
            parts.append(pd.DataFrame({
                "ts": win.index.to_numpy(dtype=float), "target": t.name,
                "measured": evaluate(win, t.signal).to_numpy(), "expected": expected,
                "score": self._smoothed(win, t) / t.threshold,
            }))
        cols = ["ts", "target", "measured", "expected", "score"]
        return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)

    def detect(self, df: pd.DataFrame) -> list[Alarm]:
        """측정값(한 대의 시계열) → 알람 구간 목록. 대상마다 따로 켜고 끈다."""
        return self.alarms(self.scores(df))

    def alarms(self, scores: pd.DataFrame) -> list[Alarm]:
        """대상별 점수(인덱스 = 구간 끝 시각) → 알람 구간 목록."""
        alarms: list[Alarm] = []
        persist, release = self.cfg["persist_windows"], self.cfg["release_ratio"]
        fault = {t.name: t.fault for t in self.targets}
        ts = scores.index.to_numpy(dtype=float)
        for name in scores.columns:
            for start, end in hysteresis(ts, scores[name].to_numpy(), persist, release):
                alarms.append(Alarm(start, end, fault[name], name))
        return sorted(alarms, key=lambda a: a.start)

    # ---- 저장 ----
    def to_dict(self) -> dict:
        return {"version": MODEL_VERSION, "cfg": self.cfg, "info": self.info,
                "targets": [asdict(t) for t in self.targets]}

    def fingerprint(self) -> str:
        """학습 기록(info)을 뺀 내용의 해시. 같은 모델인지 확인하는 데 쓴다."""
        data = {k: v for k, v in self.to_dict().items() if k != "info"}
        return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, data: dict, source: str = "모델") -> "NormalBehaviorModel":
        if data.get("version") != MODEL_VERSION:
            raise ValueError(f"{source}: 모델 형식 버전이 다름 ({data.get('version')} != {MODEL_VERSION}). 다시 학습하세요")
        return cls(data["cfg"], [Target(**t) for t in data["targets"]], data["info"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "NormalBehaviorModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), str(path))
