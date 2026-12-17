"""이상탐지 비교 모델의 공통 틀과 전통 머신러닝 모델 (부스팅 회귀 정상 거동 모델, Isolation Forest). 딥러닝은 bench.deep.

모델마다 다른 것은 학습(_fit)과 구간별 원점수(_raw)뿐이다. 나머지는 자체 모델 nbm(pdm.anomaly.model)과 같다:
- 입력: 정상 부하 운전 10분 구간 평균 (pdm.anomaly.features.windows, config/anomaly.yaml)
- 정규화와 기준값: 개체를 하나씩 빼고 학습한 모델을 빠진 개체에 적용해(처음 보는 기계 역할) 원점수의 크기(σ)를 정하고,
  평활한 점수의 최댓값 × margin을 기준값으로 한다 (floor보다 낮게는 두지 않는다). 마지막 모델은 모든 개체로 학습한다.
- 판정: 채널마다 지수 이동 평균, 기준값을 persist구간 연속 넘으면 알람, release 아래로 내려오면 끈다.
시각 t의 판정에는 t까지의 데이터만 쓴다.
"""

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_yaml
from pdm.anomaly.features import evaluate, signal_columns, windows
from pdm.anomaly.model import hysteresis, smooth
from scoring.alarms import Alarm

FORMAT = 1


@dataclass
class Channel:
    """판정 채널. 원점수는 고장 쪽으로 클수록 이상이다."""

    name: str
    fault: str  # 이 채널이 먼저 넘었을 때 추정하는 고장 종류. 모르면 ""
    tau_h: float
    center: float = 0.0  # 정상 원점수의 중심 (교차 검증)
    scale: float = math.nan  # 정상 원점수의 크기 (교차 검증)
    threshold: float = math.nan  # 평활한 점수의 기준값 (scale 단위)


class BenchAnomalyModel:
    kind = ""
    centered = False  # True면 원점수에서 정상 중앙값을 빼고 표준편차로 나눈다. False면 0 기준 RMS로 나눈다 (잔차)

    def __init__(self, cfg: dict, params: dict):
        self.cfg = {k: v for k, v in cfg.items() if k != "targets"}  # anomaly.yaml의 공통 설정
        self.targets = cfg.get("targets", {})
        self.params = params
        self.channels: list[Channel] = []
        self.state = None
        self.info: dict = {}

    # ---- 모델마다 다른 것 ----
    def columns(self) -> list[str]:
        raise NotImplementedError

    def make_channels(self, columns) -> list[Channel]:
        raise NotImplementedError

    def _fit(self, win: pd.DataFrame):
        """정상 구간 → 학습한 상태."""
        raise NotImplementedError

    def _raw(self, state, win: pd.DataFrame) -> pd.DataFrame:
        """구간 → 채널별 원점수 (고장 쪽으로 클수록 이상)."""
        raise NotImplementedError

    # ---- 공통 ----
    def windows(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        cols = [col for col in self.columns() if col in df.columns]
        return windows(df, cols, c["window_s"], c["steady_s"], c["min_coverage"])

    def fit(self, win: pd.DataFrame) -> None:
        """win: 정상 구간 평균. 'unit'(개체)과 'run'(실행) 열이 있어야 한다."""
        self.channels = self.make_channels(win.columns)
        if not self.channels:
            raise ValueError("학습 데이터에 판정할 신호가 없음")
        units = sorted(win["unit"].unique())
        if len(units) < 2:
            raise ValueError("개체가 2대 이상 있어야 처음 보는 기계 역할로 기준값을 정할 수 있음")
        held = []
        for u in units:
            out = (win["unit"] == u).to_numpy()
            held.append((win[out], self._raw(self._fit(win[~out]), win[out])))
        raw = pd.concat([r for _, r in held])
        th = self.cfg["threshold"]
        peaks = {}
        for ch in self.channels:
            v = raw[ch.name].to_numpy()
            if self.centered:
                ch.center, ch.scale = float(np.median(v)), float(np.std(v))
            else:
                ch.center, ch.scale = 0.0, float(np.sqrt(np.mean(v**2)))
            peak = max(
                float(self._smooth(run[ch.name].to_numpy(), run.index.to_numpy(float), ch).max())
                for w, r in held for _, run in r.groupby(w["run"].to_numpy())
            )
            ch.threshold = max(th["floor"], th["margin"] * peak)
            peaks[ch.name] = round(peak, 3)
        self.state = self._fit(win)
        self.info |= {"cv_peak": peaks}

    def _smooth(self, raw: np.ndarray, ts: np.ndarray, ch: Channel) -> np.ndarray:
        return smooth((raw - ch.center) / ch.scale, ts, ch.tau_h, self.cfg["window_s"])

    def score_windows(self, win: pd.DataFrame) -> pd.DataFrame:
        """구간마다 채널별 평활 점수 (기준값 대비, 1 이상이면 기준 초과)."""
        out = pd.DataFrame(index=win.index)
        if win.empty:
            return out
        raw = self._raw(self.state, win)
        ts = win.index.to_numpy(dtype=float)
        for ch in self.channels:
            out[ch.name] = self._smooth(raw[ch.name].to_numpy(), ts, ch) / ch.threshold
        return out

    def detect(self, df: pd.DataFrame) -> list[Alarm]:
        scores = self.score_windows(self.windows(df))
        ts = scores.index.to_numpy(dtype=float)
        alarms = [
            Alarm(start, end, ch.fault)
            for ch in self.channels
            for start, end in hysteresis(ts, scores[ch.name].to_numpy(), self.cfg["persist_windows"],
                                         self.cfg["release_ratio"])
        ]
        return sorted(alarms, key=lambda a: a.start)

    # ---- 저장 (scikit-learn 객체를 담으므로 pickle. 직접 만든 파일만 연다) ----
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"format": FORMAT, "model": self}, f)


def load(path: Path) -> BenchAnomalyModel:
    with open(path, "rb") as f:
        data = pickle.load(f)
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: 비교 모델 형식이 다름. 다시 학습하세요")
    return data["model"]


class GbrModel(BenchAnomalyModel):
    """부스팅 회귀 정상 거동 모델: 대상마다 운전점 → 신호를 HistGradientBoosting으로 예측하고 잔차를 본다."""

    kind = "gbr"

    def columns(self) -> list[str]:
        cols = list(self.params["inputs"])
        for t in self.targets.values():
            cols += signal_columns(t["signal"])
        return list(dict.fromkeys(cols))

    def make_channels(self, columns) -> list[Channel]:
        return [Channel(name, t["fault"], float(t["tau_h"])) for name, t in self.targets.items()
                if set(signal_columns(t["signal"])) <= set(columns)]

    def _fit(self, win: pd.DataFrame):
        from sklearn.ensemble import HistGradientBoostingRegressor

        p = self.params
        X = win[p["inputs"]].to_numpy(float)
        regs = {}
        for ch in self.channels:
            reg = HistGradientBoostingRegressor(
                max_iter=p["max_iter"], learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
                min_samples_leaf=p["min_samples_leaf"], early_stopping=False, random_state=0,
            )
            regs[ch.name] = reg.fit(X, evaluate(win, self.targets[ch.name]["signal"]).to_numpy())
        return regs

    def _raw(self, state, win: pd.DataFrame) -> pd.DataFrame:
        X = win[self.params["inputs"]].to_numpy(float)
        out = pd.DataFrame(index=win.index)
        for ch in self.channels:
            t = self.targets[ch.name]
            out[ch.name] = t["direction"] * (evaluate(win, t["signal"]).to_numpy() - state[ch.name].predict(X))
        return out


class IForestModel(BenchAnomalyModel):
    """Isolation Forest: 표준화한 신호 전체의 구간 평균으로 이상 점수 하나를 낸다. 고장 종류는 모른다."""

    kind = "iforest"
    centered = True

    def columns(self) -> list[str]:
        return list(self.params["features"])

    def make_channels(self, columns) -> list[Channel]:
        missing = set(self.params["features"]) - set(columns)
        if missing:
            raise ValueError(f"Isolation Forest 입력 신호가 없음: {', '.join(sorted(missing))}")
        return [Channel("iforest", "", float(self.params["tau_h"]))]

    def _fit(self, win: pd.DataFrame):
        from sklearn.ensemble import IsolationForest

        p = self.params
        X = win[p["features"]].to_numpy(float)
        mean, std = X.mean(axis=0), X.std(axis=0)
        std[std == 0] = 1.0
        forest = IsolationForest(n_estimators=p["n_estimators"], max_samples=p["max_samples"], random_state=p["seed"])
        return {"mean": mean, "std": std, "forest": forest.fit((X - mean) / std)}

    def _raw(self, state, win: pd.DataFrame) -> pd.DataFrame:
        X = (win[self.params["features"]].to_numpy(float) - state["mean"]) / state["std"]
        return pd.DataFrame({"iforest": -state["forest"].score_samples(X)}, index=win.index)


KINDS = ("gbr", "iforest", "ae", "lstm")  # ae, lstm은 bench.deep (PyTorch)


def model_class(kind: str) -> type[BenchAnomalyModel]:
    if kind == "gbr":
        return GbrModel
    if kind == "iforest":
        return IForestModel
    if kind in ("ae", "lstm"):
        from bench.deep import AeModel, LstmModel  # torch는 필요할 때만 불러온다

        return AeModel if kind == "ae" else LstmModel
    raise ValueError(f"알 수 없는 비교 모델: {kind} ({', '.join(KINDS)})")


def make(kind: str) -> BenchAnomalyModel:
    """설정(anomaly.yaml의 공통 설정 + bench.yaml의 모델 설정)으로 학습 전 모델을 만든다."""
    return model_class(kind)(load_yaml("anomaly.yaml"), load_yaml("bench.yaml")[kind])
