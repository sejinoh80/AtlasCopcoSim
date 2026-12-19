"""RUL 비교 모델 (7단계): 랜덤포레스트, 부스팅, LSTM, 1D-CNN. 정답 RUL로 지도 학습한다.

공정한 비교를 위해 "언제 추정하고 어느 고장인지"는 지금 쓰는 모델(기본 rul_v4)과 같게 하고 RUL 값만 바꾼다:
- 켜짐 조건, 고장 종류, 건강 지표와 0점 보정은 지금 쓰는 모델의 것(pdm.rul.model.RulModel.on_states, health, baseline)을 쓴다.
- 추정이 켜진 (구간, 대상)마다 특징 한 행을 만들고 log(1 + RUL)을 예측한다. 대상이 여럿 켜져 있으면 가장 짧은 RUL을 낸다.
- 예측 구간은 학습 데이터 안에서 개체를 묶음으로 나눈 교차 검증 오차(log)의 분위수로 정한다.
시각 t의 예측에는 t까지의 데이터만 쓴다. 정답(학습 라벨)은 학습 스크립트(scoring/train_rul.py)가 붙인다.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_yaml
from pdm.anomaly.model import smooth
from pdm.rul.model import RulModel, clock_at, run_clock
from scoring.predictions import Prediction

FORMAT = 1
KINDS = ("rf", "gbm", "lstm", "cnn")
STEP = ("frac", "frac_s", "act", "dt_run")  # 시퀀스 모델의 구간별 특징


def _slope(x: np.ndarray, y: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """구간 i마다 lo[i]..i 범위의 y-x 최소제곱 기울기 (점이 3개 미만이면 0)."""
    def cum(a):
        return np.concatenate([[0.0], np.cumsum(a)])

    sx, sy, sxx, sxy = cum(x), cum(y), cum(x * x), cum(x * y)
    hi = np.arange(1, len(x) + 1)
    n = hi - lo
    Sx, Sy, Sxx, Sxy = sx[hi] - sx[lo], sy[hi] - sy[lo], sxx[hi] - sxx[lo], sxy[hi] - sxy[lo]
    den = n * Sxx - Sx * Sx
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((n >= 3) & (den > 1e-12), (n * Sxy - Sx * Sy) / den, 0.0)
    return out


class BenchRulModel:
    kind = ""
    sequence = False  # True면 시퀀스(지난 seq_len 구간)도 입력으로 쓴다

    def __init__(self, base: RulModel, params: dict):
        self.base = base
        self.params = params
        self.state = None
        self.q = (0.0, 0.0)  # 교차 검증 log 오차의 (아래, 위) 분위수
        self.info: dict = {}

    def targets(self) -> list[str]:
        return [t.name for t in self.base.usable() if t.threshold is not None]

    # ---- 특징 ----
    def features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """한 실행 → (켜진 (구간, 대상)마다의 특징 행, 시퀀스 배열, 0점을 정한 뒤의 구간 시각).

        행의 열: ts, target, fault와 특징. 시퀀스는 (행, seq_len, len(STEP)), 시퀀스 모델이 아니면 빈 배열.
        """
        base, p = self.base, self.params
        names = self.targets()
        empty = (pd.DataFrame(), np.zeros((0, p["seq_len"], len(STEP))), np.zeros(0))
        if df.empty or not names:
            return empty
        win = base.anomaly.windows(df)
        start = float(df["ts"].iloc[0])
        states = base.on_states(win, start) if not win.empty else None
        hi = base.health(win)
        zero = base.baseline(hi, start)
        if states is None or zero is None:
            return empty
        act, on = states
        ts = win.index.to_numpy(dtype=float)
        clock_ts, clock_h = run_clock(df, base.cfg["running_states"])
        run_h = np.asarray(clock_at(ts, clock_ts, clock_h), dtype=float)
        day_ago = np.asarray(clock_at(ts - 24 * 3600, clock_ts, clock_h), dtype=float)
        util = (run_h - day_ago) / np.clip(np.minimum(24.0, (ts - start) / 3600), 1.0, None)
        ready = ts >= start + base.cfg["baseline_h"] * 3600
        w = base.anomaly.cfg["window_s"]
        lo12 = np.searchsorted(ts, ts - 12 * 3600, side="left")
        lo48 = np.searchsorted(ts, ts - 48 * 3600, side="left")
        thr = {t.name: t.threshold for t in base.usable()}
        fault = {t.name: t.fault for t in base.usable()}
        frac = {n: np.nan_to_num((hi[n].to_numpy() - zero[n]) / thr[n]) for n in names}
        frac_s = {n: smooth(frac[n], ts, p["smooth_h"], w) for n in names}
        dt_run = np.diff(run_h, prepend=run_h[0])
        rows, seqs = [], []
        for k, n in enumerate(names):
            flags = on[n].to_numpy() & ready
            if not flags.any():
                continue
            start_on = np.where(flags & ~np.concatenate([[False], flags[:-1]]), run_h, np.nan)
            on_since = pd.Series(start_on).ffill().to_numpy()
            others = [frac_s[m] for m in names if m != n]
            other = np.max(others, axis=0) if others else np.zeros(len(ts))
            idx = np.flatnonzero(flags)
            part = pd.DataFrame({
                "ts": ts[idx], "target": n, "fault": fault[n],
                "frac": frac[n][idx], "frac_s": frac_s[n][idx],
                "slope12": _slope(run_h, frac_s[n], lo12)[idx], "slope48": _slope(run_h, frac_s[n], lo48)[idx],
                "hours_on": (run_h - on_since)[idx], "run_h": run_h[idx], "act": act[n].to_numpy()[idx],
                "util": util[idx], "other": other[idx],
                **{f"is_{m}": float(m == n) for m in names},
            })
            rows.append(part)
            if self.sequence:
                step = np.column_stack([frac[n], frac_s[n], act[n].to_numpy(), dt_run])
                L = p["seq_len"]
                padded = np.vstack([np.zeros((L - 1, len(STEP))), step])
                seqs.append(np.stack([padded[i:i + L] for i in idx]))  # 지금 구간이 마지막 칸
        if not rows:
            return empty[0], empty[1], ts[ready]
        seq = np.concatenate(seqs) if seqs else empty[1]
        return pd.concat(rows, ignore_index=True), seq, ts[ready]

    def static_columns(self) -> list[str]:
        return ["frac", "frac_s", "slope12", "slope48", "hours_on", "run_h", "act", "util", "other",
                *[f"is_{m}" for m in self.targets()]]

    # ---- 모델마다 다른 것 ----
    def _fit(self, X: np.ndarray, seq: np.ndarray, y: np.ndarray):
        raise NotImplementedError

    def _predict(self, state, X: np.ndarray, seq: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # ---- 학습과 추정 ----
    def fit(self, rows: pd.DataFrame, seq: np.ndarray, rul_h: np.ndarray, units: np.ndarray) -> None:
        """rows·seq: features()의 결과를 학습용 실행에서 모은 것. rul_h: 정답 RUL [h]. units: 행마다 개체 번호."""
        X = rows[self.static_columns()].to_numpy(float)
        y = np.log1p(rul_h)
        groups = np.unique(units)
        folds = np.array_split(np.random.default_rng(0).permutation(groups), self.params["cv_folds"])
        oof = np.full(len(y), np.nan)
        for fold in folds:
            test = np.isin(units, fold)
            state = self._fit(X[~test], seq[~test] if self.sequence else seq, y[~test])
            oof[test] = self._predict(state, X[test], seq[test] if self.sequence else seq)
        err = y - oof
        self.q = (float(np.quantile(err, 0.1)), float(np.quantile(err, 0.9)))
        self.state = self._fit(X, seq, y)
        self.info |= {"rows": len(y), "cv_mae_log": round(float(np.mean(np.abs(err))), 4),
                      "cv_q10_q90": [round(v, 4) for v in self.q]}

    def estimate(self, df: pd.DataFrame) -> list[Prediction]:
        """측정값(한 대의 시계열) → 예측 목록 (scoring.predictions 형식). 켜진 대상이 없어지면 거둔다."""
        rows, seq, grid = self.features(df)
        out: list[Prediction] = []
        if rows.empty:
            return out
        pred = self._predict(self.state, rows[self.static_columns()].to_numpy(float), seq)
        cap = self.base.cfg["max_rul_h"]
        rows = rows.assign(rul=np.clip(np.expm1(pred), 0, cap),
                           lo=np.clip(np.expm1(pred + self.q[0]), 0, cap),
                           hi=np.clip(np.expm1(pred + self.q[1]), 0, cap))
        best = rows.loc[rows.groupby("ts")["rul"].idxmin()].set_index("ts")
        showing = False
        for t in grid:
            if t in best.index:
                r = best.loc[t]
                out.append(Prediction(float(t), float(r["rul"]), float(min(r["lo"], r["rul"])),
                                      float(max(r["hi"], r["rul"])), str(r["fault"])))
                showing = True
            elif showing:
                out.append(Prediction(float(t)))
                showing = False
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"format": FORMAT, "model": self}, f)


def load(path: Path) -> BenchRulModel:
    with open(path, "rb") as f:
        data = pickle.load(f)
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: RUL 비교 모델 형식이 다름. 다시 학습하세요")
    return data["model"]


class RfModel(BenchRulModel):
    kind = "rf"

    def _fit(self, X, seq, y):
        from sklearn.ensemble import RandomForestRegressor

        p = self.params
        rf = RandomForestRegressor(n_estimators=p["n_estimators"], min_samples_leaf=p["min_samples_leaf"],
                                   max_features=p["max_features"], n_jobs=-1, random_state=p["seed"]).fit(X, y)
        rf.n_jobs = 1  # 데이터셋 적용은 프로세스 여러 개가 나눠 한다
        return rf

    def _predict(self, state, X, seq):
        return state.predict(X)


class GbmModel(BenchRulModel):
    kind = "gbm"

    def _fit(self, X, seq, y):
        from sklearn.ensemble import HistGradientBoostingRegressor

        p = self.params
        return HistGradientBoostingRegressor(
            max_iter=p["max_iter"], learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
            min_samples_leaf=p["min_samples_leaf"], early_stopping=False, random_state=p["seed"],
        ).fit(X, y)

    def _predict(self, state, X, seq):
        return state.predict(X)


class SeqModel(BenchRulModel):
    """LSTM·1D-CNN 공통: 시퀀스(지난 seq_len 구간)와 정적 특징 → log(1 + RUL)."""

    sequence = True

    def _net(self):
        raise NotImplementedError

    def _fit(self, X, seq, y):
        from bench.deep import _standardize, _train

        s_mean, s_std = _standardize(seq.reshape(-1, len(STEP)))
        x_mean, x_std = _standardize(X)
        y_mean, y_std = float(y.mean()), float(y.std() or 1.0)
        net = self._net()
        _train(net, [(seq - s_mean) / s_std, (X - x_mean) / x_std], ((y - y_mean) / y_std)[:, None], self.params)
        return {"seq": (s_mean, s_std), "x": (x_mean, x_std), "y": (y_mean, y_std), "weights": net.state_dict()}

    def _predict(self, state, X, seq):
        from bench.deep import _predict

        net = self._net()
        net.load_state_dict(state["weights"])
        (sm, ss), (xm, xs), (ym, ys) = state["seq"], state["x"], state["y"]
        return _predict(net, [(seq - sm) / ss, (X - xm) / xs])[:, 0] * ys + ym


class LstmRulModel(SeqModel):
    kind = "lstm"

    def _net(self):
        from bench.nets import LstmRegressor

        return LstmRegressor(len(STEP), len(self.static_columns()), self.params["hidden"])


class CnnRulModel(SeqModel):
    kind = "cnn"

    def _net(self):
        from bench.nets import CnnRegressor

        return CnnRegressor(len(STEP), len(self.static_columns()), self.params["channels"], self.params["kernel"])


def make(kind: str, base: RulModel) -> BenchRulModel:
    classes = {"rf": RfModel, "gbm": GbmModel, "lstm": LstmRulModel, "cnn": CnnRulModel}
    if kind not in classes:
        raise ValueError(f"알 수 없는 RUL 비교 모델: {kind} ({', '.join(KINDS)})")
    return classes[kind](base, load_yaml("bench.yaml")[f"rul_{kind}"])
