"""딥러닝 비교 모델 (PyTorch): 오토인코더, LSTM 정상 거동 모델. 공통 틀은 bench.anomaly와 같다.

- 학습은 GPU가 있으면 GPU로 한다. 판정(원점수 계산)은 항상 CPU로 한다: 데이터셋 적용은 여러 프로세스가 나눠 하므로
  프로세스마다 GPU를 잡지 않게 하려는 것이다. 신경망은 작아서 CPU로도 빠르다.
- 저장은 bench.anomaly와 같은 pickle이며, 신경망은 가중치(state_dict, CPU 텐서)만 담는다.
- GPU 학습은 완전히 재현되지 않을 수 있다 (같은 시드에서도 아주 작은 차이).
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from bench.anomaly import BenchAnomalyModel, Channel
from pdm.anomaly.features import LOADED, evaluate, signal_columns


def _device(params: dict) -> torch.device:
    want = params.get("device", "auto")
    if want == "auto":
        want = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(want)


def _standardize(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, std = a.mean(axis=0), a.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def _train(net: nn.Module, inputs: list[np.ndarray], target: np.ndarray, params: dict) -> float:
    """평균 제곱 오차로 미니배치 학습. 마지막 에포크의 평균 손실을 돌려준다."""
    torch.manual_seed(params["seed"])
    dev = _device(params)
    net.to(dev).train()
    xs = [torch.as_tensor(x, dtype=torch.float32, device=dev) for x in inputs]
    y = torch.as_tensor(target, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=params["learning_rate"], weight_decay=params.get("weight_decay", 0.0))
    gen = torch.Generator(device="cpu").manual_seed(params["seed"])
    n, bs, last = len(y), params["batch_size"], float("nan")
    for _ in range(params["epochs"]):
        order = torch.randperm(n, generator=gen).to(dev)
        total = 0.0
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            loss = nn.functional.mse_loss(net(*[x[idx] for x in xs]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        last = total / n
    net.cpu().eval()
    return last


def _predict(net: nn.Module, inputs: list[np.ndarray]) -> np.ndarray:
    torch.set_num_threads(1)  # 데이터셋 적용은 프로세스 여러 개가 나눠 한다
    with torch.no_grad():
        return net(*[torch.as_tensor(x, dtype=torch.float32) for x in inputs]).numpy().astype(float)


def _target_channels(targets: dict, columns) -> list[Channel]:
    return [Channel(name, t["fault"], float(t["tau_h"])) for name, t in targets.items()
            if set(signal_columns(t["signal"])) <= set(columns)]


# ---- 오토인코더 ----------------------------------------------------------------

class _Autoencoder(nn.Module):
    def __init__(self, n: int, hidden: list[int], latent: int):
        super().__init__()
        enc, dec, size = [], [], n
        for h in hidden:
            enc += [nn.Linear(size, h), nn.Tanh()]
            size = h
        enc.append(nn.Linear(size, latent))
        size = latent
        for h in reversed(hidden):
            dec += [nn.Linear(size, h), nn.Tanh()]
            size = h
        dec.append(nn.Linear(size, n))
        self.net = nn.Sequential(*enc, *dec)

    def forward(self, x):
        return self.net(x)


class AeModel(BenchAnomalyModel):
    """오토인코더: 표준화한 신호 전체의 구간 평균을 좁은 잠재 공간을 거쳐 재구성한다.

    채널은 자체 모델과 같은 판정 대상이며, 원점수 = 방향 × (실측으로 계산한 신호 - 재구성으로 계산한 신호).
    """

    kind = "ae"

    def columns(self) -> list[str]:
        return list(self.params["features"])

    def make_channels(self, columns) -> list[Channel]:
        missing = set(self.params["features"]) - set(columns)
        if missing:
            raise ValueError(f"오토인코더 입력 신호가 없음: {', '.join(sorted(missing))}")
        return _target_channels(self.targets, self.params["features"])

    def _net(self) -> _Autoencoder:
        p = self.params
        return _Autoencoder(len(p["features"]), p["hidden"], p["latent"])

    def _fit(self, win: pd.DataFrame):
        X = win[self.params["features"]].to_numpy(float)
        mean, std = _standardize(X)
        Z = (X - mean) / std
        net = self._net()
        loss = _train(net, [Z], Z, self.params)
        return {"mean": mean, "std": std, "weights": net.state_dict(), "loss": loss}

    def _raw(self, state, win: pd.DataFrame) -> pd.DataFrame:
        feats = self.params["features"]
        net = self._net()
        net.load_state_dict(state["weights"])
        X = win[feats].to_numpy(float)
        rec = _predict(net, [(X - state["mean"]) / state["std"]]) * state["std"] + state["mean"]
        rec = pd.DataFrame(rec, index=win.index, columns=feats)
        out = pd.DataFrame(index=win.index)
        for ch in self.channels:
            t = self.targets[ch.name]
            out[ch.name] = t["direction"] * (evaluate(win, t["signal"]).to_numpy() - evaluate(rec, t["signal"]).to_numpy())
        return out


# ---- LSTM 정상 거동 모델 ----------------------------------------------------------

CONTEXT = ("ctx_speed", "ctx_pressure", "ctx_loaded")  # 10분 칸마다: 평균 회전수, 평균 토출 압력, 부하 운전 비율


def context_bins(df: pd.DataFrame, window_s: float) -> pd.DataFrame:
    """정지·무부하를 포함한 모든 샘플의 10분 칸 평균. 인덱스는 칸이 끝나는 시각 (그 시각 전 샘플만 쓴다)."""
    if df.empty:
        return pd.DataFrame(columns=list(CONTEXT))
    key = (df["ts"] // window_s).astype(np.int64)
    g = pd.DataFrame({
        "ctx_speed": df["motor_speed"].to_numpy(float) / 1000,
        "ctx_pressure": df["discharge_pressure"].to_numpy(float),
        "ctx_loaded": (df["state"].to_numpy() == LOADED).astype(float),
    }).groupby(key.to_numpy()).mean()
    g.index = (g.index + 1) * window_s
    return g


class _Lstm(nn.Module):
    def __init__(self, n_ctx: int, n_now: int, n_out: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(n_ctx, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_now, hidden), nn.Tanh(), nn.Linear(hidden, n_out))

    def forward(self, seq, now):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], now], dim=1))


class LstmModel(BenchAnomalyModel):
    """LSTM 정상 거동 모델: 지난 history_h 동안의 운전 흐름(정지·무부하 포함)과 지금 구간의 운전점으로
    지금 구간의 신호를 예측한다. 채널과 원점수는 자체 모델과 같다 (방향 × (실측 - 예측))."""

    kind = "lstm"

    def steps(self) -> int:
        return int(round(self.params["history_h"] * 3600 / self.cfg["window_s"]))

    def columns(self) -> list[str]:
        cols = list(self.params["inputs"])
        for t in self.targets.values():
            cols += signal_columns(t["signal"])
        return list(dict.fromkeys(cols))

    def windows(self, df: pd.DataFrame) -> pd.DataFrame:
        """판정 구간(자체 모델과 같음)에 그 구간까지 steps칸의 운전 흐름을 열로 붙인다. 기록 전은 0(정지)으로 본다."""
        win = super().windows(df)
        n, w = self.steps(), self.cfg["window_s"]
        names = [f"{c}_{k}" for k in range(n) for c in CONTEXT]
        if win.empty:
            return win.reindex(columns=list(win.columns) + names)
        ctx = context_bins(df, w)
        first = min(ctx.index[0], win.index[0]) - n * w
        grid = np.arange(first + w, win.index[-1] + w / 2, w)
        full = ctx.reindex(grid).fillna(0.0).to_numpy()
        pos = np.searchsorted(grid, win.index.to_numpy(float))
        seq = np.stack([full[p - n + 1:p + 1] for p in pos])  # (구간, steps, 3), 마지막 칸이 지금 구간
        return pd.concat([win, pd.DataFrame(seq.reshape(len(win), -1), index=win.index, columns=names)], axis=1)

    def make_channels(self, columns) -> list[Channel]:
        return _target_channels(self.targets, columns)

    def _arrays(self, win: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n = self.steps()
        names = [f"{c}_{k}" for k in range(n) for c in CONTEXT]
        seq = win[names].to_numpy(float).reshape(len(win), n, len(CONTEXT))
        return seq, win[self.params["inputs"]].to_numpy(float)

    def _targets(self, win: pd.DataFrame) -> np.ndarray:
        return np.column_stack([evaluate(win, self.targets[ch.name]["signal"]).to_numpy() for ch in self.channels])

    def _net(self) -> _Lstm:
        return _Lstm(len(CONTEXT), len(self.params["inputs"]), len(self.channels), self.params["hidden"])

    def _fit(self, win: pd.DataFrame):
        seq, now = self._arrays(win)
        Y = self._targets(win)
        s_mean, s_std = _standardize(seq.reshape(-1, len(CONTEXT)))
        n_mean, n_std = _standardize(now)
        y_mean, y_std = _standardize(Y)
        net = self._net()
        loss = _train(net, [(seq - s_mean) / s_std, (now - n_mean) / n_std], (Y - y_mean) / y_std, self.params)
        return {"seq": (s_mean, s_std), "now": (n_mean, n_std), "y": (y_mean, y_std),
                "weights": net.state_dict(), "loss": loss}

    def _raw(self, state, win: pd.DataFrame) -> pd.DataFrame:
        net = self._net()
        net.load_state_dict(state["weights"])
        seq, now = self._arrays(win)
        (sm, ss), (nm, ns), (ym, ys) = state["seq"], state["now"], state["y"]
        pred = _predict(net, [(seq - sm) / ss, (now - nm) / ns]) * ys + ym
        Y = self._targets(win)
        out = pd.DataFrame(index=win.index)
        for i, ch in enumerate(self.channels):
            out[ch.name] = self.targets[ch.name]["direction"] * (Y[:, i] - pred[:, i])
        return out
