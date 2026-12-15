"""측정값 → 정상 부하 운전 구간의 평균. 구간이 끝난 시각을 붙여, 그 시각까지의 데이터만 쓴다."""

import numpy as np
import pandas as pd

LOADED = 2  # 운전 상태 코드: 부하
CONDITIONS = ["motor_speed", "discharge_pressure"]  # 운전점 (예측의 입력)
GAP_SAMPLES = 5  # 측정이 이만큼(샘플 간격의 배수) 끊기면 부하 운전이 이어졌다고 보지 않는다


def signal_columns(signal: str) -> list[str]:
    """'a - b' → [a, b], 'a' → [a]"""
    return [c.strip() for c in signal.split(" - ")]


def evaluate(df: pd.DataFrame, signal: str) -> pd.Series:
    cols = signal_columns(signal)
    out = df[cols[0]].astype(float)
    for c in cols[1:]:
        out = out - df[c]
    return out


def windows(df: pd.DataFrame, columns: list[str], window_s: float, steady_s: float, min_coverage: float) -> pd.DataFrame:
    """정상 부하 운전 샘플의 구간 평균. 인덱스는 구간이 끝나는 시각(ts).

    ts는 컴프레서 기준 시간(초)이어야 한다. 시간 배속 운전의 DB는 호출하는 쪽에서 ts × 배속으로 바꿔 넣는다.
    부하 운전이 steady_s 이상 이어진 샘플만 쓰고, 그런 샘플이 덮는 시간(개수 × 샘플 간격)이
    구간의 min_coverage 이상인 구간만 남긴다. 샘플 간격은 ts 간격의 중앙값이다.
    측정이 샘플 간격의 GAP_SAMPLES배 넘게 끊기면 그 뒤를 새 부하 운전으로 본다.
    """
    cols = list(dict.fromkeys(CONDITIONS + columns))
    if df.empty:
        return pd.DataFrame(columns=cols)
    ts = df["ts"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
    loaded = df["state"].to_numpy() == LOADED
    gap = np.diff(ts, prepend=-np.inf) > GAP_SAMPLES * dt
    # 부하 운전 구간이 시작된 샘플: 앞 샘플이 부하가 아니거나, 앞에서 측정이 끊겼다
    starts = loaded & (gap | ~np.concatenate([[False], loaded[:-1]]))
    start_ts = pd.Series(np.where(starts, ts, np.nan)).ffill().to_numpy()
    steady = df[loaded & (ts - start_ts >= steady_s)]
    if steady.empty:
        return pd.DataFrame(columns=cols)
    key = (steady["ts"] // window_s).astype(np.int64)
    grouped = steady.groupby(key)
    out = grouped[cols].mean()
    out = out[grouped.size() * dt >= min_coverage * window_s]
    out.index = (out.index + 1) * window_s  # 구간이 끝나는 시각
    out.index.name = "ts"
    return out
