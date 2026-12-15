"""측정값 → 정상 부하 운전 구간의 평균. 구간이 끝난 시각을 붙여, 그 시각까지의 데이터만 쓴다."""

import numpy as np
import pandas as pd

LOADED = 2  # 운전 상태 코드: 부하
CONDITIONS = ["motor_speed", "discharge_pressure"]  # 운전점 (예측의 입력)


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

    부하 운전이 steady_s 이상 이어진 샘플만 쓰고, 그런 샘플이 구간의 min_coverage 이상인 구간만 남긴다.
    샘플 간격은 1초로 본다 (수집기와 같음).
    """
    cols = list(dict.fromkeys(CONDITIONS + columns))
    if df.empty:
        return pd.DataFrame(columns=cols)
    loaded = (df["state"].to_numpy() == LOADED).astype(np.int64)
    # 부하 운전이 시작된 뒤 지난 샘플 수
    starts = np.flatnonzero(np.diff(np.concatenate([[0], loaded])) == 1)
    run_start = np.zeros(len(df), dtype=np.int64)
    run_start[starts] = starts
    run_start = np.maximum.accumulate(run_start)
    since = (np.arange(len(df)) - run_start) * loaded
    steady = df[(loaded == 1) & (since >= steady_s)]
    if steady.empty:
        return pd.DataFrame(columns=cols)
    key = (steady["ts"] // window_s).astype(np.int64)
    grouped = steady.groupby(key)
    out = grouped[cols].mean()
    out = out[grouped.size() >= min_coverage * window_s]
    out.index = (out.index + 1) * window_s  # 구간이 끝나는 시각
    out.index.name = "ts"
    return out
