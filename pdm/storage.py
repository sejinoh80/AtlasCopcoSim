"""측정값 SQLite 저장소."""

import sqlite3
from pathlib import Path

import pandas as pd


class Storage:
    def __init__(self, path: str | Path, signals: list[str], time_scale: float | None = None):
        """신호마다 열 하나. 레지스터 맵에 새 신호가 생기면 열을 추가한다.

        time_scale(시간 배속)을 알면 함께 남겨, 나중에 이 파일만으로 시간을 환산할 수 있게 한다.
        """
        bad = [s for s in signals if not s.isidentifier()]
        if bad:
            raise ValueError(f"열 이름으로 쓸 수 없는 신호 이름: {bad}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._signals = signals
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA journal_mode=WAL")  # 수집 중에도 대시보드가 읽을 수 있게
        self._db.execute("CREATE TABLE IF NOT EXISTS measurements (ts REAL PRIMARY KEY)")
        existing = {row[1] for row in self._db.execute("PRAGMA table_info(measurements)")}
        for s in signals:
            if s not in existing:
                self._db.execute(f'ALTER TABLE measurements ADD COLUMN "{s}" REAL')
        if time_scale is not None:
            self._db.execute("CREATE TABLE IF NOT EXISTS run_info (name TEXT PRIMARY KEY, value REAL)")
            self._db.execute(
                "INSERT OR REPLACE INTO run_info VALUES ('time_scale', ?)", (time_scale,)
            )
        self._db.commit()
        columns = ", ".join(f'"{s}"' for s in signals)
        marks = ", ".join("?" * (len(signals) + 1))
        self._insert = f"INSERT OR REPLACE INTO measurements (ts, {columns}) VALUES ({marks})"

    def write(self, ts: float, values: dict[str, float]) -> None:
        with self._db:
            self._db.execute(self._insert, [ts, *(values[s] for s in self._signals)])

    def write_many(self, rows: list[tuple[float, dict[str, float]]]) -> None:
        """여러 행을 한 번에 커밋한다. 학습 데이터를 빠르게 만들 때 쓴다."""
        with self._db:
            self._db.executemany(
                self._insert, ([ts, *(values[s] for s in self._signals)] for ts, values in rows)
            )

    def close(self) -> None:
        self._db.close()


def read_latest(path: str | Path) -> pd.DataFrame:
    """가장 최근 측정값 한 행. 데이터가 없으면 빈 표."""
    return _query(path, "SELECT * FROM measurements ORDER BY ts DESC LIMIT 1")


def read_time_scale(path: str | Path) -> float | None:
    """수집할 때 기록한 시간 배속. 파일이나 기록이 없으면 None."""
    if not Path(path).exists():
        return None
    if _query(path, "SELECT name FROM sqlite_master WHERE name = 'run_info'").empty:
        return None
    values = _query(path, "SELECT value FROM run_info WHERE name = 'time_scale'")["value"]
    return None if values.empty else float(values.iloc[0])


def read_first_ts(path: str | Path) -> float | None:
    """가장 오래된 측정 시각."""
    value = _query(path, "SELECT MIN(ts) AS ts FROM measurements")["ts"].iloc[0]
    return None if pd.isna(value) else float(value)


def read_since(
    path: str | Path, since_ts: float, until_ts: float | None = None,
    columns: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """since_ts 이상 until_ts 미만(유닉스 시각)의 측정값."""
    selected = ", ".join(f'"{c}"' for c in columns) if columns else "*"
    return _query(
        path,
        f"SELECT {selected} FROM measurements WHERE ts >= ? AND ts < ? ORDER BY ts",
        (since_ts, float("inf") if until_ts is None else until_ts),
    )


def _query(path: str | Path, sql: str, params: tuple = ()) -> pd.DataFrame:
    """저장소를 읽기 전용으로 열어 조회한다."""
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(sql, db, params=params)
    finally:
        db.close()
