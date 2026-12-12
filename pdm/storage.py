"""측정값 SQLite 저장소."""

import sqlite3
from pathlib import Path

import pandas as pd


class Storage:
    def __init__(self, path: str | Path, signals: list[str]):
        """신호마다 열 하나. 레지스터 맵에 새 신호가 생기면 열을 추가한다."""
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
        self._db.commit()
        columns = ", ".join(f'"{s}"' for s in signals)
        marks = ", ".join("?" * (len(signals) + 1))
        self._insert = f"INSERT OR REPLACE INTO measurements (ts, {columns}) VALUES ({marks})"

    def write(self, ts: float, values: dict[str, float]) -> None:
        with self._db:
            self._db.execute(self._insert, [ts, *(values[s] for s in self._signals)])

    def close(self) -> None:
        self._db.close()


def read_latest(path: str | Path) -> pd.DataFrame:
    """가장 최근 측정값 한 행. 데이터가 없으면 빈 표."""
    return _query(path, "SELECT * FROM measurements ORDER BY ts DESC LIMIT 1")


def read_since(path: str | Path, since_ts: float) -> pd.DataFrame:
    """since_ts(유닉스 시각) 이후의 측정값."""
    return _query(path, "SELECT * FROM measurements WHERE ts >= ? ORDER BY ts", (since_ts,))


def _query(path: str | Path, sql: str, params: tuple = ()) -> pd.DataFrame:
    """저장소를 읽기 전용으로 열어 조회한다."""
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(sql, db, params=params)
    finally:
        db.close()
