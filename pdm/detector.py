"""탐지기: uv run python -m pdm.detector [--database data/runs/시험.sqlite] [--once]

수집기가 쓰는 측정 DB를 읽어 이상탐지 모델(정상 거동 모델)을 돌리고, 결과를 같은 DB의 표에 쓴다.
대시보드는 이 표만 읽는다. 수집기와 나란히 도는 별도 프로세스이며, 실물에서도 공장 PC에서 같이 돈다.

- 10분 구간(모델 설정)이 끝날 때마다 새 측정값만 읽어 구간 평균을 더하고, 점수와 알람을 다시 계산한다.
  평활과 알람은 과거 구간만 쓰므로 한 번에 전체를 판정한 결과(scoring.detect)와 같다.
- 시각은 컴프레서 기준으로 바꿔 모델에 넣는다 (ts × 시간 배속). 표에는 DB와 같은 실제 시각으로 쓴다.
- 모델 파일이나 시간 배속이 바뀌면 처음부터 다시 계산한다.
- --once: 지금까지의 측정값만 판정하고 끝낸다 (지난 실행 DB나 학습 데이터 DB를 대시보드로 다시 볼 때).

표: anomaly_windows(구간 평균, 컴프레서 시간), anomaly_scores(구간별 대상별 실측·예상·점수),
anomaly_alarms(알람 구간, 끝나지 않았으면 end_ts가 NULL), anomaly_state(모델 이름·해시·진행 위치 등)
"""

import argparse
import hashlib
import json
import logging
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common.config import ROOT, load_yaml
from pdm.anomaly.features import CONDITIONS
from pdm.anomaly.model import NormalBehaviorModel
from pdm.storage import _query, read_since, read_time_scale

log = logging.getLogger("detector")
RESULT_TABLES = ("anomaly_windows", "anomaly_scores", "anomaly_alarms")
WAIT_S = 1.0  # DB가 생길 때까지 기다리는 간격


def model_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class Detector:
    def __init__(self, path: str | Path, model_path: str | Path, time_scale: float = 1.0):
        self.path = Path(path)
        self.model = NormalBehaviorModel.load(Path(model_path))
        self.scale = float(time_scale)
        self._db = sqlite3.connect(self.path, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        signals = {row[1] for row in self._db.execute("PRAGMA table_info(measurements)")}
        if not signals:
            raise ValueError(f"{self.path}: 측정값 표가 없습니다")
        # 실물에 없는 신호는 빼고 구간 평균을 낸다 (그 대상은 모델이 건너뛴다)
        self.columns = [c for c in dict.fromkeys(CONDITIONS + self.model.columns()) if c in signals]
        identity = {
            "model_name": Path(model_path).stem, "model_hash": model_hash(Path(model_path)),
            "time_scale": repr(self.scale), "columns": ",".join(self.columns),
        }
        with self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS anomaly_state (name TEXT PRIMARY KEY, value TEXT)")
            if any(self._state(k) != v for k, v in identity.items()):
                for table in RESULT_TABLES:
                    self._db.execute(f"DROP TABLE IF EXISTS {table}")
                self._db.execute("DELETE FROM anomaly_state")
                identity |= {
                    "model_info": json.dumps(self.model.info, ensure_ascii=False),
                    "model_cfg": json.dumps(self.model.cfg, ensure_ascii=False),
                    "targets": json.dumps(
                        [{"name": t.name, "signal": t.signal, "fault": t.fault, "direction": t.direction}
                         for t in self.model.targets], ensure_ascii=False),
                }
                self._db.executemany("INSERT INTO anomaly_state VALUES (?, ?)", identity.items())
            cols = ", ".join(f'"{c}" REAL' for c in self.columns)
            self._db.execute(f"CREATE TABLE IF NOT EXISTS anomaly_windows (ts REAL PRIMARY KEY, {cols})")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS anomaly_scores (ts REAL, target TEXT, measured REAL, "
                "expected REAL, score REAL, PRIMARY KEY (ts, target))"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS anomaly_alarms (start_ts REAL, end_ts REAL, fault TEXT, target TEXT)"
            )

    def _state(self, name: str) -> str | None:
        row = self._db.execute("SELECT value FROM anomaly_state WHERE name = ?", (name,)).fetchone()
        return None if row is None else row[0]

    def step(self) -> int:
        """끝난 구간을 처리한다. 새로 더한 구간 수를 돌려준다."""
        cfg = self.model.cfg
        window_s = cfg["window_s"]
        latest = self._db.execute("SELECT MAX(ts) FROM measurements").fetchone()[0]
        if latest is None:
            return 0
        boundary = math.floor(latest * self.scale / window_s) * window_s  # 여기까지 끝난 구간 (컴프레서 시간)
        done = float(self._state("processed_until") or "-inf")
        if boundary <= done:
            return 0
        # 부하 운전이 이어진 시간을 알려면 앞쪽 측정값이 조금 더 필요하다
        since = 0.0 if math.isinf(done) else (done - cfg["steady_s"] - window_s) / self.scale
        df = read_since(self.path, since, boundary / self.scale, ("ts", "state", *self.columns))
        df["ts"] = df["ts"] * self.scale
        win = self.model.windows(df)
        win = win[(win.index > done) & (win.index <= boundary)]
        with self._db:
            if not win.empty:
                cols = ", ".join(f'"{c}"' for c in self.columns)
                marks = ", ".join("?" * (len(self.columns) + 1))
                self._db.executemany(
                    f"INSERT OR REPLACE INTO anomaly_windows (ts, {cols}) VALUES ({marks})",
                    win[self.columns].reset_index().itertuples(index=False, name=None),
                )
            self._db.execute(
                "INSERT OR REPLACE INTO anomaly_state VALUES ('processed_until', ?)", (repr(float(boundary)),)
            )
            if not win.empty:
                self._update_results()
        return len(win)

    def _update_results(self) -> None:
        """구간 평균 전체로 점수와 알람을 다시 계산한다. 점수는 새 구간만 더하고, 알람 표는 바꿔 쓴다."""
        win = pd.read_sql_query("SELECT * FROM anomaly_windows ORDER BY ts", self._db).set_index("ts")
        explained = self.model.explain(win)
        if explained.empty:  # 판정할 수 있는 대상이 없다
            return
        last = self._db.execute("SELECT MAX(ts) FROM anomaly_scores").fetchone()[0]
        new = explained.assign(ts=explained["ts"] / self.scale)
        if last is not None:
            new = new[new["ts"] > last + 1e-6]
        self._db.executemany(
            "INSERT OR REPLACE INTO anomaly_scores VALUES (?, ?, ?, ?, ?)", new.itertuples(index=False, name=None)
        )
        order = [t.name for t in self.model.targets if t.name in set(explained["target"])]
        scores = explained.pivot(index="ts", columns="target", values="score")[order]
        self._db.execute("DELETE FROM anomaly_alarms")
        self._db.executemany(
            "INSERT INTO anomaly_alarms VALUES (?, ?, ?, ?)",
            [(a.start / self.scale, None if math.isinf(a.end) else a.end / self.scale, a.fault, a.target)
             for a in self.model.alarms(scores)],
        )

    def close(self) -> None:
        self._db.close()


# --- 대시보드용 읽기 ---------------------------------------------------------


@dataclass
class Results:
    """탐지기가 DB에 남긴 결과. 시각은 모두 DB와 같은 실제 시각(ts)."""

    state: dict[str, str]
    scores: pd.DataFrame  # ts, target, measured, expected, score
    alarms: pd.DataFrame  # start_ts, end_ts(NaN이면 진행 중), fault, target

    @property
    def model_name(self) -> str:
        return self.state.get("model_name", "")

    @property
    def model_info(self) -> dict:
        return json.loads(self.state.get("model_info", "{}"))

    @property
    def model_cfg(self) -> dict:
        return json.loads(self.state.get("model_cfg", "{}"))

    @property
    def time_scale(self) -> float:
        return float(self.state.get("time_scale", "1"))

    @property
    def targets(self) -> list[dict]:
        return json.loads(self.state.get("targets", "[]"))

    @property
    def active(self) -> pd.DataFrame:
        return self.alarms[self.alarms["end_ts"].isna()]

    def latest(self) -> pd.DataFrame:
        """대상별 마지막 구간. 인덱스 = 대상 이름."""
        if self.scores.empty:
            return self.scores.set_index("target")
        return self.scores.sort_values("ts").groupby("target").tail(1).set_index("target")


def read_results(path: str | Path, since_ts: float = 0.0) -> Results | None:
    """탐지기 결과. 탐지기가 이 DB를 아직 처리하지 않았으면 None. 점수는 since_ts 이후만 읽는다."""
    if not Path(path).exists():
        return None
    tables = set(_query(path, "SELECT name FROM sqlite_master WHERE type = 'table'")["name"])
    if not {"anomaly_state", *RESULT_TABLES} <= tables:
        return None
    state = dict(_query(path, "SELECT name, value FROM anomaly_state").itertuples(index=False, name=None))
    scores = _query(path, "SELECT * FROM anomaly_scores WHERE ts >= ? ORDER BY ts", (since_ts,))
    alarms = _query(path, "SELECT * FROM anomaly_alarms ORDER BY start_ts")
    alarms = alarms.astype({"start_ts": float, "end_ts": float})  # 모두 NULL이면 object가 된다
    return Results(state, scores, alarms)


# --- 실행 -----------------------------------------------------------------------


def wait_for_measurements(path: Path) -> None:
    """수집기가 DB와 측정값 표를 만들 때까지 기다린다."""
    while True:
        if path.exists() and not _query(
            path, "SELECT name FROM sqlite_master WHERE name = 'measurements'"
        ).empty:
            return
        time.sleep(WAIT_S)


def run(path: Path, model_path: Path, time_scale: float, once: bool) -> None:
    if not once:
        wait_for_measurements(path)
    detector = Detector(path, model_path, time_scale)
    window_s = detector.model.cfg["window_s"]
    interval = min(max(window_s / time_scale / 4, 1.0), 30.0)  # 구간 하나 동안 몇 번 확인
    log.info("탐지 시작: 모델 %s, 배속 ×%g, %s", model_path.name, time_scale, path)
    try:
        while True:
            added = detector.step()
            if once:
                while added:
                    added = detector.step()
                log.info("판정 완료")
                return
            time.sleep(interval)
    finally:
        detector.close()


def main() -> None:
    cfg = load_yaml("pdm.yaml")
    parser = argparse.ArgumentParser(description="이상탐지 모델로 측정 DB를 판정해 결과를 DB에 쓴다")
    parser.add_argument("--database", help="측정 DB. 생략하면 config/pdm.yaml의 database")
    parser.add_argument("--model", help="모델 파일. 생략하면 config/pdm.yaml의 anomaly_model")
    parser.add_argument("--time-scale", type=float, help="시간 배속. 생략하면 DB에 기록된 값, 없으면 1")
    parser.add_argument("--once", action="store_true", help="지금까지의 측정값만 판정하고 끝낸다")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    path = ROOT / (args.database or cfg["database"])
    model_path = ROOT / (args.model or cfg["anomaly_model"])
    if not model_path.exists():
        raise SystemExit(f"모델 파일이 없습니다: {model_path}")
    if args.once and not path.exists():
        raise SystemExit(f"DB가 없습니다: {path}")
    time_scale = args.time_scale or read_time_scale(path) or 1.0
    try:
        run(path, model_path, time_scale, args.once)
    except KeyboardInterrupt:
        log.info("종료")


if __name__ == "__main__":
    main()
