"""탐지기: uv run python -m pdm.detector [--database data/runs/시험.sqlite] [--once]

수집기가 쓰는 측정 DB를 읽어 이상탐지 모델(NBM 방법론의 다항 회귀)과 RUL 모델을 돌리고, 결과를 같은 DB의 표에 쓴다.
대시보드는 이 표만 읽는다. 수집기와 나란히 도는 별도 프로세스이며, 실물에서도 공장 PC에서 같이 돈다.

- 10분 구간(모델 설정)이 끝날 때마다 새 측정값만 읽어 구간 평균을 더하고, 점수와 알람을 다시 계산한다.
  평활과 알람은 과거 구간만 쓰므로 한 번에 전체를 판정한 결과(scoring.detect)와 같다.
- 시각은 컴프레서 기준으로 바꿔 모델에 넣는다 (ts × 시간 배속). 표에는 DB와 같은 실제 시각으로 쓴다.
- RUL 모델(config/pdm.yaml의 rul_model)은 같은 구간 평균으로 계산한다. 결과는 처음부터 한 번에 계산한 것
  (scoring.predict_rul)과 같다. RUL 모델에 든 이상탐지 모델이 탐지기의 모델과 다르면 RUL은 끈다.
  단, 그 모델을 이 기계에 재보정한 것(pdm.recalibrate)이면 바꿔 끼워 계산한다.
- 모델 파일이나 시간 배속이 바뀌면 처음부터 다시 계산한다.
- --once: 지금까지의 측정값만 판정하고 끝낸다 (지난 실행 DB나 학습 데이터 DB를 대시보드로 다시 볼 때).

표: anomaly_windows(구간 평균, 컴프레서 시간), anomaly_scores(구간별 대상별 실측·예상·점수),
anomaly_alarms(알람 구간, 끝나지 않았으면 end_ts가 NULL), anomaly_state(모델 이름·해시·진행 위치 등),
rul_clock(구간 경계별 모터 운전 시간, 컴프레서 시간), rul_health(구간별 0점 보정한 건강 지표),
rul_estimates(RUL 추정. 바뀔 때마다 한 줄, rul_h가 NULL이면 추정을 거둔 것. 시간은 컴프레서 기준 [h])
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
import numpy as np

from pdm.anomaly.features import CONDITIONS, GAP_SAMPLES
from pdm.anomaly.model import NormalBehaviorModel
from pdm.rul.model import RulModel
from pdm.storage import _query, read_since, read_time_scale

log = logging.getLogger("detector")
ANOMALY_TABLES = ("anomaly_windows", "anomaly_scores", "anomaly_alarms")
RUL_TABLES = ("rul_clock", "rul_health", "rul_estimates")
RESULT_TABLES = ANOMALY_TABLES + RUL_TABLES
ESTIMATE_COLUMNS = ("ts", "rul_h", "lo_h", "hi_h", "fault", "target", "run_h", "util", "t0", "p", "b")
WAIT_S = 1.0  # DB가 생길 때까지 기다리는 간격


def model_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_rul(path: Path | None, anomaly: NormalBehaviorModel) -> RulModel | None:
    """RUL 모델. 파일이 없거나 이상탐지 모델이 다르면 None (RUL 없이 탐지만 한다).

    탐지기의 모델이 RUL 모델 속 이상탐지 모델을 재보정한 것이면 바꿔 끼운다. 재보정은 예측식만 고치고 σ·기준값을
    유지하므로, 건강 지표 단위인 RUL 기준선을 그대로 쓸 수 있다.
    """
    if path is None:
        return None
    if not Path(path).exists():
        log.warning("RUL 모델 파일이 없어 RUL을 계산하지 않습니다: %s", path)
        return None
    rul = RulModel.load(Path(path))
    learned = rul.anomaly.fingerprint()
    if anomaly.info.get("recalibration", {}).get("base_fingerprint") == learned:
        rul.anomaly = anomaly
    elif anomaly.fingerprint() != learned:
        log.warning("RUL 모델 %s은(는) 다른 이상탐지 모델로 학습되어 RUL을 계산하지 않습니다", Path(path).name)
        return None
    return rul


class Detector:
    def __init__(self, path: str | Path, model_path: str | Path, time_scale: float = 1.0,
                 rul_path: str | Path | None = None):
        self.path = Path(path)
        self.model = NormalBehaviorModel.load(Path(model_path))
        self.rul = load_rul(rul_path, self.model)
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
            "rul_model_name": Path(rul_path).stem if self.rul else "",
            "rul_model_hash": model_hash(Path(rul_path)) if self.rul else "",
        }
        with self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS anomaly_state (name TEXT PRIMARY KEY, value TEXT)")
            # 기록 시작 시각 없이 처리된 DB(이전 버그)는 RUL을 계산할 수 없어 처음부터 다시 한다
            no_start = self.rul and self._state("processed_until") is not None and self._state("rul_start_ts") is None
            if no_start or any(self._state(k) != v for k, v in identity.items()):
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
                if self.rul:
                    signals = {t.name: t.signal for t in self.model.targets}
                    identity |= {
                        "rul_info": json.dumps(self.rul.info, ensure_ascii=False),
                        "rul_cfg": json.dumps(self.rul.cfg, ensure_ascii=False),
                        "rul_targets": json.dumps(
                            [{"name": t.name, "anomaly": t.anomaly, "signal": signals.get(t.anomaly, ""),
                              "fault": t.fault, "hi": t.hi, "threshold": t.threshold}
                             for t in self.rul.usable() if t.threshold is not None],
                            ensure_ascii=False),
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
            self._db.execute("CREATE TABLE IF NOT EXISTS rul_clock (ts REAL PRIMARY KEY, run_h REAL)")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS rul_health (ts REAL, target TEXT, value REAL, run_h REAL, "
                "PRIMARY KEY (ts, target))"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS rul_estimates (ts REAL PRIMARY KEY, rul_h REAL, lo_h REAL, hi_h REAL, "
                "fault TEXT, target TEXT, run_h REAL, util REAL, t0 REAL, p REAL, b REAL)"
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
        if df.empty and math.isinf(done):
            return 0  # 첫 측정값이 든 구간이 아직 안 끝났다. 여기서 처리한 것으로 남기면 기록 시작 시각을 놓친다
        df["ts"] = df["ts"] * self.scale
        win = self.model.windows(df)
        win = win[(win.index > done) & (win.index <= boundary)]
        with self._db:
            if self.rul:
                self._update_clock(df, done, boundary)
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
                all_win = pd.read_sql_query("SELECT * FROM anomaly_windows ORDER BY ts", self._db).set_index("ts")
                self._update_results(all_win)
                if self.rul:
                    self._update_rul(all_win)
        return len(win)

    def _update_clock(self, df: pd.DataFrame, done: float, boundary: float) -> None:
        """구간 경계마다 그때까지의 모터 운전 시간을 남긴다 (pdm.rul.model.run_clock·clock_at과 같은 셈).

        경계 G의 값 = 끝 샘플이 G보다 앞인 샘플 간격 중, 앞 샘플에서 모터가 돌았고 측정이 끊기지 않은 간격의 합.
        """
        if df.empty:
            return
        window_s = self.model.cfg["window_s"]
        ts = df["ts"].to_numpy(dtype=float)
        if math.isinf(done):
            self._db.execute("INSERT OR REPLACE INTO anomaly_state VALUES ('rul_start_ts', ?)", (repr(float(ts[0])),))
        if len(df) < 2:
            return
        dt = np.diff(ts)
        running = df["state"].isin(self.rul.cfg["running_states"]).to_numpy()[:-1]
        add = np.where((dt <= GAP_SAMPLES * float(np.median(dt))) & running, dt, 0.0) / 3600
        end = ts[1:]
        if math.isinf(done):
            base, first = 0.0, math.ceil(ts[0] / window_s) * window_s
        else:
            row = self._db.execute("SELECT run_h FROM rul_clock WHERE ts = ?", (done,)).fetchone()
            base, first = (row[0] if row else 0.0), done + window_s
            keep = end >= done  # 앞 단계에서 센 간격은 빼고
            end, add = end[keep], add[keep]
        grid = np.arange(first, boundary + window_s / 2, window_s)
        cum = np.concatenate([[0.0], np.cumsum(add)])
        hours = base + cum[np.searchsorted(end, grid, side="left")]
        self._db.executemany("INSERT OR REPLACE INTO rul_clock VALUES (?, ?)", zip(grid.tolist(), hours.tolist()))

    def _run_h_at(self):
        """시각(컴프레서) → 운전 시간. 기록 처음은 0, 구간 경계 사이는 직선으로 잇는다 (RUL은 경계에서만 묻는다)."""
        clock = pd.read_sql_query("SELECT ts, run_h FROM rul_clock ORDER BY ts", self._db)
        start = float(self._state("rul_start_ts"))
        g_ts = np.concatenate([[start], clock["ts"].to_numpy()])
        g_h = np.concatenate([[0.0], clock["run_h"].to_numpy()])
        return lambda t: np.interp(t, g_ts, g_h, left=0.0), start

    def _update_rul(self, win: pd.DataFrame) -> None:
        """새 구간의 RUL 추정과 건강 지표를 더한다. 앞 구간은 켜짐 상태를 따라가는 데만 쓴다."""
        if self._state("rul_start_ts") is None:
            return
        run_h_at, start = self._run_h_at()
        since = float(self._state("rul_until") or "-inf")
        last = self._db.execute("SELECT rul_h FROM rul_estimates ORDER BY ts DESC LIMIT 1").fetchone()
        showing = last is not None and last[0] is not None
        rows = []
        for e in self.rul.estimate_windows(win, run_h_at, start, since, showing):
            tr = e.trend
            rows.append((e.ts / self.scale, e.rul_h, e.lo_h, e.hi_h, e.fault, e.target, e.run_h, e.util,
                         *((tr.t0, tr.p, tr.b) if tr else (None, None, None))))
        marks = ", ".join("?" * len(ESTIMATE_COLUMNS))
        self._db.executemany(f"INSERT OR REPLACE INTO rul_estimates VALUES ({marks})", rows)
        self._db.execute("INSERT OR REPLACE INTO anomaly_state VALUES ('rul_until', ?)", (repr(float(win.index[-1])),))

        health = self.rul.corrected_health(win, start)
        if health is None:
            return
        last_h = self._db.execute("SELECT MAX(ts) FROM rul_health").fetchone()[0]
        if last_h is not None:
            health = health[health.index > last_h * self.scale + 1e-6]
        run_h = run_h_at(health.index.to_numpy(dtype=float))
        self._db.executemany("INSERT OR REPLACE INTO rul_health VALUES (?, ?, ?, ?)", [
            (ts / self.scale, name, float(v), float(h))
            for (ts, values), h in zip(health.iterrows(), run_h)
            for name, v in values.items() if np.isfinite(v)
        ])

    def _update_results(self, win: pd.DataFrame) -> None:
        """구간 평균 전체로 점수와 알람을 다시 계산한다. 점수는 새 구간만 더하고, 알람 표는 바꿔 쓴다."""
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
    estimates: pd.DataFrame = None  # ESTIMATE_COLUMNS. rul_h가 NaN이면 추정을 거둔 것
    health: pd.DataFrame = None  # ts, target, value, run_h

    def __post_init__(self):
        if self.estimates is None:
            self.estimates = pd.DataFrame(columns=list(ESTIMATE_COLUMNS))
        if self.health is None:
            self.health = pd.DataFrame(columns=["ts", "target", "value", "run_h"])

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

    @property
    def rul_model_name(self) -> str:
        """RUL을 계산했으면 그 모델 이름, 아니면 빈 문자열."""
        return self.state.get("rul_model_name", "")

    @property
    def rul_info(self) -> dict:
        return json.loads(self.state.get("rul_info", "{}"))

    @property
    def rul_cfg(self) -> dict:
        return json.loads(self.state.get("rul_cfg", "{}"))

    @property
    def rul_targets(self) -> list[dict]:
        return json.loads(self.state.get("rul_targets", "[]"))

    def rul(self, now: float) -> dict | None:
        """시각 now(실제 시각)에 보일 RUL 추정. 마지막 추정에서 지난 시간만큼 줄인다 (컴프레서 기준 [h]).

        추정을 거뒀거나 없으면 None. 값: ts, rul_h, lo_h, hi_h, fault, target, run_h, util, t0, p, b
        """
        if self.estimates.empty:
            return None
        row = self.estimates.iloc[-1].to_dict()
        if pd.isna(row["rul_h"]):
            return None
        aged = max(now - row["ts"], 0.0) * self.time_scale / 3600
        for k in ("rul_h", "lo_h", "hi_h"):
            row[k] = max(row[k] - aged, 0.0)
        return row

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
    if not {"anomaly_state", *ANOMALY_TABLES} <= tables:
        return None
    state = dict(_query(path, "SELECT name, value FROM anomaly_state").itertuples(index=False, name=None))
    scores = _query(path, "SELECT * FROM anomaly_scores WHERE ts >= ? ORDER BY ts", (since_ts,))
    alarms = _query(path, "SELECT * FROM anomaly_alarms ORDER BY start_ts")
    alarms = alarms.astype({"start_ts": float, "end_ts": float})  # 모두 NULL이면 object가 된다
    if not set(RUL_TABLES) <= tables:  # RUL 표가 생기기 전의 탐지기가 처리한 DB
        return Results(state, scores, alarms)
    numeric = {c: float for c in ESTIMATE_COLUMNS if c not in ("fault", "target")}
    estimates = _query(path, "SELECT * FROM rul_estimates ORDER BY ts").astype(numeric)
    health = _query(path, "SELECT * FROM rul_health WHERE ts >= ? ORDER BY ts", (since_ts,))
    return Results(state, scores, alarms, estimates, health)


# --- 실행 -----------------------------------------------------------------------


def max_time_scale(window_s: float, poll_s: float) -> float:
    """판정할 수 있는 가장 큰 배속. 넘으면 폴링 간격이 컴프레서 시간으로 구간보다 길어 측정이 없는 구간이 생긴다."""
    return window_s / poll_s


def wait_for_measurements(path: Path) -> None:
    """수집기가 DB와 측정값 표를 만들 때까지 기다린다."""
    while True:
        if path.exists() and not _query(
            path, "SELECT name FROM sqlite_master WHERE name = 'measurements'"
        ).empty:
            return
        time.sleep(WAIT_S)


def run(path: Path, model_path: Path, time_scale: float, once: bool, rul_path: Path | None = None) -> None:
    if not once:
        wait_for_measurements(path)
    detector = Detector(path, model_path, time_scale, rul_path)
    window_s = detector.model.cfg["window_s"]
    interval = min(max(window_s / time_scale / 4, 1.0), 30.0)  # 구간 하나 동안 몇 번 확인
    rul = f", RUL {rul_path.name}" if detector.rul else ""
    log.info("탐지 시작: 모델 %s%s, 배속 ×%g, %s", model_path.name, rul, time_scale, path)
    limit = max_time_scale(window_s, load_yaml("pdm.yaml")["poll_interval_s"])
    if time_scale > limit:
        log.warning(
            "경고: 배속 ×%g은 너무 빨라 측정이 없는 판정 구간이 생깁니다. 이상탐지와 잔여 수명이 늦거나 나오지 않으니 "
            "×%g 이하로 실행하세요.", time_scale, limit,
        )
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
    parser.add_argument("--rul-model", help="RUL 모델 파일. 생략하면 config/pdm.yaml의 rul_model. none이면 끈다")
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
    rul = args.rul_model or cfg.get("rul_model")
    rul_path = None if not rul or rul == "none" else ROOT / rul
    try:
        run(path, model_path, time_scale, args.once, rul_path)
    except KeyboardInterrupt:
        log.info("종료")


if __name__ == "__main__":
    main()
