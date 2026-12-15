"""비교 기준선 알람: uv run python -m scoring.baseline --batch v1 --name controller

측정 DB(runs/*.sqlite)만 읽는다. 정답(manifest.csv, labels/)은 읽지 않는다.
- controller: 경고·고장 코드가 0이 아니면 알람. Elektronikon이 원래 해 주는 수준이며,
  예지보전 모델은 이보다 일찍 잡아야 의미가 있다.
- none: 알람 없음 (탐지율 0%, 오탐 0)
- always: 처음부터 끝까지 알람 (오탐 최대). 채점 규칙이 동작하는지 확인하는 용도
"""

import argparse
from pathlib import Path

from pdm.storage import read_since
from scoring.alarms import Alarm, from_flags, write_alarms
from scoring.score import BATCH_DIR, DETECTION_DIR

BASELINES = ("controller", "none", "always")


def detect(kind: str, db: Path) -> list[Alarm]:
    if kind == "none":
        return []
    df = read_since(db, 0, columns=("ts", "fault_code"))
    if df.empty:
        return []
    if kind == "always":
        return [Alarm(float(df["ts"].iloc[0]))]
    if kind == "controller":
        return from_flags(df["ts"].to_numpy(), df["fault_code"].to_numpy() != 0)
    raise ValueError(f"알 수 없는 기준선: {kind}")


def run(batch_dir: Path, out_dir: Path, kind: str) -> int:
    dbs = sorted((batch_dir / "runs").glob("*.sqlite"))
    for db in dbs:
        write_alarms(out_dir / f"{db.stem}.csv", detect(kind, db))
    return len(dbs)


def main() -> None:
    parser = argparse.ArgumentParser(description="비교 기준선 알람 만들기")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--name", required=True, choices=BASELINES)
    args = parser.parse_args()
    out_dir = DETECTION_DIR / args.batch / args.name
    count = run(BATCH_DIR / args.batch, out_dir, args.name)
    print(f"{count}개 실행의 알람 → {out_dir}")


if __name__ == "__main__":
    main()
