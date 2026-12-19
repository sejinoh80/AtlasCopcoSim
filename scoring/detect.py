"""이상탐지 모델 적용: uv run python -m scoring.detect --batch v0 --model nbm_v2

데이터셋의 모든 측정 DB(runs/*.sqlite)에 모델을 적용해 알람 파일을 만든다. 정답은 읽지 않는다.
결과: data/detections/<데이터셋>/<모델>/<run_id>.csv (scoring.alarms 형식) → scoring.score로 채점
모델 파일이 <이름>.json이면 지금 쓰는 모델(nbm), <이름>.pkl이면 7단계 비교 모델(bench.anomaly)이다.
"""

import argparse
import multiprocessing
import os
from pathlib import Path

from pdm.anomaly.model import NormalBehaviorModel
from pdm.storage import read_since
from scoring.alarms import Alarm, write_alarms
from scoring.score import BATCH_DIR, DETECTION_DIR
from scoring.train_anomaly import MODEL_DIR


def load_model(path: Path):
    if path.suffix == ".pkl":
        from bench.anomaly import load

        return load(path)
    return NormalBehaviorModel.load(path)


def model_path(name: str) -> Path:
    for suffix in (".json", ".pkl"):
        if (MODEL_DIR / f"{name}{suffix}").exists():
            return MODEL_DIR / f"{name}{suffix}"
    raise SystemExit(f"모델 {name}.json 또는 {name}.pkl이 {MODEL_DIR}에 없습니다")


def detect_run(args: tuple) -> int:
    model_path, db, out = args
    model = load_model(model_path)
    alarms = model.detect(read_since(db, 0))
    write_alarms(out, [Alarm(a.start, a.end, a.fault) for a in alarms])
    return len(alarms)


def run(batch_dir: Path, model_path: Path, out_dir: Path, workers: int = 1) -> int:
    jobs = [(model_path, db, out_dir / f"{db.stem}.csv") for db in sorted((batch_dir / "runs").glob("*.sqlite"))]
    if workers == 1:
        counts = [detect_run(j) for j in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            counts = pool.map(detect_run, jobs)
    return sum(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="이상탐지 모델을 데이터셋에 적용")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--model", required=True, help="모델 이름 (data/models/<이름>.json 또는 .pkl)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    out_dir = DETECTION_DIR / args.batch / args.model
    total = run(BATCH_DIR / args.batch, model_path(args.model), out_dir, args.workers)
    print(f"알람 {total}건 → {out_dir}")


if __name__ == "__main__":
    main()
