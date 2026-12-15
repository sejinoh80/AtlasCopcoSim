"""RUL 모델 적용: uv run python -m scoring.predict_rul --batch v0 --model rul_v1

데이터셋의 모든 측정 DB(runs/*.sqlite)에 RUL 모델을 적용해 예측 파일을 만든다. 정답은 읽지 않는다.
결과: data/predictions/<데이터셋>/<모델>/<run_id>.csv (scoring.predictions 형식) → scoring.score_rul로 채점
"""

import argparse
import multiprocessing
import os
from pathlib import Path

from pdm.rul.model import RulModel
from pdm.storage import read_since
from scoring.predictions import Prediction, write_predictions
from scoring.score import BATCH_DIR
from scoring.score_rul import PREDICTION_DIR
from scoring.train_anomaly import MODEL_DIR


def predict_run(args: tuple) -> int:
    model_path, db, out = args
    model = RulModel.load(model_path)
    estimates = model.estimate(read_since(db, 0))
    write_predictions(out, [Prediction(e.ts, e.rul_h, e.lo_h, e.hi_h, e.fault) for e in estimates])
    return sum(e.rul_h is not None for e in estimates)


def run(batch_dir: Path, model_path: Path, out_dir: Path, workers: int = 1) -> int:
    jobs = [(model_path, db, out_dir / f"{db.stem}.csv") for db in sorted((batch_dir / "runs").glob("*.sqlite"))]
    if workers == 1:
        counts = [predict_run(j) for j in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            counts = pool.map(predict_run, jobs)
    return sum(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="RUL 모델을 데이터셋에 적용")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--model", required=True, help="RUL 모델 이름 (data/models/<이름>.json)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    out_dir = PREDICTION_DIR / args.batch / args.model
    total = run(BATCH_DIR / args.batch, MODEL_DIR / f"{args.model}.json", out_dir, args.workers)
    print(f"추정 {total}건 → {out_dir}")


if __name__ == "__main__":
    main()
