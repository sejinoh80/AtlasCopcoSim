"""RUL 모델 적용: uv run python -m scoring.predict_rul --batch v0 --model rul_v1 [--threshold-scale 0.9]

데이터셋의 모든 측정 DB(runs/*.sqlite)에 RUL 모델을 적용해 예측 파일을 만든다. 정답은 읽지 않는다.
결과: data/predictions/<데이터셋>/<모델>/<run_id>.csv (scoring.predictions 형식) → scoring.score_rul로 채점

--threshold-scale: 기준선 민감도 시험. 모든 대상의 고장 기준선에 이 배율을 곱해 적용한다. 실물에서 제조사 한계를
건강 지표 단위로 옮겨 적을 때의 오차를 흉내 낸다. 결과는 <모델>_t<배율> (예: rul_v2_t0.9)
모델 파일이 <이름>.json이면 지금 쓰는 모델(rul), <이름>.pkl이면 7단계 비교 모델(bench.rul. 기준선 배율은 쓰지 않는다).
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
    model_path, db, out, threshold_scale = args
    if model_path.suffix == ".pkl":
        from bench.rul import load

        preds = load(model_path).estimate(read_since(db, 0))
        write_predictions(out, preds)
        return sum(p.rul_h is not None for p in preds)
    model = RulModel.load(model_path)
    for t in model.targets:
        if t.threshold is not None:
            t.threshold *= threshold_scale
    estimates = model.estimate(read_since(db, 0))
    write_predictions(out, [Prediction(e.ts, e.rul_h, e.lo_h, e.hi_h, e.fault) for e in estimates])
    return sum(e.rul_h is not None for e in estimates)


def run(batch_dir: Path, model_path: Path, out_dir: Path, workers: int = 1, threshold_scale: float = 1.0) -> int:
    jobs = [
        (model_path, db, out_dir / f"{db.stem}.csv", threshold_scale)
        for db in sorted((batch_dir / "runs").glob("*.sqlite"))
    ]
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
    parser.add_argument("--threshold-scale", type=float, default=1.0, help="고장 기준선 배율 (민감도 시험)")
    args = parser.parse_args()
    if args.threshold_scale <= 0:
        parser.error("--threshold-scale은 0보다 커야 합니다")
    name = args.model if args.threshold_scale == 1 else f"{args.model}_t{args.threshold_scale:g}"
    out_dir = PREDICTION_DIR / args.batch / name
    path = next((MODEL_DIR / f"{args.model}{s}" for s in (".json", ".pkl") if (MODEL_DIR / f"{args.model}{s}").exists()), None)
    if path is None:
        raise SystemExit(f"모델 {args.model}.json 또는 .pkl이 {MODEL_DIR}에 없습니다")
    if path.suffix == ".pkl" and args.threshold_scale != 1:
        parser.error("--threshold-scale은 rul 모델(.json)에만 쓴다")
    total = run(BATCH_DIR / args.batch, path, out_dir, args.workers, args.threshold_scale)
    print(f"추정 {total}건 → {out_dir}")


if __name__ == "__main__":
    main()
