"""RUL 비교 기준선: uv run python -m scoring.baseline_rul --batch v0 --name mean --detections nbm_v2 [--train-batch v0]

- mean: 이상탐지 알람이 켜지면 "학습용 데이터에서 알람부터 고장 시점까지 걸린 평균 시간"을 RUL로 낸다.
  알람이 꺼지면 예측을 거둔다. 고장 종류(알람의 fault)별 평균을 쓰고, 학습용 데이터에 그 종류가 없으면 전체 평균.
  예측 구간은 같은 학습 기록의 10~90% 분위수다. 추세를 보지 않는 가장 단순한 RUL이며, RUL 모델은 이보다 나아야 한다.
- none: 예측 없음. 채점 규칙이 동작하는지 확인하는 용도

평균 시간은 학습용(train) 개체의 정답으로 정한다(여기 scoring에 두는 이유). 예측할 때는 알람 파일만 읽는다.
학습용 개체가 없는 시험 전용 데이터셋(v0_curves 등)은 --train-batch로 다른 데이터셋의 학습용 개체에서 정한다.
결과: data/predictions/<데이터셋>/<이름>/<run_id>.csv (scoring.predictions 형식) → scoring.score_rul로 채점
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scoring import score
from scoring.alarms import Alarm, merge, read_alarms
from scoring.predictions import Prediction, write_predictions
from scoring.score import BATCH_DIR, DETECTION_DIR
from scoring.score_rul import PREDICTION_DIR
from scoring.truth import read_batch

BASELINES = ("mean", "none")
OVERALL = ""  # 고장 종류를 모를 때 쓰는 전체 평균의 키


def lead_times(batch_dir: Path, detection_dir: Path) -> dict[str, list[float]]:
    """학습용 고장 실행에서 첫 탐지부터 고장 시점까지 걸린 시간 [h]. 키는 알람이 추정한 고장 종류."""
    leads: dict[str, list[float]] = {OVERALL: []}
    for truth in read_batch(batch_dir, "train"):
        s = score.score_run(truth, read_alarms(detection_dir / f"{truth.run_id}.csv"))
        if s.detected and s.lead_h is not None:
            leads[OVERALL].append(s.lead_h)
            if s.predicted_fault:
                leads.setdefault(s.predicted_fault, []).append(s.lead_h)
    if not leads[OVERALL]:
        raise SystemExit("학습용 데이터에서 고장 시점 전에 탐지한 실행이 없어 평균을 낼 수 없습니다")
    return leads


def fit_mean(leads: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """고장 종류별 (평균, 10% 분위수, 90% 분위수, 개수)."""
    return {
        k: {"rul_h": float(np.mean(v)), "lo_h": float(np.percentile(v, 10)),
            "hi_h": float(np.percentile(v, 90)), "n": len(v)}
        for k, v in leads.items() if v
    }


def predict_mean(alarms: list[Alarm], table: dict[str, dict[str, float]]) -> list[Prediction]:
    """겹치거나 맞닿은 알람을 한 번의 이상으로 묶고, 켜질 때 예측을 내고 꺼질 때 거둔다."""
    preds = []
    for a in merge(alarms, 0):
        row = table.get(a.fault, table[OVERALL])
        preds.append(Prediction(a.start, row["rul_h"], row["lo_h"], row["hi_h"], a.fault))
        if np.isfinite(a.end):
            preds.append(Prediction(a.end))
    return preds


def run(
    batch_dir: Path, detection_dir: Path | None, out_dir: Path, kind: str,
    train: tuple[Path, Path] | None = None,
) -> int:
    """train: 평균을 정할 (데이터셋, 알람) 폴더. 생략하면 예측할 데이터셋의 학습용 개체."""
    if kind == "mean":
        if detection_dir is None:
            raise ValueError("mean 기준선에는 이상탐지 알람(--detections)이 필요합니다")
        train_batch, train_detections = train or (batch_dir, detection_dir)
        table = fit_mean(lead_times(train_batch, train_detections))
        out_dir.mkdir(parents=True, exist_ok=True)
        info = {"kind": kind, "detections": detection_dir.name, "train_batch": train_batch.name, "lead_h": table}
        (out_dir / "_model.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    elif kind != "none":
        raise ValueError(f"알 수 없는 기준선: {kind}")
    dbs = sorted((batch_dir / "runs").glob("*.sqlite"))
    for db in dbs:
        preds = predict_mean(read_alarms(detection_dir / f"{db.stem}.csv"), table) if kind == "mean" else []
        write_predictions(out_dir / f"{db.stem}.csv", preds)
    return len(dbs)


def main() -> None:
    parser = argparse.ArgumentParser(description="RUL 비교 기준선 예측 만들기")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--name", required=True, choices=BASELINES)
    parser.add_argument("--detections", help="mean이 쓸 이상탐지 알람 (data/detections/<데이터셋>/<모델>)")
    parser.add_argument("--train-batch", help="mean의 평균을 정할 데이터셋. 생략하면 --batch의 학습용 개체")
    args = parser.parse_args()
    if args.name == "mean" and not args.detections:
        parser.error("mean에는 --detections가 필요합니다")
    out_name = f"mean_{args.detections}" if args.name == "mean" else args.name
    out_dir = PREDICTION_DIR / args.batch / out_name
    detection_dir = DETECTION_DIR / args.batch / args.detections if args.detections else None
    train = None
    if args.train_batch:
        train = (BATCH_DIR / args.train_batch, DETECTION_DIR / args.train_batch / args.detections)
    count = run(BATCH_DIR / args.batch, detection_dir, out_dir, args.name, train)
    if args.name == "mean":
        table = json.loads((out_dir / "_model.json").read_text(encoding="utf-8"))["lead_h"]
        print("알람 → 고장 시점 (학습용 개체)")
        for k, row in table.items():
            print(f"  {k or '전체':<12} 평균 {row['rul_h']:6.1f} h  (10~90%: {row['lo_h']:.1f}~{row['hi_h']:.1f} h, {row['n']}회)")
    print(f"{count}개 실행의 예측 → {out_dir}")


if __name__ == "__main__":
    main()
