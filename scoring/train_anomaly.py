"""이상탐지 모델 학습: uv run python -m scoring.train_anomaly --batch v0 --name nbm_v2

학습용(train) 개체의 정상 데이터만 쓴다: 고장 없는 실행 전체와, 고장 실행의 고장 시작 전 구간.
어느 구간이 정상인지 정답으로 고르므로 여기(scoring)에 둔다. 시험용(test) 개체는 보지 않는다.
- 정상 잔차 크기(σ)와 기준값은 개체를 하나씩 빼고 학습해 빠진 개체에 적용한 결과로 정한다
  (처음 보는 기계 역할, pdm.anomaly.model.NormalBehaviorModel.fit).
결과: data/models/<이름>.json (config/anomaly.yaml의 설정과 학습한 계수·기준값)

--kind gbr|iforest|ae|lstm: 7단계 비교 모델 (bench.anomaly, bench.deep, 설정 config/bench.yaml). 같은 정상 구간으로 학습하고
data/models/<이름>.pkl로 저장한다. 예: uv run python -m scoring.train_anomaly --batch v1 --kind gbr --name gbr_v1
"""

import argparse
import multiprocessing
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from common.config import ROOT, load_yaml
from pdm.anomaly.model import NormalBehaviorModel
from pdm.storage import read_since
from scoring.score import BATCH_DIR
from scoring.truth import RunTruth, read_batch

MODEL_DIR = ROOT / "data" / "models"


def normal_windows(args: tuple) -> pd.DataFrame:
    """한 실행의 정상 구간 → 구간 평균."""
    model, db, truth = args
    df = read_since(db, truth.run_start, truth.normal_end)
    win = model.windows(df)
    win["run"] = truth.run_id
    win["unit"] = truth.unit
    return win


def collect(model: NormalBehaviorModel, batch_dir: Path, truths: list[RunTruth], workers: int) -> pd.DataFrame:
    jobs = [(model, batch_dir / "runs" / f"{t.run_id}.sqlite", t) for t in truths]
    if workers == 1:
        parts = [normal_windows(j) for j in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(normal_windows, jobs)
    return pd.concat(parts)


def train(batch_dir: Path, cfg: dict, workers: int = 1) -> NormalBehaviorModel:
    truths = read_batch(batch_dir, "train")
    model = NormalBehaviorModel(cfg)
    win = collect(model, batch_dir, truths, workers)
    model.fit(win)
    model.info |= {
        "batch": batch_dir.name, "units": sorted(int(u) for u in win["unit"].unique()), "windows": len(win),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    return model


def train_bench(batch_dir: Path, kind: str, workers: int = 1):
    """비교 모델 학습 (bench.anomaly). 정상 구간 고르기는 nbm과 같다."""
    from bench.anomaly import make

    model = make(kind)
    win = collect(model, batch_dir, read_batch(batch_dir, "train"), workers)
    model.fit(win)
    model.info |= {
        "batch": batch_dir.name, "units": sorted(int(u) for u in win["unit"].unique()), "windows": len(win),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="이상탐지 모델 학습 (기본은 정상 거동 모델링(NBM)의 다항 회귀)")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--name", required=True, help="모델 이름 → data/models/<이름>.json (비교 모델은 .pkl)")
    parser.add_argument("--kind", default="nbm", help="nbm(NBM의 다항 회귀, 기본) 또는 비교 모델 gbr, iforest, ae, lstm")
    parser.add_argument("--config", default="anomaly.yaml", help="config/ 안의 설정 파일 (nbm)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if args.kind != "nbm":
        bench = train_bench(BATCH_DIR / args.batch, args.kind, args.workers)
        path = MODEL_DIR / f"{args.name}.pkl"
        bench.save(path)
        i = bench.info
        print(f"학습 ({args.kind}): 개체 {i['units']} ({i['windows']}구간, 기준값은 개체 하나씩 빼고 교차 검증)")
        print(f"{'채널':<14}{'고장':<12}{'크기':>10}{'정상 최대':>12}{'기준값':>10}")
        for ch in bench.channels:
            print(f"{ch.name:<14}{ch.fault or '-':<12}{ch.scale:>10.4g}{i['cv_peak'][ch.name]:>12.2f}{ch.threshold:>10.2f}")
        print(f"저장: {path}")
        return
    model = train(BATCH_DIR / args.batch, load_yaml(args.config), args.workers)
    path = MODEL_DIR / f"{args.name}.json"
    model.save(path)
    i = model.info
    print(f"학습: 개체 {i['units']} ({i['windows']}구간, σ·기준값은 개체 하나씩 빼고 교차 검증)")
    print(f"{'대상':<14}{'고장':<12}{'σ':>10}{'정상 최대(σ)':>14}{'기준값(σ)':>12}")
    for t in model.targets:
        print(f"{t.name:<14}{t.fault:<12}{t.sigma:>10.4f}{i['cv_peak'][t.name]:>14.2f}{t.threshold:>12.2f}")
    if i["skipped_targets"]:
        print(f"신호가 없어 건너뜀: {', '.join(i['skipped_targets'])}")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
