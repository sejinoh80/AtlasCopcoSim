"""RUL 모델 학습: uv run python -m scoring.train_rul --batch v0 --anomaly nbm_v2 --name rul_v1

RUL 모델에서 학습하는 것은 대상별 고장 기준선뿐이다 (추세는 기계마다 추정할 때 맞춘다).
설정(config/rul.yaml)에 threshold를 적은 대상은 그 값을 그대로 쓰고, 없는 대상만 학습용(train) 개체로 정한다.

기준선 = 고장 시점의 건강 지표(0점 보정 후)를 실행마다 구해 중앙값을 낸 것. 고장 시점은 데이터셋의 정답 정의(scoring.truth)를 따른다.
- limit: 그 고장의 열화량이 한계에 닿은 때. 쿨러는 온도 경고(또는 알람 정지)가 처음 난 때. 실물에서도 경고 기록으로
  같은 방법을 쓸 수 있다 (경고는 컨트롤러가 남긴다)
- severity (v0): 진행률 100%일 때의 값 ÷ 그 실행의 영향 크기(scale). 영향 크기 1배인 고장이 100%일 때의 건강 지표이며,
  실물에서는 볼 수 없는 값이다
고장 시점의 값은 그때까지의 건강 지표에 추정과 같은 추세(pdm.rul.model.fit_trend)를 맞춰 읽는다
(잡음을 줄이고, 구간 평균이 과거로 늦는 것을 피한다). 영향 크기는 정답(라벨 옆 JSON)에서 읽으므로 여기(scoring)에 둔다.
결과: data/models/<이름>.json (이상탐지 모델을 함께 담는다)

--kind rf|gbm|lstm|cnn: 7단계 비교 모델 (bench.rul, 설정 config/bench.yaml). 켜짐 조건·고장 종류·건강 지표는 --base의
지금 쓰는 RUL 모델(rul)과 같고, RUL 값을 학습용 개체의 정답 RUL(고장 시점까지의 달력 시간)로 지도 학습한다. data/models/<이름>.pkl
예: uv run python -m scoring.train_rul --batch v1 --kind gbm --base models/rul_v4.json --name rul_gbm_v1
"""

import argparse
import csv
import json
import multiprocessing
import os
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from common.config import ROOT, load_yaml
from pdm.anomaly.model import NormalBehaviorModel
from pdm.rul.model import RulModel, clock_at, fit_trend, run_clock
from pdm.storage import read_since
from scoring.score import BATCH_DIR
from scoring.train_anomaly import MODEL_DIR
from scoring.truth import NO_LIMIT, RunTruth, batch_rule, read_batch

BUNDLED_DIR = ROOT / "models"


def anomaly_path(name: str) -> Path:
    """이상탐지 모델 파일: data/models/<이름>.json, 없으면 저장소의 models/<이름>.json.

    .json으로 끝나면 저장소 기준 경로로 본다 (예: models/nbm_v2.json. 탐지기와 같은 파일로 학습할 때).
    """
    if name.endswith(".json"):
        path = ROOT / name
        if not path.exists():
            raise SystemExit(f"이상탐지 모델 파일이 없습니다: {path}")
        return path
    for d in (MODEL_DIR, BUNDLED_DIR):
        if (d / f"{name}.json").exists():
            return d / f"{name}.json"
    raise SystemExit(f"이상탐지 모델 {name}이(가) {MODEL_DIR}에도 {BUNDLED_DIR}에도 없습니다")


def fault_plans(batch_dir: Path) -> dict[str, dict]:
    """실행별 고장 진행 계획 (라벨 옆 JSON의 faults: start_h, duration_h, exponent, scale)."""
    with open(batch_dir / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "done"]
    return {
        r["run_id"]: json.loads((batch_dir / r["labels"]).with_suffix(".json").read_text(encoding="utf-8"))["faults"]
        for r in rows
    }


def full_time(truth: RunTruth, fault: str) -> float | None:
    """그 고장이 진행률 100%에 닿은 시각."""
    return next((ts for ts, s in truth.severity_log.get(fault, []) if s >= 1.0), None)


def reference(truth: RunTruth, fault: str, rule: str, scale: float) -> tuple[float, float] | None:
    """기준선을 읽을 (시각, 나눌 값). 그 실행에서 이 고장의 고장 시점이 없으면 None."""
    if rule == "severity":
        t100 = full_time(truth, fault)
        return None if t100 is None else (t100, scale)  # None: 100% 전에 알람 정지로 끝났다
    if fault in NO_LIMIT:  # 쿨러: 온도 경고나 알람 정지
        ok = truth.t_fail is not None and truth.fail_reason in ("warning", "trip")
        return (truth.t_fail, 1.0) if ok else None
    t = truth.limit_ts.get(fault)
    return None if t is None else (t, 1.0)


def run_values(args: tuple) -> list[tuple[str, float]]:
    """한 실행에서 대상별 (이름, 고장 시점의 건강 지표). severity 정의면 영향 크기로 나눈다."""
    model, db, truth, plans, rule = args
    df = read_since(db, 0)
    hi = model.health(model.anomaly.windows(df))
    base = model.baseline(hi, float(df["ts"].iloc[0]))
    if base is None:
        return []
    clock_ts, clock_h = run_clock(df, model.cfg["running_states"])
    run_h = clock_at(hi.index.to_numpy(dtype=float), clock_ts, clock_h)
    tr = model.cfg["trend"]
    out = []
    for t in model.usable():
        if t.threshold is not None or t.fault not in plans:
            continue
        ref = reference(truth, t.fault, rule, plans[t.fault]["scale"])
        if ref is None:
            continue
        t_ref, divisor = ref
        y = hi[t.name].to_numpy() - base[t.name]
        ok = (hi.index.to_numpy() <= t_ref) & np.isfinite(y)
        trend = fit_trend(run_h[ok], y[ok], hi[f"{t.name}_w"].to_numpy()[ok], tr["powers"], tr["t0_grid"], tr["min_points"])
        if trend is not None:
            out.append((t.name, trend.value(float(clock_at(t_ref, clock_ts, clock_h))) / divisor))
    return out


def train(batch_dir: Path, cfg: dict, anomaly: NormalBehaviorModel, workers: int = 1) -> RulModel:
    model = RulModel(cfg, anomaly)
    rule = batch_rule(batch_dir)
    truths = [t for t in read_batch(batch_dir, "train", rule) if t.has_fault]
    plans = fault_plans(batch_dir)
    to_learn = {t.fault for t in model.usable() if t.threshold is None}
    jobs = [
        (model, batch_dir / "runs" / f"{t.run_id}.sqlite", t, plans[t.run_id], rule)
        for t in truths if t.faults & to_learn  # 학습할 기준선과 관계없는 실행은 읽지 않는다
    ]
    if workers == 1:
        parts = [run_values(j) for j in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(run_values, jobs)
    values: dict[str, list[float]] = {}
    for name, v in (x for part in parts for x in part):
        values.setdefault(name, []).append(v)
    learned = {}
    for t in model.usable():
        if t.threshold is not None:
            continue
        v = values.get(t.name)
        if not v:
            raise SystemExit(f"{t.name}: 학습용 데이터에 {t.fault} 고장의 고장 시점이 있는 실행이 없어 기준선을 정할 수 없습니다")
        t.threshold = median(v)
        learned[t.name] = {"n": len(v), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
    model.info |= {
        "batch": batch_dir.name, "failure": rule, "anomaly_model": anomaly.info.get("name", ""), "learned_thresholds": learned,
        "skipped_targets": [t.name for t in model.targets if t not in model.usable()],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    return model


def bench_rows(args: tuple):
    """한 실행 → 비교 모델 학습 행 (켜진 구간 중 고장 시점 전), 시퀀스, 정답 RUL [h], 개체 번호."""
    model, db, truth = args
    rows, seq, _ = model.features(read_since(db, 0))
    if rows.empty:
        return rows, seq, np.zeros(0), np.zeros(0)
    keep = (rows["ts"] < truth.t_fail).to_numpy()
    rul = (truth.t_fail - rows["ts"].to_numpy()[keep]) / 3600
    return rows[keep].reset_index(drop=True), seq[keep] if model.sequence else seq, rul, np.full(keep.sum(), truth.unit)


def train_bench(batch_dir: Path, kind: str, base_path: Path, workers: int = 1):
    """비교 모델 학습 (bench.rul). 학습용 개체 중 고장 시점이 있는 고장 실행만 쓴다."""
    from bench.rul import make

    model = make(kind, RulModel.load(base_path))
    rule = batch_rule(batch_dir)
    truths = [t for t in read_batch(batch_dir, "train", rule) if t.has_fault and t.t_fail is not None]
    jobs = [(model, batch_dir / "runs" / f"{t.run_id}.sqlite", t) for t in truths]
    if workers == 1:
        parts = [bench_rows(j) for j in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(bench_rows, jobs)
    parts = [p for p in parts if not p[0].empty]
    rows = pd.concat([p[0] for p in parts], ignore_index=True)
    seq = np.concatenate([p[1] for p in parts]) if model.sequence else parts[0][1]
    rul = np.concatenate([p[2] for p in parts])
    units = np.concatenate([p[3] for p in parts])
    model.fit(rows, seq, rul, units)
    model.info |= {"batch": batch_dir.name, "failure": rule, "base": base_path.name, "runs": len(parts),
                   "trained_at": datetime.now().isoformat(timespec="seconds")}
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="RUL 모델 학습 (고장 기준선)")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--anomaly", help="이상탐지 모델 이름 (data/models/ 또는 models/의 <이름>.json). --kind rul에 필요")
    parser.add_argument("--kind", default="rul", help="rul(열화 추세 extrapolation, 기본) 또는 비교 모델 rf, gbm, lstm, cnn")
    parser.add_argument("--base", default="models/rul_v4.json", help="비교 모델의 켜짐 조건을 가져올 rul 모델 (저장소 기준 경로)")
    parser.add_argument("--name", required=True, help="모델 이름 → data/models/<이름>.json")
    parser.add_argument("--config", default="rul.yaml", help="config/ 안의 설정 파일")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if args.kind != "rul":
        bench = train_bench(BATCH_DIR / args.batch, args.kind, ROOT / args.base, args.workers)
        path = MODEL_DIR / f"{args.name}.pkl"
        bench.save(path)
        i = bench.info
        print(f"학습 ({args.kind}, 켜짐 조건 {i['base']}): 실행 {i['runs']}회, {i['rows']}행")
        print(f"교차 검증(개체 {bench.params['cv_folds']}묶음) log 오차: 평균 절대 {i['cv_mae_log']}, 10~90% {i['cv_q10_q90']}")
        print(f"저장: {path}")
        return
    if not args.anomaly:
        parser.error("--kind rul은 --anomaly가 필요합니다")
    anomaly = NormalBehaviorModel.load(anomaly_path(args.anomaly))
    anomaly.info["name"] = Path(args.anomaly).stem
    model = train(BATCH_DIR / args.batch, load_yaml(args.config), anomaly, args.workers)
    path = MODEL_DIR / f"{args.name}.json"
    model.save(path)
    learned = model.info["learned_thresholds"]
    print(f"{'대상':<14}{'고장':<12}{'기준선':>10}   학습 (실행 수, 10~90%)")
    for t in model.usable():
        row = learned.get(t.name)
        how = f"{row['n']}회, {row['p10']:.3g}~{row['p90']:.3g}" if row else "설정값"
        print(f"{t.name:<14}{t.fault:<12}{t.threshold:>10.4g}   {how}")
    if model.info["skipped_targets"]:
        print(f"이상탐지 모델에 신호가 없어 건너뜀: {', '.join(model.info['skipped_targets'])}")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
