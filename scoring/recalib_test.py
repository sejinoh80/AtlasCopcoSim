"""재보정 시험: uv run python -m scoring.recalib_test --batch pseudo_real --model nbm_v3
v1 대조:       uv run python -m scoring.recalib_test --batch v1 --split test --normal-batch v1_normal --model nbm_v3

개체마다 정상 실행(normal)의 처음 N일로 이상탐지 모델을 재보정하고(pdm.anomaly.model.recalibrate), 같은 개체의 고장 실행과
그 정상 실행에 적용해 채점한다. 방법 none은 공통 모델 그대로다. RUL은 RUL 모델 속 이상탐지 모델을 재보정한 것으로 바꿔 낸다.

- 어느 실행이 정상인지와 개체 번호만 정답(manifest)에서 읽는다. 실물에서 운영자가 정상 기간을 정하는 일에 해당한다.
- 오탐: 정상 실행은 기록 시작 hold_days(기본 14일, 재보정에 쓰는 가장 긴 기간) 뒤부터만 센다. N이 달라도 같은 구간을 센다.
  고장 전부터 계속 켜져 있는 알람은 오탐 "건수"에는 안 잡히므로 "정상 구간 알람 비율"을 함께 본다.
- 잔차 크기: 정상 실행의 hold_days 뒤 구간에서 잰다 (재보정에 쓰지 않은 데이터). 1이면 공통 모델이 학습 때 예상한 크기다.
- --normal-batch: 정상 실행이 든 데이터셋. 생략하면 --batch와 같다. 다르면 --batch의 normal 실행은 쓰지 않는다 (같은 기계의 짧은 기록).

결과: data/detections/<데이터셋>/<모델>_<방법>_<N>d/, data/predictions/<데이터셋>/<RUL 모델>_<방법>_<N>d/ (실행별 파일),
data/scores/<데이터셋>/recalib_<모델>/ (summary.csv, runs.csv, residuals.csv, report.md. --split을 주면 폴더 이름 뒤에 붙는다)
"""

import argparse
import csv
import multiprocessing
import os
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np

from common.config import ROOT
from pdm.anomaly.features import CONDITIONS, evaluate
from pdm.anomaly.model import RECALIBRATIONS, NormalBehaviorModel, design
from pdm.rul.model import RulModel, clock_at, run_clock
from pdm.storage import read_since
from scoring import score_rul
from scoring.alarms import Alarm, write_alarms
from scoring.predictions import Prediction, write_predictions
from scoring.score import BATCH_DIR, DETECTION_DIR, SCORE_DIR, RunScore, _cell, _fmt, score_run, summarize
from scoring.score_rul import PREDICTION_DIR, Rules
from scoring.train_anomaly import MODEL_DIR
from scoring.truth import RunTruth, read_batch

DAYS = (1, 3, 7, 14)
DAY_S = 86400.0
NONE = "none"


def model_file(name: str) -> Path:
    """data/models/ 또는 저장소의 models/에 있는 모델 파일."""
    for d in (MODEL_DIR, ROOT / "models"):
        if (d / f"{name}.json").exists():
            return d / f"{name}.json"
    raise SystemExit(f"모델 {name}.json이 {MODEL_DIR}와 {ROOT / 'models'}에 없습니다")


def label(method: str, days: float) -> str:
    return NONE if method == NONE else f"{method}_{days:g}d"


def combos(methods, days) -> list[tuple[str, float]]:
    return [(NONE, 0)] + [(m, d) for m in methods for d in days]


def _read(db: Path, model: NormalBehaviorModel, until: float | None = None):
    return read_since(db, 0, until, tuple(dict.fromkeys(["ts", "state", *CONDITIONS, *model.columns()])))


def calibrate_unit(args: tuple) -> tuple[int, dict[str, NormalBehaviorModel]]:
    """개체 하나의 정상 실행 → {방법_N일: 재보정한 모델}."""
    base, db, truth, cases = args
    longest = max((d for _, d in cases), default=0)
    win = base.windows(_read(db, base, truth.run_start + longest * DAY_S)) if longest else None
    out = {}
    for method, days in cases:
        if method == NONE:
            out[NONE] = base
            continue
        early = win[win.index <= truth.run_start + days * DAY_S]
        out[label(method, days)] = base.recalibrate(early, method)
    return truth.unit, out


def residual_rms(model: NormalBehaviorModel, win) -> dict[str, float]:
    """대상별 잔차 크기 (σ 대비)."""
    X = design(win)
    return {
        t.name: float(np.sqrt(np.mean((evaluate(win, t.signal).to_numpy() - X @ np.asarray(t.coef)) ** 2))) / t.sigma
        for t in model.usable(win.columns)
    }


def apply_run(args: tuple) -> tuple[str, dict]:
    """실행 하나에 모든 방법을 적용한다. {방법_N일: (알람, RUL 예측, hold 뒤 잔차 크기)}"""
    db, truth, models, rul_path = args
    base = models[NONE]
    df = _read(db, base)
    win = base.windows(df)  # 구간 평균은 예측식과 무관하므로 한 번만 낸다
    start = float(df["ts"].iloc[0])
    rul = RulModel.load(rul_path) if rul_path else None
    if rul:
        clock_ts, clock_h = run_clock(df, rul.cfg["running_states"])
    del df
    out = {}
    for name, model in models.items():
        alarms = [Alarm(a.start, a.end, a.fault) for a in model.alarms(model.score_windows(win))]
        preds = None
        if rul:
            rul.anomaly = model
            preds = [
                Prediction(e.ts, e.rul_h, e.lo_h, e.hi_h, e.fault)
                for e in rul.estimate_windows(win, lambda t: clock_at(t, clock_ts, clock_h), start)
            ]
        held = win[win.index > truth.run_start] if not truth.has_fault else win.iloc[:0]
        out[name] = (alarms, preds, residual_rms(model, held) if len(held) else {})
    return truth.run_id, out


def gather(batch_dir: Path, normal_dir: Path, split: str | None, hold_days: float):
    """(채점할 실행 [(DB, 정답)], 개체별 정상 실행 {개체: (DB, 정답)}). 정상 실행의 정답은 hold_days 뒤부터로 줄인다."""
    runs, normals = [], {}
    for t in read_batch(batch_dir, split):
        if t.has_fault:
            runs.append((batch_dir / "runs" / f"{t.run_id}.sqlite", t))
    units = {t.unit for _, t in runs}
    for t in read_batch(normal_dir, split):
        if t.has_fault or t.unit not in units:
            continue
        if t.unit in normals:
            raise SystemExit(f"개체 {t.unit}의 정상 실행이 둘 이상입니다")
        db = normal_dir / "runs" / f"{t.run_id}.sqlite"
        normals[t.unit] = (db, t)
        held = replace(t, run_start=t.run_start + hold_days * DAY_S)
        if normal_dir != batch_dir:  # 다른 데이터셋의 실행과 이름이 겹치지 않게
            held = replace(held, run_id=f"normal_{t.unit}")
        if held.run_start >= held.run_end:
            raise SystemExit(f"{db.name}: 정상 실행이 {hold_days:g}일보다 길어야 오탐을 셀 구간이 남습니다")
        runs.append((db, held))
    missing = units - set(normals)
    if missing:
        raise SystemExit(f"{normal_dir.name}에 정상 실행이 없는 개체: {sorted(missing)} (--normal-batch 확인)")
    return runs, normals


def _map(pool, fn, jobs):
    return map(fn, jobs) if pool is None else pool.imap_unordered(fn, jobs)


def run(
    batch_dir: Path, normal_dir: Path, base: NormalBehaviorModel, rul_path: Path | None, split: str | None,
    methods, days, hold_days: float, workers: int = 1,
) -> tuple[list[tuple[Path, RunTruth]], dict[str, dict], dict[int, dict[str, NormalBehaviorModel]]]:
    """(채점할 실행, {run_id: {방법_N일: 결과}}, {개체: {방법_N일: 모델}})"""
    if max(days) > hold_days:
        raise SystemExit("재보정 기간이 hold_days보다 길면 재보정에 쓴 구간에서 오탐을 세게 됩니다")
    runs, normals = gather(batch_dir, normal_dir, split, hold_days)
    cases = combos(methods, days)
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        models = dict(_map(pool, calibrate_unit, [(base, db, t, cases) for db, t in normals.values()]))
        # 긴 실행부터 나눠 주어 마지막에 한 프로세스만 남지 않게 한다
        order = sorted(runs, key=lambda r: -r[0].stat().st_size)
        results = dict(_map(pool, apply_run, [(db, t, models[t.unit], rul_path) for db, t in order]))
    finally:
        if pool:
            pool.terminate()
    return runs, results, models


SUMMARY_FIELDS = [
    "split", "method", "days", "units", "fault_runs", "detected", "detection_rate", "lead_h_median", "normal_h",
    "false_alarms", "fa_per_1000h", "normal_alarm_ratio", "fault_accuracy", "residual_max",
    *(f"rul_within_{lam:g}" for lam in Rules.lambdas), "rul_normal_ratio", "rul_late",
]


def summarize_case(
    split: str, case: tuple[str, float], truths: list[RunTruth], results: dict, rules: Rules,
) -> tuple[dict, list[RunScore], dict[str, float]]:
    name = label(*case)
    scores = [score_run(t, results[t.run_id][name][0]) for t in truths]
    s = summarize(scores, split)
    rms = [results[t.run_id][name][2] for t in truths if not t.has_fault]
    targets = list(dict.fromkeys(k for r in rms for k in r))
    resid = {k: median(r[k] for r in rms if k in r) for k in targets}
    row = {"split": split, "method": case[0], "days": case[1], "units": len({t.unit for t in truths})} | {
        k: s[k] for k in SUMMARY_FIELDS if k in s
    } | {"residual_max": max(resid.values(), default=None)}
    if all(results[t.run_id][name][1] is not None for t in truths):
        rul_runs, points = [], []
        for t in truths:
            r, p = score_rul.score_run(t, results[t.run_id][name][1], rules)
            rul_runs.append(r)
            points += p
        for lam in rules.lambdas:
            at = [p for p in points if p.lam == lam]
            row[f"rul_within_{lam:g}"] = score_rul.summarize_points(at, split, lam)["within_rate"]
        row["rul_normal_ratio"] = score_rul.summarize_runs(rul_runs)["normal_estimate_ratio"]
        row["rul_late"] = score_rul._ratio([p.late for p in points])
    return row, scores, resid


def report(rows: list[dict], resid_rows: list[dict], info: dict) -> str:
    lines = [
        f"# 재보정 시험: {info['model']}", "",
        f"- 데이터셋 {info['batch']} (정상 실행 {info['normal_batch']}), RUL 모델 {info['rul'] or '없음'}",
        f"- 개체마다 정상 실행의 처음 N일로 재보정. 오탐은 정상 실행의 {info['hold_days']:g}일 뒤와 고장 실행의 고장 전에서 센다",
        "- 잔차: 정상 실행의 그 뒤 구간에서 잰 대상별 잔차 크기(σ 대비, 개체 중앙값) 중 가장 큰 값",
        "- RUL: λ 0.5/0.7/0.8/0.9에서 허용 범위 안 비율 (예측 없음도 실패)",
    ]
    for split in dict.fromkeys(r["split"] for r in rows):
        lines += [
            "", f"## {split}", "",
            "| 방법 | 탐지율 | 선행 시간 중앙값 | 오탐 (건, /1000 h) | 정상 구간 알람 비율 | 고장 종류 정확도 | 잔차 | RUL | 정상 구간 RUL 추정 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in (r for r in rows if r["split"] == split):
            rul = "/".join(_fmt(r.get(f"rul_within_{lam:g}"), ".0f", 100) for lam in Rules.lambdas)
            lines.append(
                f"| {label(r['method'], r['days'])} | {r['detected']}/{r['fault_runs']} | {_fmt(r['lead_h_median'], '.1f', unit=' h')} "
                f"| {r['false_alarms']} ({_fmt(r['fa_per_1000h'], '.1f')}) | {_fmt(r['normal_alarm_ratio'], '.1%')} "
                f"| {_fmt(r['fault_accuracy'], '.0%')} | {_fmt(r['residual_max'], '.1f')} | {rul} "
                f"| {_fmt(r.get('rul_normal_ratio'), '.1%')} |"
            )
    targets = [k for k in resid_rows[0] if k not in ("split", "method", "days")] if resid_rows else []
    if targets:
        lines += ["", "## 대상별 잔차 크기 (σ 대비, 개체 중앙값)", "",
                  "| 구분 | 방법 | " + " | ".join(targets) + " |", "|---|---|" + "---|" * len(targets)]
        for r in resid_rows:
            lines.append(f"| {r['split']} | {label(r['method'], r['days'])} | "
                         + " | ".join(_fmt(r.get(k), ".2f") for k in targets) + " |")
    return "\n".join(lines) + "\n"


def _write(path: Path, names: list[str], rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows([[_cell(r.get(k)) for k in names] for r in rows])


def evaluate_all(
    out_dir: Path, runs: list[tuple[Path, RunTruth]], results: dict, cases: list[tuple[str, float]], info: dict,
) -> list[dict]:
    """구분 × 방법마다 채점해 표와 보고서를 쓴다."""
    rules = Rules()
    rows, resid_rows, run_rows = [], [], []
    for split in dict.fromkeys(t.split for _, t in runs):
        truths = [t for _, t in runs if t.split == split]
        for case in cases:
            row, scores, resid = summarize_case(split, case, truths, results, rules)
            rows.append(row)
            resid_rows.append({"split": split, "method": case[0], "days": case[1]} | resid)
            run_rows += [{"method": case[0], "days": case[1]} | vars(s) for s in scores]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "summary.csv", SUMMARY_FIELDS, rows)
    _write(out_dir / "residuals.csv", list(resid_rows[0]), resid_rows)
    _write(out_dir / "runs.csv", list(run_rows[0]), run_rows)
    (out_dir / "report.md").write_text(report(rows, resid_rows, info), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="재보정 시험 (가상 실물, v1 대조)")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--normal-batch", help="정상 실행이 든 데이터셋. 생략하면 --batch와 같다")
    parser.add_argument("--split", help="구분 하나만. 생략하면 전부")
    parser.add_argument("--model", default="nbm_v3", help="공통 이상탐지 모델")
    parser.add_argument("--rul-model", default="rul_v4", help="RUL 모델. none이면 RUL을 빼고 시험한다")
    parser.add_argument("--methods", nargs="+", choices=RECALIBRATIONS, default=list(RECALIBRATIONS))
    parser.add_argument("--days", nargs="+", type=float, default=list(DAYS))
    parser.add_argument("--hold-days", type=float, default=max(DAYS), help="정상 실행에서 오탐을 세기 시작하는 날")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if min(args.days) <= 0:
        parser.error("--days는 0보다 커야 합니다")
    batch_dir, normal_dir = BATCH_DIR / args.batch, BATCH_DIR / (args.normal_batch or args.batch)
    base = NormalBehaviorModel.load(model_file(args.model))
    rul_path = None if args.rul_model == NONE else model_file(args.rul_model)
    if rul_path and RulModel.load(rul_path).anomaly.fingerprint() != base.fingerprint():
        raise SystemExit(f"{args.rul_model}은(는) {args.model}로 학습한 RUL 모델이 아닙니다")
    runs, results, _ = run(
        batch_dir, normal_dir, base, rul_path, args.split, args.methods, args.days, args.hold_days, args.workers,
    )
    cases = combos(args.methods, args.days)
    for run_id, by_case in results.items():
        for name, (alarms, preds, _) in by_case.items():
            write_alarms(DETECTION_DIR / args.batch / f"{args.model}_{name}" / f"{run_id}.csv", alarms)
            if preds is not None:
                write_predictions(PREDICTION_DIR / args.batch / f"{args.rul_model}_{name}" / f"{run_id}.csv", preds)
    out_dir = SCORE_DIR / args.batch / f"recalib_{args.model}{'_' + args.split if args.split else ''}"
    info = {
        "model": args.model, "batch": args.batch, "normal_batch": normal_dir.name, "hold_days": args.hold_days,
        "rul": "" if rul_path is None else args.rul_model,
    }
    evaluate_all(out_dir, runs, results, cases, info)
    print((out_dir / "report.md").read_text(encoding="utf-8"))
    print(f"결과: {out_dir}")


if __name__ == "__main__":
    main()
