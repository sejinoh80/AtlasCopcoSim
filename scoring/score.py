"""채점: uv run python -m scoring.score --batch v1 --detections controller [--split test] [--failure severity]

탐지 모델의 알람(data/detections/<데이터셋>/<모델>/)을 정답(manifest.csv, labels/)과 맞춰
조기 탐지와 오탐을 잰다. 결과: data/scores/<데이터셋>/<모델>_<split>/ (summary.csv, runs.csv, report.md)

규칙 (모델이 바뀌어도 그대로 둔다)
- 탐지: 고장 시작 ~ 고장 시점 사이에 "시작한" 첫 알람. 고장 전부터 켜져 있던 알람은 오탐이고 탐지가 아니다.
  고장 시점 이후에 처음 켜졌으면 놓친 것이다.
- 오탐: 정상 구간에서 시작한 알람. 간격이 merge_min분 미만인 알람은 한 건으로 묶어 센다.
- 고장 시점 이후의 알람은 정탐에도 오탐에도 세지 않는다.
- 고장 시점의 정의는 scoring.truth (기본은 데이터셋에 따라 limit 또는 severity, --failure로 바꾼다).
"""

import argparse
import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import median

from common.config import ROOT
from scoring.alarms import Alarm, merge, read_alarms
from scoring.truth import RULES, RunTruth, batch_rule, read_batch

BATCH_DIR = ROOT / "data" / "batches"
DETECTION_DIR = ROOT / "data" / "detections"
SCORE_DIR = ROOT / "data" / "scores"
MERGE_MIN = 10
FAILURE_TEXT = {  # 보고서에 적는 고장 시점 정의
    "limit": "고장 시점(열화량 한계 도달, 온도 경고, 알람 정지 중 먼저)",
    "severity": "고장 시점(진행률 100% 또는 알람 정지)",
}


@dataclass
class RunScore:
    run_id: str
    split: str
    unit: int
    scenario: str
    normal_h: float  # 정상 구간 길이
    false_alarms: int  # 정상 구간에서 시작한 알람 (묶은 뒤)
    normal_alarm_h: float  # 정상 구간 중 알람이 켜져 있던 시간
    fail_reason: str  # severity, trip, "" (고장 없음 또는 고장 시점 전에 끝남)
    detected: bool | None = None  # 고장이 없는 실행은 None
    detect_ts: float | None = None
    delay_h: float | None = None  # 고장 시작 → 탐지
    lead_h: float | None = None  # 탐지 → 고장 시점 (선행 시간)
    severity: float | None = None  # 탐지 시 진행률
    predicted_fault: str = ""
    fault_correct: bool | None = None  # 모델이 고장 종류를 적었을 때만


def _overlap(a: Alarm, start: float, end: float) -> float:
    return max(0.0, min(a.end, end) - max(a.start, start))


def score_run(truth: RunTruth, alarms: list[Alarm], merge_s: float = MERGE_MIN * 60) -> RunScore:
    normal_start, normal_end = truth.run_start, truth.normal_end
    merged = merge(alarms, merge_s)
    score = RunScore(
        truth.run_id, truth.split, truth.unit, truth.scenario,
        normal_h=(normal_end - normal_start) / 3600,
        false_alarms=sum(normal_start <= a.start < normal_end for a in merged),
        normal_alarm_h=sum(_overlap(a, normal_start, normal_end) for a in merged) / 3600,
        fail_reason=truth.fail_reason,
    )
    if not truth.has_fault:
        return score
    # 탐지는 묶기 전 알람으로 본다. 고장 직전의 오탐과 묶여 탐지가 사라지지 않게
    hits = [a for a in alarms if truth.t_start <= a.start < truth.window_end]
    score.detected = bool(hits)
    if hits:
        first = min(hits, key=lambda a: a.start)
        score.detect_ts = first.start
        score.delay_h = (first.start - truth.t_start) / 3600
        if truth.t_fail is not None:
            score.lead_h = (truth.t_fail - first.start) / 3600
        score.severity = truth.severity(first.start)
        score.predicted_fault = first.fault
        if first.fault:
            score.fault_correct = first.fault in truth.faults
    return score


SUMMARY_FIELDS = [
    "group", "runs", "fault_runs", "detected", "detection_rate", "lead_h_median", "lead_h_min",
    "delay_h_median", "severity_median", "normal_h", "false_alarms", "fa_per_1000h",
    "normal_alarm_ratio", "fault_accuracy",
]


def summarize(scores: list[RunScore], group: str) -> dict:
    fault_runs = [s for s in scores if s.detected is not None]
    hits = [s for s in fault_runs if s.detected]
    leads = [s.lead_h for s in hits if s.lead_h is not None]
    named = [s for s in hits if s.fault_correct is not None]
    normal_h = sum(s.normal_h for s in scores)
    false_alarms = sum(s.false_alarms for s in scores)

    def med(values):
        return median(values) if values else None

    return {
        "group": group,
        "runs": len(scores),
        "fault_runs": len(fault_runs),
        "detected": len(hits),
        "detection_rate": len(hits) / len(fault_runs) if fault_runs else None,
        "lead_h_median": med(leads),
        "lead_h_min": min(leads) if leads else None,
        "delay_h_median": med([s.delay_h for s in hits]),
        "severity_median": med([s.severity for s in hits]),
        "normal_h": normal_h,
        "false_alarms": false_alarms,
        "fa_per_1000h": false_alarms / normal_h * 1000 if normal_h else None,
        "normal_alarm_ratio": sum(s.normal_alarm_h for s in scores) / normal_h if normal_h else None,
        "fault_accuracy": sum(s.fault_correct for s in named) / len(named) if named else None,
    }


def score_batch(truths: list[RunTruth], detection_dir: Path, merge_s: float) -> tuple[list[RunScore], list[dict]]:
    missing = [t.run_id for t in truths if not (detection_dir / f"{t.run_id}.csv").exists()]
    if missing:
        raise SystemExit(f"{detection_dir}에 알람 파일이 없는 실행 {len(missing)}개: {', '.join(missing[:5])} ...")
    scores = [score_run(t, read_alarms(detection_dir / f"{t.run_id}.csv"), merge_s) for t in truths]
    scenarios = list(dict.fromkeys(s.scenario for s in scores))
    summary = [summarize([s for s in scores if s.scenario == sc], sc) for sc in scenarios]
    summary.append(summarize(scores, "전체"))
    return scores, summary


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.4g}" if not math.isinf(value) else "inf"
    return str(value)


def write_results(out_dir: Path, scores: list[RunScore], summary: list[dict], info: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "runs.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([fl.name for fl in fields(RunScore)])
        for s in scores:
            writer.writerow([_cell(v) for v in asdict(s).values()])
    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SUMMARY_FIELDS)
        for row in summary:
            writer.writerow([_cell(row[k]) for k in SUMMARY_FIELDS])
    (out_dir / "report.md").write_text(report(scores, summary, info), encoding="utf-8")


def out_name(name: str, failure: str, batch_dir: Path) -> str:
    """결과 폴더 이름. 데이터셋의 기본이 아닌 고장 시점 정의로 채점하면 뒤에 정의 이름을 붙인다."""
    return name if failure == batch_rule(batch_dir) else f"{name}_{failure}"


def _fmt(value, spec: str, scale: float = 1, unit: str = "") -> str:
    return "-" if value is None else format(value * scale, spec) + unit


def report(scores: list[RunScore], summary: list[dict], info: dict) -> str:
    lines = [
        f"# 채점 결과: {info['model']}",
        "",
        f"- 데이터셋 {info['batch']}, 구분 {info['split']}, 실행 {len(scores)}회, 알람 묶기 {info['merge_min']:g}분",
        f"- 탐지율: 고장 시작 ~ {FAILURE_TEXT[info['failure']]} 사이에 시작한 알람이 있는 비율",
        "- 선행 시간: 탐지부터 고장 시점까지. 진행률: 탐지할 때의 고장 진행률",
        "- 오탐: 정상 구간에서 시작한 알람, 정상 1,000시간당 건수",
        "",
        "| 시나리오 | 실행 | 탐지율 | 선행 시간 중앙값 (최소) | 탐지 시 진행률 | 고장 시작→탐지 | 오탐 /1000 h | 정상 구간 알람 비율 | 고장 종류 정확도 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        rate = "-" if r["detection_rate"] is None else f"{r['detected']}/{r['fault_runs']} ({r['detection_rate']:.0%})"
        lead = "-" if r["lead_h_median"] is None else f"{r['lead_h_median']:.1f} h ({r['lead_h_min']:.1f})"
        lines.append(
            f"| {r['group']} | {r['runs']} | {rate} | {lead} | {_fmt(r['severity_median'], '.0f', 100, '%')} "
            f"| {_fmt(r['delay_h_median'], '.1f', unit=' h')} | {_fmt(r['fa_per_1000h'], '.1f')} "
            f"| {_fmt(r['normal_alarm_ratio'], '.1%')} | {_fmt(r['fault_accuracy'], '.0%')} |"
        )
    missed = [s for s in scores if s.detected is False]
    if missed:
        lines += ["", "## 놓친 실행", ""]
        lines += [f"- {s.run_id}: 개체 {s.unit}, {s.scenario}" for s in missed]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="이상탐지 채점 (조기 탐지 시간, 오탐률)")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--detections", required=True, help="모델 이름 (data/detections/<데이터셋>/<모델>)")
    parser.add_argument("--split", default="test", help="채점할 구분: test(기본), train, all")
    parser.add_argument("--merge-min", type=float, default=MERGE_MIN, help="이보다 가까운 알람은 한 건으로 [분]")
    parser.add_argument("--failure", choices=RULES, help="고장 시점 정의 (scoring.truth). 생략하면 데이터셋의 기본")
    args = parser.parse_args()
    if args.merge_min < 0:
        parser.error("--merge-min은 0 이상이어야 합니다")
    batch_dir = BATCH_DIR / args.batch
    failure = args.failure or batch_rule(batch_dir)
    truths = read_batch(batch_dir, None if args.split == "all" else args.split, failure)
    if not truths:
        raise SystemExit(f"{args.batch}에 구분이 {args.split}인 끝난 실행이 없습니다")
    scores, summary = score_batch(truths, DETECTION_DIR / args.batch / args.detections, args.merge_min * 60)
    out_dir = SCORE_DIR / args.batch / out_name(f"{args.detections}_{args.split}", failure, batch_dir)
    info = {
        "model": args.detections, "batch": args.batch, "split": args.split, "merge_min": args.merge_min,
        "failure": failure,
    }
    write_results(out_dir, scores, summary, info)
    print(report(scores, summary, info))
    print(f"결과: {out_dir}")


if __name__ == "__main__":
    main()
