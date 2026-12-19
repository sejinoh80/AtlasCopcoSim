"""RUL 채점: uv run python -m scoring.score_rul --batch v0 --predictions mean_nbm_v2 [--split test] [--failure severity]

RUL 모델의 예측(data/predictions/<데이터셋>/<모델>/)을 정답(manifest.csv, labels/)과 맞춰 잰다.
결과: data/scores/<데이터셋>/rul_<모델>_<split>/ (summary.csv, points.csv, runs.csv, report.md)

규칙 (모델이 바뀌어도 그대로 둔다)
- 정답 RUL: 시각 t부터 고장 시점(scoring.truth의 t_fail)까지의 달력 시간 [h]. 고장 시점의 정의는 데이터셋에 따라
  limit(열화량 한계 도달, 온도 경고, 알람 정지 중 먼저) 또는 severity(진행률 100% 또는 알람 정지)이고 --failure로 바꾼다.
- 고장 수명: 고장 시작(진행률 0%) ~ 고장 시점. 시점 λ는 그 안의 비율이다 (λ = 0.5면 수명의 절반이 지난 때).
  λ 시점마다 그때 이어지고 있는 예측(흐른 시간만큼 줄인 값)을 정답과 비교한다. 예측이 없으면 "예측 없음"이다.
- 허용 범위: |예측 - 정답| ≤ max(α × 정답, 하한). 하한은 고장 직전에 허용 범위가 0으로 줄어드는 것을 막는다.
- 늦은 예측: 예측 RUL > 정답 RUL. 정비를 놓칠 수 있어 이른 예측보다 위험하다.
- 예측 지평: 허용 범위 안의 예측이 고장 시점까지 끊기지 않고 이어진 시간. 길수록 일찍부터 믿을 만했다.
- 정상 구간 추정 비율: 정상 구간 중 RUL 추정이 켜져 있던 시간의 비율. 정상인 기계에 RUL을 띄우는 모델을 걸러 낸다.
- 고장 시점이 없는 고장 실행(열화가 한계 아래에서 멈췄거나 실행이 먼저 끝남)은 시점별 RUL 지표에서 빼고 따로 잰다.
  틀린 추정: 고장 시작 ~ 실행 끝 중, 이어지고 있는 예측의 고장 예상 시각(예측 시각 + rul_h)이 실행 끝보다 이른 시간.
  그때까지 고장이 나지 않았으므로 틀린 것이 확실하다. 실행 끝 뒤를 가리킨 예측은 맞는지 알 수 없어 세지 않는다.
- 예측 대상: 잔여 수명을 예측하지 않기로 한 고장(config/rul.yaml의 no_estimate)만 있는 실행을 뺀 묶음. 모델마다 같은
  기준으로 '전체'와 나란히 낸다. 뺀 실행도 '전체'와 시나리오별에는 예측 없음(실패)으로 남는다.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from statistics import median

from common.config import ROOT, load_yaml
from scoring.predictions import Prediction, Timeline, read_predictions
from scoring.score import BATCH_DIR, FAILURE_TEXT, SCORE_DIR, _cell, _fmt, out_name
from scoring.truth import RULES, RunTruth, batch_rule, read_batch

PREDICTION_DIR = ROOT / "data" / "predictions"
LAMBDAS = (0.5, 0.7, 0.8, 0.9)
ALPHA = 0.3
FLOOR_H = 1.0
TARGET_GROUP = "예측 대상"


@dataclass
class Rules:
    alpha: float = ALPHA
    floor_h: float = FLOOR_H
    lambdas: tuple[float, ...] = LAMBDAS
    no_estimate: frozenset[str] = field(default_factory=frozenset)  # 잔여 수명을 예측하지 않기로 한 고장

    def ok(self, pred: Prediction | None, true_h: float) -> bool:
        return pred is not None and abs(pred.rul_h - true_h) <= max(self.alpha * true_h, self.floor_h)


@dataclass
class PointScore:
    """실행 하나의 λ 시점 하나."""

    run_id: str
    scenario: str
    lam: float
    ts: float
    true_h: float
    rul_h: float | None = None  # 예측 없음이면 None
    lo_h: float | None = None
    hi_h: float | None = None
    err_h: float | None = None  # 예측 - 정답
    within: bool = False  # 허용 범위 안 (예측 없음은 False)
    late: bool | None = None  # 예측 > 정답
    in_interval: bool | None = None  # 구간을 냈을 때만
    fault: str = ""
    fault_correct: bool | None = None  # 고장 종류를 적었을 때만


@dataclass
class RunScore:
    run_id: str
    split: str
    unit: int
    scenario: str
    fail_reason: str
    normal_h: float
    normal_estimate_h: float  # 정상 구간 중 추정이 켜져 있던 시간
    life_h: float | None = None  # 고장 수명 (고장 시점이 있을 때만)
    first_lambda: float | None = None  # 고장 구간에서 처음 추정이 켜진 시점 λ
    horizon_h: float | None = None  # 예측 지평
    # 고장 시점 없이 끝난 고장 실행만: 고장 시작 ~ 실행 끝, 그중 추정이 켜진 시간, 틀린 것이 확실한 추정 시간
    nofail_h: float | None = None
    nofail_estimate_h: float | None = None
    nofail_wrong_h: float | None = None
    skipped: bool = False  # 예측하지 않기로 한 고장만 있는 실행


def true_rul(truth: RunTruth, t: float) -> float:
    return (truth.t_fail - t) / 3600


def score_points(truth: RunTruth, timeline: Timeline, rules: Rules) -> list[PointScore]:
    life = truth.t_fail - truth.t_start
    out = []
    for lam in rules.lambdas:
        t = truth.t_start + lam * life
        true_h = true_rul(truth, t)
        s = PointScore(truth.run_id, truth.scenario, lam, t, true_h)
        p = timeline.at(t)
        if p is not None:
            s.rul_h, s.lo_h, s.hi_h, s.fault = p.rul_h, p.lo_h, p.hi_h, p.fault
            s.err_h = p.rul_h - true_h
            s.within = rules.ok(p, true_h)
            s.late = p.rul_h > true_h
            if p.lo_h is not None and p.hi_h is not None:
                s.in_interval = p.lo_h <= true_h <= p.hi_h
            if p.fault:
                s.fault_correct = p.fault in truth.faults
        out.append(s)
    return out


def horizon(truth: RunTruth, timeline: Timeline, rules: Rules) -> float:
    """예측 지평 [h]. 고장 구간을 예측이 바뀌는 시각으로 나누고, 마지막으로 허용 범위를 벗어난 구간 다음부터 센다.

    한 구간 안에서 오차는 일정하고 허용 범위는 줄기만 하므로, 구간의 처음과 끝에서만 보면 된다.
    """
    cuts = [truth.t_start] + [p.ts for p in timeline.preds if truth.t_start < p.ts < truth.t_fail]
    good_from = truth.t_fail  # 끝까지 허용 범위를 지킨 구간의 시작
    for start, end in reversed(list(zip(cuts, cuts[1:] + [truth.t_fail]))):
        p = timeline.at(start)
        at_end = p.aged(end) if p is not None else None
        if not (rules.ok(p, true_rul(truth, start)) and rules.ok(at_end, true_rul(truth, end))):
            break
        good_from = start
    return (truth.t_fail - good_from) / 3600


def wrong_h(timeline: Timeline, start: float, end: float) -> float:
    """start ~ end 중 고장 예상 시각이 end보다 이른 예측이 이어진 시간 [h]. end까지 고장이 없었을 때 쓴다.

    예측 하나가 이어지는 동안 고장 예상 시각은 그대로다 (0에 닿은 뒤에는 '지금'이라 역시 end보다 이르다).
    """
    cuts = [start] + [p.ts for p in timeline.preds if start < p.ts < end] + [end]
    total = 0.0
    for a, b in zip(cuts, cuts[1:]):
        p = timeline.at(a)
        if p is not None and a + p.rul_h * 3600 < end:
            total += b - a
    return total / 3600


def score_run(truth: RunTruth, preds: list[Prediction], rules: Rules) -> tuple[RunScore, list[PointScore]]:
    timeline = Timeline(preds)
    run = RunScore(
        truth.run_id, truth.split, truth.unit, truth.scenario, truth.fail_reason,
        normal_h=(truth.normal_end - truth.run_start) / 3600,
        normal_estimate_h=timeline.active_h(truth.run_start, truth.normal_end),
        skipped=bool(truth.faults) and truth.faults <= rules.no_estimate,
    )
    if truth.t_start is None:
        return run, []
    if truth.t_fail is None:
        run.nofail_h = (truth.run_end - truth.t_start) / 3600
        run.nofail_estimate_h = timeline.active_h(truth.t_start, truth.run_end)
        run.nofail_wrong_h = wrong_h(timeline, truth.t_start, truth.run_end)
        return run, []
    life = truth.t_fail - truth.t_start
    run.life_h = life / 3600
    # 고장 구간에서 처음 추정이 켜진 때: 고장 전부터 켜져 있었으면 0
    starts = [truth.t_start] + [p.ts for p in preds if truth.t_start < p.ts < truth.t_fail and p.rul_h is not None]
    first = next((t for t in starts if timeline.at(t) is not None), None)
    run.first_lambda = None if first is None else (first - truth.t_start) / life
    run.horizon_h = horizon(truth, timeline, rules)
    return run, score_points(truth, timeline, rules)


SUMMARY_FIELDS = [
    "group", "lam", "runs", "estimated", "coverage", "within_rate", "mae_h", "rel_err_median",
    "bias_h_median", "late_rate", "interval_rate", "fault_accuracy",
]


def _ratio(flags: list) -> float | None:
    flags = [f for f in flags if f is not None]
    return sum(flags) / len(flags) if flags else None


def summarize_points(points: list[PointScore], group: str, lam: float) -> dict:
    est = [p for p in points if p.rul_h is not None]

    def med(values):
        return median(values) if values else None

    return {
        "group": group,
        "lam": lam,
        "runs": len(points),
        "estimated": len(est),
        "coverage": len(est) / len(points) if points else None,
        "within_rate": sum(p.within for p in points) / len(points) if points else None,  # 예측 없음은 실패
        "mae_h": sum(abs(p.err_h) for p in est) / len(est) if est else None,
        "rel_err_median": med([abs(p.err_h) / p.true_h for p in est if p.true_h > 0]),
        "bias_h_median": med([p.err_h for p in est]),
        "late_rate": _ratio([p.late for p in est]),
        "interval_rate": _ratio([p.in_interval for p in est]),
        "fault_accuracy": _ratio([p.fault_correct for p in est]),
    }


def summarize_runs(runs: list[RunScore]) -> dict:
    scored = [r for r in runs if r.life_h is not None]
    first = [r.first_lambda for r in scored if r.first_lambda is not None]
    normal_h = sum(r.normal_h for r in runs)
    nofail = [r for r in runs if r.nofail_h is not None]
    nofail_h = sum(r.nofail_h for r in nofail)
    return {
        "runs": len(runs),
        "scored": len(scored),
        "no_fail": sum(r.scenario != "normal" and r.life_h is None for r in runs),
        "never": sum(r.first_lambda is None for r in scored),
        "first_lambda_median": median(first) if first else None,
        "horizon_h_median": median([r.horizon_h for r in scored]) if scored else None,
        "horizon_ratio_median": median([r.horizon_h / r.life_h for r in scored]) if scored else None,
        "normal_h": normal_h,
        "normal_estimate_ratio": sum(r.normal_estimate_h for r in runs) / normal_h if normal_h else None,
        "nofail_h": nofail_h,
        "nofail_estimate_ratio": sum(r.nofail_estimate_h for r in nofail) / nofail_h if nofail_h else None,
        "nofail_wrong_ratio": sum(r.nofail_wrong_h for r in nofail) / nofail_h if nofail_h else None,
    }


def score_batch(truths: list[RunTruth], pred_dir: Path, rules: Rules) -> tuple[list[RunScore], list[PointScore]]:
    missing = [t.run_id for t in truths if not (pred_dir / f"{t.run_id}.csv").exists()]
    if missing:
        raise SystemExit(f"{pred_dir}에 예측 파일이 없는 실행 {len(missing)}개: {', '.join(missing[:5])} ...")
    runs, points = [], []
    for t in truths:
        run, pts = score_run(t, read_predictions(pred_dir / f"{t.run_id}.csv"), rules)
        runs.append(run)
        points += pts
    return runs, points


def summarize(runs: list[RunScore], points: list[PointScore], rules: Rules) -> tuple[list[dict], dict[str, dict]]:
    """(시나리오·λ별 요약, 시나리오별 실행 요약). 마지막 묶음은 '전체'다.

    예측하지 않기로 한 고장의 실행이 섞여 있으면 그것을 뺀 '예측 대상' 묶음을 '전체' 앞에 더한다.
    """
    members = {g: [r for r in runs if r.scenario == g] for g in dict.fromkeys(r.scenario for r in runs)}
    if any(r.skipped for r in runs):
        members[TARGET_GROUP] = [r for r in runs if not r.skipped]
    members["전체"] = runs
    point_rows, run_rows = [], {}
    for g, g_runs in members.items():
        ids = {r.run_id for r in g_runs}
        g_points = [p for p in points if p.run_id in ids]
        run_rows[g] = summarize_runs(g_runs)
        if g_points:
            point_rows += [summarize_points([p for p in g_points if p.lam == lam], g, lam) for lam in rules.lambdas]
    return point_rows, run_rows


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([[_cell(v) for v in row] for row in rows])


def write_results(out_dir: Path, runs: list[RunScore], points: list[PointScore], rules: Rules, info: dict) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    point_rows, run_rows = summarize(runs, points, rules)
    _write_csv(out_dir / "runs.csv", [f.name for f in fields(RunScore)], [list(asdict(r).values()) for r in runs])
    _write_csv(out_dir / "points.csv", [f.name for f in fields(PointScore)], [list(asdict(p).values()) for p in points])
    _write_csv(out_dir / "summary.csv", SUMMARY_FIELDS, [[row[k] for k in SUMMARY_FIELDS] for row in point_rows])
    text = report(runs, point_rows, run_rows, rules, info)
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    return text


def report(runs: list[RunScore], point_rows: list[dict], run_rows: dict[str, dict], rules: Rules, info: dict) -> str:
    total = run_rows["전체"]
    lines = [
        f"# RUL 채점 결과: {info['model']}",
        "",
        f"- 데이터셋 {info['batch']}, 구분 {info['split']}, 실행 {total['runs']}회 "
        f"(채점한 고장 실행 {total['scored']}회, 고장 시점 없이 끝난 고장 실행 {total['no_fail']}회)",
        f"- 정답 RUL: {FAILURE_TEXT[info['failure']]}까지",
        f"- 허용 범위: |예측 - 정답| ≤ max({rules.alpha:g} × 정답 RUL, {rules.floor_h:g} h)",
        "- λ: 고장 수명(고장 시작 ~ 고장 시점) 중 지난 비율. 그 시점에 이어지고 있는 예측을 본다",
        "- 허용 범위 안: 예측 없음도 실패로 센다. 늦은 예측: 예측 RUL이 정답보다 긺 (정비를 놓칠 위험)",
    ]
    if TARGET_GROUP in run_rows:
        lines.append(f"- {TARGET_GROUP}: 잔여 수명을 예측하지 않기로 한 고장({', '.join(sorted(rules.no_estimate))})의 실행을 뺀 묶음")
    for g in [g for g in (TARGET_GROUP, "전체") if g in run_rows]:
        lines += [
            "",
            f"## 시점별 ({g})",
            "",
            "| λ | 예측 있음 | 허용 범위 안 | 평균 절대 오차 | 상대 오차 중앙값 | 오차 중앙값 | 늦은 예측 | 구간 적중 | 고장 종류 정확도 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in (r for r in point_rows if r["group"] == g):
            lines.append(
                f"| {r['lam']:g} | {r['estimated']}/{r['runs']} | {_fmt(r['within_rate'], '.0%')} "
                f"| {_fmt(r['mae_h'], '.1f', unit=' h')} | {_fmt(r['rel_err_median'], '.0%')} "
                f"| {_fmt(r['bias_h_median'], '+.1f', unit=' h')} | {_fmt(r['late_rate'], '.0%')} "
                f"| {_fmt(r['interval_rate'], '.0%')} | {_fmt(r['fault_accuracy'], '.0%')} |"
            )
    lam_head = "/".join(f"{lam:g}" for lam in rules.lambdas)
    lines += [
        "",
        "## 시나리오별",
        "",
        f"| 시나리오 | 채점한 실행 | 허용 범위 안 (λ {lam_head}) | 첫 추정 λ 중앙값 | 추정 없음 | 예측 지평 중앙값 (수명 대비) | 정상 구간 추정 비율 |",
        "|---|---|---|---|---|---|---|",
    ]
    for g, rr in run_rows.items():
        within = [r["within_rate"] for r in point_rows if r["group"] == g]
        within_txt = "/".join(_fmt(w, ".0%") for w in within) if within else "-"
        hz = "-" if rr["horizon_h_median"] is None else f"{rr['horizon_h_median']:.1f} h ({rr['horizon_ratio_median']:.0%})"
        lines.append(
            f"| {g} | {rr['scored']} | {within_txt} | {_fmt(rr['first_lambda_median'], '.2f')} | {rr['never']} "
            f"| {hz} | {_fmt(rr['normal_estimate_ratio'], '.1%')} |"
        )
    nofail = {g: rr for g, rr in run_rows.items() if rr["no_fail"]}
    if nofail:
        lines += [
            "",
            "## 고장 시점 없이 끝난 고장 실행",
            "",
            "열화가 한계 아래에서 멈췄거나 실행이 먼저 끝난 실행. 틀린 추정: 실행 끝 전에 고장 난다고 했는데 나지 않은 예측",
            "",
            "| 시나리오 | 실행 | 고장 시작 뒤 시간 | 추정이 켜진 비율 | 틀린 추정 비율 |",
            "|---|---|---|---|---|",
        ]
        for g, rr in nofail.items():
            lines.append(
                f"| {g} | {rr['no_fail']} | {rr['nofail_h']:.0f} h | {_fmt(rr['nofail_estimate_ratio'], '.0%')} "
                f"| {_fmt(rr['nofail_wrong_ratio'], '.0%')} |"
            )
    never = [r for r in runs if r.life_h is not None and r.first_lambda is None]
    if never:
        lines += ["", "## 고장 시점까지 추정이 없던 실행", ""]
        lines += [f"- {r.run_id}: 개체 {r.unit}, {r.scenario}" for r in never]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="RUL 채점 (시점별 오차, 예측 지평, 정상 구간 추정)")
    parser.add_argument("--batch", required=True, help="데이터셋 이름 (data/batches/<이름>)")
    parser.add_argument("--predictions", required=True, help="모델 이름 (data/predictions/<데이터셋>/<모델>)")
    parser.add_argument("--split", default="test", help="채점할 구분: test(기본), train, all")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="허용 범위: 정답 RUL 대비 비율")
    parser.add_argument("--floor-h", type=float, default=FLOOR_H, help="허용 범위의 하한 [h]")
    parser.add_argument("--failure", choices=RULES, help="고장 시점 정의 (scoring.truth). 생략하면 데이터셋의 기본")
    parser.add_argument("--skip-normal", action="store_true",
                        help="고장 없는 실행을 빼고 채점 (재보정 시험의 예측처럼 정상 실행이 없을 때). 결과 폴더에 _faults를 붙인다")
    args = parser.parse_args()
    if args.alpha <= 0 or args.floor_h < 0:
        parser.error("--alpha는 0보다 크고 --floor-h는 0 이상이어야 합니다")
    batch_dir = BATCH_DIR / args.batch
    failure = args.failure or batch_rule(batch_dir)
    truths = read_batch(batch_dir, None if args.split == "all" else args.split, failure)
    if args.skip_normal:
        truths = [t for t in truths if t.has_fault]
    if not truths:
        raise SystemExit(f"{args.batch}에 구분이 {args.split}인 끝난 실행이 없습니다")
    rules = Rules(args.alpha, args.floor_h, no_estimate=frozenset(load_yaml("rul.yaml").get("no_estimate", [])))
    runs, points = score_batch(truths, PREDICTION_DIR / args.batch / args.predictions, rules)
    name = f"rul_{args.predictions}_{args.split}" + ("_faults" if args.skip_normal else "")
    out_dir = SCORE_DIR / args.batch / out_name(name, failure, batch_dir)
    split = args.split + (" (고장 없는 실행 제외)" if args.skip_normal else "")
    info = {"model": args.predictions, "batch": args.batch, "split": split, "failure": failure}
    print(write_results(out_dir, runs, points, rules, info))
    print(f"결과: {out_dir}")


if __name__ == "__main__":
    main()
