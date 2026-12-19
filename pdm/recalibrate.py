"""재보정: uv run python -m pdm.recalibrate --database data/ga.sqlite --start "2027-03-02 08:00" --days 7 --name nbm_ga1

공통 이상탐지 모델을 기계 한 대의 정상 데이터 며칠로 그 기계에 맞춰 data/models/<이름>.json을 만든다 (실물 연결 절차).
만든 모델은 config/pdm.yaml의 anomaly_model에 적는다. RUL 모델은 그대로 둔다 (탐지기가 재보정한 모델로 바꿔 끼운다).

- 정상 기간은 이 프로그램이 알 수 없으므로 운영자가 정한다. 예: 정비 직후, 점검에서 이상이 없던 기간.
- 기간은 --start/--end(실제 시각) 또는 --start/--days로 준다. --start를 생략하면 기록 처음부터,
  --end와 --days를 모두 생략하면 기록 끝까지다. --days는 컴프레서 기준 일수다 (시간 배속 기록이면 배속으로 나눈다).
- 권장: linear로 주말을 낀 7일. 며칠 안 되는 저부하 기록에 refit을 쓰면 본 적 없는 회전수에서 예측이 크게 어긋난다
  (docs/anomaly.md "가상 실물 재보정").
- 공통 모델로 본 잔차(치우침)가 기준값보다 큰 대상은 따로 알려 준다. 기종 차이일 수도 있지만 이미 고장일 수도 있다.
  고장 난 상태로 재보정하면 그 고장을 정상으로 배워 놓치므로, 실물을 점검한 뒤에 쓴다.
"""

import argparse
from datetime import datetime
from pathlib import Path

from common.config import ROOT, load_yaml
from pdm.anomaly.features import CONDITIONS
from pdm.anomaly.model import RECALIBRATIONS, NormalBehaviorModel
from pdm.storage import read_first_ts, read_since, read_time_scale

MODEL_DIR = ROOT / "data" / "models"
DAY_S = 86400.0
RECOMMENDED_DAYS = 7  # 평일과 주말의 운전점이 모두 들어가는 기간


def period(first_ts: float, scale: float, start: float | None, end: float | None, days: float | None):
    """(시작, 끝) 실제 시각. 끝이 None이면 기록 끝까지."""
    if end is not None and days is not None:
        raise ValueError("--end와 --days는 함께 쓰지 않는다")
    since = first_ts if start is None else start
    until = since + days * DAY_S / scale if days is not None else end
    if until is not None and until <= since:
        raise ValueError("끝이 시작보다 늦어야 함")
    return since, until


def recalibrate_db(
    base: NormalBehaviorModel, path: Path, method: str, scale: float = 1.0,
    start: float | None = None, end: float | None = None, days: float | None = None,
) -> NormalBehaviorModel:
    """측정 DB의 정상 기간으로 재보정한 모델. 시각은 탐지기와 같이 컴프레서 기준(ts × 배속)으로 바꿔 넣는다."""
    first = read_first_ts(path)
    if first is None:
        raise ValueError(f"{path}: 측정값이 없습니다")
    since, until = period(first, scale, start, end, days)
    df = read_since(path, since, until)
    df = df[[c for c in dict.fromkeys(["ts", "state", *CONDITIONS, *base.columns()]) if c in df.columns]]
    df["ts"] = df["ts"] * scale
    return base.recalibrate(base.windows(df), method)


def suspects(base: NormalBehaviorModel, model: NormalBehaviorModel) -> list[str]:
    """공통 모델로 보면 재보정 기간의 평균 잔차가 고장 방향으로 기준값을 넘던 대상."""
    done = model.info["recalibration"]["targets"]
    return [t.name for t in base.targets if t.name in done and t.direction * done[t.name]["bias"] >= t.threshold]


def _time(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def main() -> None:
    cfg = load_yaml("pdm.yaml")
    parser = argparse.ArgumentParser(description="이상탐지 모델을 기계 한 대의 정상 데이터로 재보정")
    parser.add_argument("--database", help="측정 DB. 생략하면 config/pdm.yaml의 database")
    parser.add_argument("--base", help="기준(공통) 모델 파일. 생략하면 config/pdm.yaml의 anomaly_model")
    parser.add_argument("--name", required=True, help="만들 모델 이름 → data/models/<이름>.json")
    parser.add_argument("--method", choices=RECALIBRATIONS, default="linear", help="재보정 방법 (기본 linear)")
    parser.add_argument("--start", type=_time, help='정상 기간의 시작 (예: "2027-03-02 08:00")')
    parser.add_argument("--end", type=_time, help="정상 기간의 끝")
    parser.add_argument("--days", type=float, help="정상 기간의 길이 [일, 컴프레서 기준]. --end 대신 쓴다")
    parser.add_argument("--time-scale", type=float, help="시간 배속. 생략하면 DB에 기록된 값, 없으면 1")
    args = parser.parse_args()
    path = ROOT / (args.database or cfg["database"])
    base_path = ROOT / (args.base or cfg["anomaly_model"])
    out = MODEL_DIR / f"{args.name}.json"
    for p, what in ((path, "DB가"), (base_path, "모델 파일이")):
        if not p.exists():
            raise SystemExit(f"{what} 없습니다: {p}")
    if out.exists():
        raise SystemExit(f"{out}이 이미 있습니다. 다른 --name을 쓰세요")
    base = NormalBehaviorModel.load(base_path)
    scale = args.time_scale or read_time_scale(path) or 1.0
    try:
        model = recalibrate_db(base, path, args.method, scale, args.start, args.end, args.days)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    r = model.info["recalibration"]
    r["base_model"] = base_path.stem
    r["database"] = path.name
    model.save(out)

    def when(ts: float) -> str:
        return f"{datetime.fromtimestamp(ts / scale):%Y-%m-%d %H:%M}"

    print(f"재보정 ({args.method}): {when(r['start_ts'])} ~ {when(r['end_ts'])}, {r['windows']}구간, "
          f"회전수 {r['speed_rpm'][0]}~{r['speed_rpm'][1]} rpm")
    print(f"{'대상':<14}{'치우침(σ)':>12}{'잔차 전(σ)':>12}{'잔차 후(σ)':>12}")
    for name, v in r["targets"].items():
        print(f"{name:<14}{v['bias']:>12.2f}{v['rms_before']:>12.2f}{v['rms_after']:>12.2f}")
    if r["end_ts"] - r["start_ts"] < (RECOMMENDED_DAYS - 0.5) * DAY_S:
        print(f"주의: {RECOMMENDED_DAYS}일보다 짧은 기록입니다. 평일과 주말이 모두 들어가야 다른 회전수에서도 맞습니다")
    bad = suspects(base, model)
    if bad:
        print(f"주의: 공통 모델로 보면 이 기간에 이미 이상으로 보이던 대상: {', '.join(bad)}. 실물을 점검해 정상인지 확인하세요")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
