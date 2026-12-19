"""진단: 탐지기의 판정 결과. 고장별 상태, 잔여 수명(RUL)과 건강 지표 추세, 점수 추세, 근거, 알람 이력."""

from datetime import datetime
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pdm.diagnosis import (
    FAULTS, LEVELS, RANK, FaultStatus, HealthTarget, RulStatus, compressor_hours, fault_status, health_targets,
    hours_text, no_estimate, rul_status, rul_text,
)
from pdm.ui import BLUE, MUTED, ORANGE, RED, Data, badge, finish, local_time

RANGES = {"24시간": 86400, "7일": 7 * 86400, "전체": None}  # 컴프레서 기준
MAX_POINTS = 2000
COLORS = ["#2f9bea", "#5bd98a", "#f2b632", "#c38cf5", "#f08c2e", "#4fd1c5"]


def _card(f: FaultStatus, now: float, data: Data, rul: RulStatus | None) -> None:
    text, style = LEVELS[f.level]
    t = f.main
    if t is None:
        sub = "이 고장을 판정할 신호가 없습니다."
    elif t.score is None:
        sub = "부하 운전 20분 뒤 첫 판정"
    else:
        sub = f"{t.label} {t.diff}"
        if t.alarm_start is not None:
            sub += f" · {compressor_hours(data.anomaly, t.alarm_start, now):,.1f}시간째"
    if left := rul_text(data.anomaly, f, rul):
        sub += f" · {left}"
    score = 0.0 if t is None or t.score is None else max(t.score, 0.0)
    bar = "bad" if f.level == "alarm" else ("warn" if f.level == "watch" else "")
    with st.container(key=f"card_diag_{f.fault}"):
        st.html(
            f'<div class="ov-title">{escape(f.name)} {badge(text, style)}</div>'
            f'<div class="ov-sub ov-fault-sign">{escape(sub)}</div>'
            f'<div class="ov-bar ov-bar-full ov-bar-{bar}"><i style="width:{min(score, 1):.0%}"></i></div>'
            f'<div class="ov-sub">점수 {"-" if t is None or t.score is None else f"{t.score:.2f}"} / 기준 1</div>'
        )


def _trend_points(rows: pd.DataFrame, t: HealthTarget, e: dict, scale: float, horizon_h: float) -> pd.DataFrame:
    """추정에 쓴 추세 b × (운전 시간 - t0)^p 를 그릴 점들. 지난 구간은 그때의 운전 시간으로, 앞으로는
    최근 가동률로 달력 시간에 놓는다. 앞으로는 horizon_h(컴프레서 기준)까지만 그린다."""
    t0, p, b = e["t0"], e["p"], e["b"]
    if not all(np.isfinite([t0, p, b])) or b <= 0 or t.threshold is None:
        return pd.DataFrame(columns=["ts", "value"])
    past = rows[rows["run_h"] >= t0]
    run_now, util = e["run_h"], e["util"]
    cross = t0 + (t.threshold / b) ** (1 / p)
    end = min(cross, run_now + horizon_h * util)
    future = np.linspace(run_now, max(end, run_now), 40)
    run = np.concatenate([past["run_h"].to_numpy(), future])
    ts = np.concatenate([past["ts"].to_numpy(), e["ts"] + (future - run_now) / util * 3600 / scale])
    return pd.DataFrame({"ts": ts, "value": b * np.clip(run - t0, 0, None) ** p * t.factor})


def _health_chart(rows: pd.DataFrame, t: HealthTarget, e: dict | None, scale: float):
    df = rows.assign(time=local_time(rows["ts"]), value=rows["value"] * t.factor)
    x = alt.X("time:T", title=None, axis=alt.Axis(format="%m/%d %H:%M", grid=False, tickCount=6))
    unit = f" ({t.unit})" if t.unit else ""
    layers = [alt.Chart(df).mark_line(strokeWidth=2, color=BLUE).encode(
        x=x, y=alt.Y("value:Q", title=f"{t.label}{unit}"),
        tooltip=[alt.Tooltip("time:T", title="시각", format="%m/%d %H:%M"),
                 alt.Tooltip("value:Q", title=t.label, format=".3g")],
    )]
    if t.threshold is not None:
        layers.insert(0, alt.Chart(pd.DataFrame({"y": [t.threshold * t.factor]})).mark_rule(
            color=RED, strokeDash=[6, 4]).encode(y="y:Q"))
    if e is not None and e["target"] == t.name:
        span_h = (df["ts"].max() - df["ts"].min()) * scale / 3600 if len(df) > 1 else 24.0
        trend = _trend_points(rows, t, e, scale, max(span_h, 48.0))
        if not trend.empty:
            trend = trend.assign(time=local_time(trend["ts"]))
            layers.append(alt.Chart(trend).mark_line(strokeWidth=2, color=ORANGE, strokeDash=[4, 3]).encode(
                x="time:T", y="value:Q"))
    return finish(alt.layer(*layers), 240)


def _rul_section(data: Data, now: float) -> None:
    results = data.anomaly
    if not results.rul_model_name:
        st.caption("RUL 모델이 없어 잔여 수명을 추정하지 않습니다 (config/pdm.yaml의 rul_model).")
        return
    st.markdown("**잔여 수명 (RUL)**")
    status = rul_status(results, data.regmap, now)
    if status is None:
        st.caption(
            "지금 추정 중인 고장이 없습니다. 이상탐지 점수가 관찰 단계(0.7) 이상이 되면 "
            "건강 지표의 추세를 고장 기준선까지 늘여 잔여 수명을 추정합니다."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("잔여 수명", hours_text(status.rul_h))
        c2.metric("예측 구간", f"{status.lo_h:,.0f} ~ {status.hi_h:,.0f} h")
        c3.metric("예상 시점", f"{datetime.fromtimestamp(status.due_ts):%m/%d %H:%M}")
        c4.metric("고장", status.name)
    if skipped := no_estimate(results):
        names = ", ".join(FAULTS.get(f, f) for f in skipped)
        st.caption(f"{names}: 탐지만 하고 잔여 수명은 예측하지 않습니다. 주위 온도 신호가 없어 믿을 만한 값을 낼 수 없습니다.")
    targets = health_targets(results, data.regmap)
    shown = [n for n in targets if n in set(results.health["target"])]
    if not shown:
        baseline_h = results.rul_cfg.get("baseline_h", 12)
        st.caption(f"건강 지표는 기록 처음 {baseline_h:g}시간(컴프레서 기준)으로 기계별 0점을 정한 뒤부터 보입니다.")
        return
    default = status.target.name if status and status.target.name in shown else shown[0]
    if st.session_state.get("rul_target_box") not in shown or st.session_state.get("rul_target_auto") != default:
        st.session_state["rul_target_box"] = default  # 추정 대상이 바뀌면 그 지표를 보여 준다
        st.session_state["rul_target_auto"] = default
    name = st.selectbox(
        "건강 지표", shown, format_func=lambda n: f"{targets[n].label} → {FAULTS.get(targets[n].fault, '')}",
        key="rul_target_box",
    )
    rows = results.health[results.health["target"] == name]
    step = max(len(rows) // MAX_POINTS, 1)
    st.altair_chart(_health_chart(rows.iloc[::step], targets[name], status.estimate if status else None,
                                  results.time_scale), width="stretch")
    st.caption(
        "파란 선은 기계별 0점(기록 처음 구간)에서 얼마나 멀어졌는지(부하 운전 10분 평균), 빨간 점선은 고장 기준선, "
        "주황 점선은 추정에 쓴 추세입니다. 잔여 수명은 컴프레서 기준 시간이며, 운전 시간 추세를 최근 24시간 가동률로 "
        f"달력 시간으로 바꿨습니다. 기준선은 시뮬레이터 데이터로 정한 임시값입니다 (모델 {results.rul_model_name})."
    )


def _score_chart(scores: pd.DataFrame, alarms: pd.DataFrame, labels: dict, release: float, end: float):
    df = scores.assign(time=local_time(scores["ts"]), 대상=scores["target"].map(labels))
    names = list(dict.fromkeys(labels.values()))
    x = alt.X("time:T", title=None, axis=alt.Axis(format="%m/%d %H:%M", grid=False, tickCount=6))
    lines = alt.Chart(df).mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("score:Q", title="점수 (1 = 기준)"),
        color=alt.Color("대상:N", scale=alt.Scale(domain=names, range=COLORS[: len(names)]),
                        legend=alt.Legend(orient="bottom", title=None, labelLimit=400)),
        tooltip=[alt.Tooltip("time:T", title="시각", format="%m/%d %H:%M"), "대상:N",
                 alt.Tooltip("score:Q", title="점수", format=".2f")],
    )
    rules = alt.Chart(pd.DataFrame({"y": [1.0, release], "c": [RED, ORANGE]})).mark_rule(
        strokeDash=[6, 4]).encode(y="y:Q", color=alt.Color("c:N", scale=None))
    layers = [rules, lines]
    if not alarms.empty:
        a = alarms.assign(
            start=local_time(alarms["start_ts"]),
            end=local_time(alarms["end_ts"].fillna(end)),
        )
        layers.insert(0, alt.Chart(a).mark_rect(color=RED, opacity=0.15).encode(x="start:T", x2="end:T"))
    return finish(alt.layer(*layers), 260)


def _detail_chart(rows: pd.DataFrame, unit: str):
    df = rows.assign(time=local_time(rows["ts"])).melt(
        id_vars="time", value_vars=["measured", "expected"], var_name="kind", value_name="value"
    )
    df["kind"] = df["kind"].map({"measured": "실측 (10분 평균)", "expected": "정상 예상"})
    chart = alt.Chart(df).mark_line(strokeWidth=2).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%m/%d %H:%M", grid=False, tickCount=6)),
        y=alt.Y("value:Q", title=unit or None, scale=alt.Scale(zero=False)),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["실측 (10분 평균)", "정상 예상"], range=[BLUE, MUTED]),
                        legend=alt.Legend(orient="bottom", title=None)),
        strokeDash=alt.StrokeDash("kind:N", scale=alt.Scale(
            domain=["실측 (10분 평균)", "정상 예상"], range=[[1, 0], [5, 4]]), legend=None),
        tooltip=[alt.Tooltip("time:T", title="시각", format="%m/%d %H:%M"), "kind:N",
                 alt.Tooltip("value:Q", title=unit, format=".3f")],
    )
    return finish(chart, 220)


def alarm_table(results, labels: dict, now: float) -> pd.DataFrame:
    """알람 이력 표 (최근 것이 위)."""
    rows = []
    for a in results.alarms.iloc[::-1].itertuples():
        ongoing = pd.isna(a.end_ts)
        rows.append({
            "시작": f"{datetime.fromtimestamp(a.start_ts):%m/%d %H:%M}",
            "끝": "진행 중" if ongoing else f"{datetime.fromtimestamp(a.end_ts):%m/%d %H:%M}",
            "추정 고장": FAULTS.get(a.fault, a.fault),
            "근거 신호": labels.get(a.target, a.target),
            "지속 (h)": round(compressor_hours(results, a.start_ts, now if ongoing else a.end_ts), 1),
        })
    return pd.DataFrame(rows, columns=["시작", "끝", "추정 고장", "근거 신호", "지속 (h)"])


def render(data: Data) -> None:
    results = data.anomaly
    if results is None:
        st.info(
            "탐지 결과가 없습니다. launcher로 실행하면 탐지기가 함께 뜹니다. 지난 DB는 "
            "`uv run python -m pdm.detector --database <DB 경로> --once`로 판정한 뒤 볼 수 있습니다."
        )
        return
    now = float(data.last["ts"])
    statuses = fault_status(results, data.regmap)
    rul = rul_status(results, data.regmap, now)
    cols = st.columns(len(statuses))
    for col, f in zip(cols, statuses):
        with col:
            _card(f, now, data, rul)
    _rul_section(data, now)

    if results.scores.empty:
        st.info("아직 판정한 구간이 없습니다. 부하 운전이 10분 이어진 뒤의 10분 구간부터 판정합니다.")
        return
    targets = {t.name: t for f in statuses for t in f.targets}
    labels = {name: t.label for name, t in targets.items()}

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.markdown("**점수 추세**", width="stretch")
        span = st.segmented_control("표시 구간 (컴프레서 기준)", list(RANGES), default="7일", key="diag_range")
    span_s = RANGES[span or "7일"]
    since = -float("inf") if span_s is None else now - span_s / results.time_scale
    scores = results.scores[results.scores["ts"] >= since]
    alarms = results.alarms[results.alarms["end_ts"].fillna(now) >= since]
    step = max(len(scores) // MAX_POINTS, 1)
    plot = scores[scores.groupby("target").cumcount() % step == 0]
    release = results.model_cfg.get("release_ratio", 0.7)
    st.altair_chart(_score_chart(plot, alarms, labels, release, now), width="stretch")
    st.caption(
        f"빨간 점선은 기준(1), 주황 점선은 알람 해제 기준({release:g})입니다. 기준을 30분 넘게 넘으면 알람이 켜지고, "
        "해제 기준 아래로 내려오면 꺼집니다. 빨간 띠는 알람 구간입니다."
    )

    st.markdown("**근거: 정상 예상값과 실측값**")
    # 처음에는 가장 급한 고장의 대표 대상을 보여 준다
    worst = min(statuses, key=lambda f: (RANK[f.level], -((f.main.score or 0) if f.main else 0)))
    options = list(targets)
    default = worst.main.name if worst.main else options[0]
    chosen = st.session_state.get("diag_target", default)
    name = st.selectbox(
        "대상", options, index=options.index(chosen if chosen in options else default),
        format_func=lambda n: f"{labels[n]} → {FAULTS.get(targets[n].fault, '')}", key="diag_target_box",
    )
    st.session_state["diag_target"] = name
    t = targets[name]
    if t.measured is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"실측 ({t.unit})", f"{t.measured:,.2f}")
        c2.metric(f"정상 예상 ({t.unit})", f"{t.expected:,.2f}")
        c3.metric("차이", t.diff)
        c4.metric("점수", f"{t.score:.2f}")
    rows = scores[scores["target"] == name].iloc[::step]
    st.altair_chart(_detail_chart(rows, t.unit), width="stretch")
    st.caption("정상 예상값은 같은 회전수·토출 압력에서 정상 기계가 낼 값입니다 (부하 운전 10분 평균끼리 비교).")

    st.markdown("**알람 이력**")
    table = alarm_table(results, labels, now)
    if table.empty:
        st.caption("알람이 없었습니다.")
    else:
        st.dataframe(table, hide_index=True, width="stretch")

    info = results.model_info
    skipped = info.get("skipped_targets") or []
    st.caption(
        f"모델 {results.model_name} (학습 데이터 {info.get('batch', '?')}, 개체 {len(info.get('units', []))}대). "
        + (f"신호가 없어 건너뛴 대상: {', '.join(skipped)}. " if skipped else "")
        + "기준값은 시뮬레이터 데이터로 정한 값이며, 실물에서는 정상 데이터로 다시 맞춰야 합니다. "
        "그래프의 가로축은 실제 시각이고, 표시 구간·지속 시간은 컴프레서 기준입니다."
    )
