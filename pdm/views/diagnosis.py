"""진단: 이상탐지 모델(탐지기)의 판정 결과. 고장별 상태, 점수 추세, 근거, 알람 이력."""

from datetime import datetime
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from pdm.diagnosis import FAULTS, LEVELS, RANK, FaultStatus, compressor_hours, fault_status
from pdm.ui import BLUE, MUTED, ORANGE, RED, Data, badge, finish, local_time

RANGES = {"24시간": 86400, "7일": 7 * 86400, "전체": None}  # 컴프레서 기준
MAX_POINTS = 2000
COLORS = ["#2f9bea", "#5bd98a", "#f2b632", "#c38cf5", "#f08c2e", "#4fd1c5"]


def _card(f: FaultStatus, now: float, data: Data) -> None:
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
    score = 0.0 if t is None or t.score is None else max(t.score, 0.0)
    bar = "bad" if f.level == "alarm" else ("warn" if f.level == "watch" else "")
    with st.container(key=f"card_diag_{f.fault}"):
        st.html(
            f'<div class="ov-title">{escape(f.name)} {badge(text, style)}</div>'
            f'<div class="ov-sub ov-fault-sign">{escape(sub)}</div>'
            f'<div class="ov-bar ov-bar-full ov-bar-{bar}"><i style="width:{min(score, 1):.0%}"></i></div>'
            f'<div class="ov-sub">점수 {"-" if t is None or t.score is None else f"{t.score:.2f}"} / 기준 1</div>'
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
    cols = st.columns(len(statuses))
    for col, f in zip(cols, statuses):
        with col:
            _card(f, now, data)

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
