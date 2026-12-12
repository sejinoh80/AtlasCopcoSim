"""장비: 장비 카드, 가동 현황, 이벤트 이력."""

import time
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from common.register_map import RegisterMap
from pdm.analytics import Summary, find_events, summarize
from pdm.storage import read_since
from pdm.ui import (
    BLUE,
    MUTED,
    STALE_S,
    STATE_STYLES,
    Data,
    badge,
    data_notices,
    local_time,
)

MAX_EVENTS = 200
VALUES = [
    "discharge_pressure", "fad", "motor_speed", "power",
    "motor_current", "element_outlet_temp", "oil_temp", "vibration",
]


def duration(hours: float) -> str:
    minutes = round(hours * 60)
    return f"{minutes // 60}시간 {minutes % 60}분" if minutes >= 60 else f"{minutes}분"


def number(value: float | None, fmt: str) -> str:
    return "–" if value is None else format(value, fmt)


def state_chart(summary: Summary, state_codes: dict[int, str]) -> alt.LayerChart:
    """운전 상태별 시간."""
    rows = pd.DataFrame(
        {
            "state": state_codes.get(code, f"코드 {code}"),
            "hours": hours,
            "text": f"{duration(hours)} ({hours / summary.hours:.1%})",
        }
        for code, hours in summary.state_hours.items()
    )
    base = alt.Chart(rows).encode(
        y=alt.Y("state:N", title=None, sort=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X(
            "hours:Q", title=None, axis=None,
            scale=alt.Scale(domain=[0, rows["hours"].max() * 1.25]),  # 오른쪽은 라벨 자리
        ),
        tooltip=[alt.Tooltip("state:N", title="상태"), alt.Tooltip("text:N", title="시간")],
    )
    bars = base.mark_bar(color=BLUE, size=18, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=6, color=MUTED).encode(text="text:N")
    return (bars + labels).properties(height=34 * len(rows) + 20).configure(
        background="transparent"
    )


def asset_card(data: Data) -> str:
    """장비 한 대의 상태, 다음 정비, 운전 시간, 안내."""
    asset, last = data.cfg["asset"], data.last
    state = int(last["state"])
    state_badge = badge(
        data.regmap.state_codes.get(state, f"코드 {state}"), STATE_STYLES.get(state, "info")
    )
    link = badge("수신 끊김", "bad") if data.stale else badge("연결됨", "good")
    nearest = data.services[0]
    due = (
        f"{nearest.remaining_h:,.0f} h 후" if nearest.remaining_h > 0
        else f"{-nearest.remaining_h:,.0f} h 지남"
    )
    # 정비와 통신은 카드의 다른 칸에 이미 나오므로 안내에서는 뺀다.
    shown = [n for n in data_notices(data) if "정비" not in n[1] and "수신" not in n[1]]
    advice = shown[0][1] if shown else "안내 없음"
    return f"""
<div class="ov-asset">
  <div class="ov-asset-top"><span>{escape(asset["type"])}</span><span>{link} {state_badge}</span></div>
  <div class="ov-asset-name">{escape(asset["name"])}</div>
  <div class="ov-sub">{escape(str(asset["id"]))}</div>
  <div class="ov-asset-grid">
    <div><b>{escape(due)}</b><small>다음 정비 ({escape(nearest.name)})</small></div>
    <div><b>{last["running_hours"]:,.0f} h</b><small>운전 시간</small></div>
  </div>
  <div class="ov-asset-advice"><b>{escape(advice)}</b><small>안내</small></div>
</div>"""


def _machine(data: Data) -> None:
    left, right = st.columns([1, 1.6])
    left.html(asset_card(data))
    with right, st.container(key="card_values"):
        rows = "".join(
            f'<div class="ov-value"><small>{escape(reg.label)}</small>'
            f"<b>{data.last[reg.name]:g}</b> {escape(reg.unit)}</div>"
            for reg in (data.regmap.by_name[n] for n in VALUES)
        )
        st.html(f'<div class="ov-title">현재 값</div><div class="ov-values">{rows}</div>')


def _operation(df: pd.DataFrame, time_scale: float, state_codes: dict[int, str]) -> None:
    s = summarize(df, STALE_S, time_scale)
    if not s.hours:
        st.info("집계할 데이터가 아직 부족합니다.")
        return
    note = f" (배속 ×{time_scale:g} 적용)" if time_scale != 1 else ""
    st.caption(f"선택한 구간 중 데이터가 있는 {duration(s.hours)} 기준{note}")

    cols = st.columns(4)
    cols[0].metric("가동률", number(s.running_ratio, ".1%"), help="기록 시간 중 모터가 돈 비율")
    cols[1].metric("부하율", number(s.load_ratio, ".1%"), help="모터가 돈 시간 중 부하 운전 비율")
    cols[2].metric("모터 가동 시간", duration(s.motor_hours))
    cols[3].metric("기동 횟수", f"{s.starts}회")
    st.altair_chart(state_chart(s, state_codes), width="stretch")


def _events(df: pd.DataFrame, regmap: RegisterMap) -> None:
    events = find_events(df, STALE_S, regmap.state_codes, regmap.fault_codes)
    kinds = st.pills(
        "종류", ["운전", "경고·고장", "통신"], selection_mode="multi", key="event_kinds",
        help="선택하지 않으면 모두 표시합니다.",
    )
    if kinds:
        events = events[events["kind"].isin(kinds)]
    if events.empty:
        st.info("선택한 구간에 이벤트가 없습니다.")
        return
    shown = events.head(MAX_EVENTS)
    st.caption(
        f"총 {len(events)}건" + (f" 중 최근 {MAX_EVENTS}건" if len(events) > MAX_EVENTS else "")
    )
    st.dataframe(
        pd.DataFrame(
            {"시각": local_time(shown["ts"]), "종류": shown["kind"], "내용": shown["detail"]}
        ),
        hide_index=True,
        column_config={"시각": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss")},
    )


def render(data: Data, window_s: float) -> None:
    machine, operation, events = st.tabs(["장비", "가동 현황", "이벤트 이력"])
    with machine:
        _machine(data)
    df = read_since(data.path, time.time() - window_s)
    with operation:
        if df.empty:
            st.info("선택한 구간에 데이터가 없습니다.")
        else:
            _operation(df, data.time_scale, data.regmap.state_codes)
    with events:
        if df.empty:
            st.info("선택한 구간에 데이터가 없습니다.")
        else:
            _events(df, data.regmap)
