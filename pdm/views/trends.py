"""실시간 추세: 신호별 그래프와 최근 측정값."""

import time

import altair as alt
import pandas as pd
import streamlit as st

from common.register_map import Register
from pdm.storage import read_since
from pdm.ui import BLUE, Data, local_time

MAX_POINTS = 1200
CHARTS = [
    "discharge_pressure", "motor_speed",
    "fad", "power",
    "element_outlet_temp", "oil_temp",
    "motor_current", "vibration",
]
TILES = ["discharge_pressure", "motor_speed", "power", "fad", "element_outlet_temp"]


def line_chart(df: pd.DataFrame, reg: Register) -> alt.LayerChart:
    name = reg.name
    x = alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M:%S", grid=False, tickCount=5))
    y = alt.Y(f"{name}:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=4))
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["time"], empty=False)
    base = alt.Chart(df)
    line = base.mark_line(color=BLUE, strokeWidth=2).encode(x=x, y=y)
    rule = (
        base.mark_rule(color="#888888")
        .encode(
            x=x,
            opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[
                alt.Tooltip("time:T", title="시각", format="%H:%M:%S"),
                alt.Tooltip(f"{name}:Q", title=f"{reg.label} ({reg.unit})"),
            ],
        )
        .add_params(hover)
    )
    return (line + rule).properties(
        height=170, title=f"{reg.label} ({reg.unit})"
    ).configure(background="transparent")


def render(data: Data, window_s: float) -> None:
    last = data.last
    cols = st.columns(len(TILES) + 2)
    cols[0].metric("운전 상태", data.regmap.state_codes.get(int(last["state"]), "알 수 없음"))
    for col, name in zip(cols[1:], TILES):
        reg = data.regmap.by_name[name]
        col.metric(f"{reg.label} ({reg.unit})", f"{last[name]:g}")
    cols[-1].metric("운전 시간 (h)", f"{last['running_hours']:,.0f}")

    df = read_since(data.path, time.time() - window_s)
    if df.empty:
        st.info("이 구간에 데이터가 없습니다. 시뮬레이터와 수집기가 실행 중인지 확인하세요.")
        return
    df = df.assign(time=local_time(df["ts"]))
    plot = df.iloc[:: max(len(df) // MAX_POINTS, 1)]
    for i in range(0, len(CHARTS), 2):
        for col, name in zip(st.columns(2), CHARTS[i : i + 2]):
            col.altair_chart(line_chart(plot, data.regmap.by_name[name]), width="stretch")
    with st.expander("최근 측정값 표"):
        st.dataframe(df.drop(columns="ts").tail(60).iloc[::-1], hide_index=True)
