"""실시간 대시보드: uv run streamlit run pdm/dashboard.py"""

import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # streamlit은 루트를 경로에 넣지 않는다

from common.config import ROOT, load_yaml  # noqa: E402
from common.register_map import RegisterMap  # noqa: E402
from pdm.storage import read_since  # noqa: E402

LINE_COLOR = "#2a78d6"
MAX_POINTS = 1200
STALE_S = 5
CHARTS = [
    "discharge_pressure", "motor_speed",
    "fad", "power",
    "element_outlet_temp", "oil_temp",
    "motor_current", "vibration",
]
TILES = ["discharge_pressure", "motor_speed", "power", "fad", "element_outlet_temp"]
WINDOWS = {"5분": 300, "30분": 1800, "2시간": 7200, "24시간": 86400}

cfg = load_yaml("pdm.yaml")
regmap = RegisterMap.load()
db_path = ROOT / cfg["database"]


def line_chart(df: pd.DataFrame, name: str) -> alt.LayerChart:
    reg = regmap.by_name[name]
    x = alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M:%S", grid=False, tickCount=5))
    y = alt.Y(f"{name}:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=4))
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["time"], empty=False)
    base = alt.Chart(df)
    line = base.mark_line(color=LINE_COLOR, strokeWidth=2).encode(x=x, y=y)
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
    return (line + rule).properties(height=170, title=f"{reg.label} ({reg.unit})")


st.set_page_config(page_title="GA VSD 모니터", layout="wide")
st.title("GA VSD 모니터")
window = st.segmented_control("표시 구간", list(WINDOWS), default="5분") or "5분"


@st.fragment(run_every=2)
def live() -> None:
    if not db_path.exists():
        st.info("저장된 데이터가 없습니다. 수집기를 먼저 실행하세요.")
        return
    df = read_since(db_path, time.time() - WINDOWS[window])
    if df.empty:
        st.info("이 구간에 데이터가 없습니다. 시뮬레이터와 수집기가 실행 중인지 확인하세요.")
        return

    last = df.iloc[-1]
    age = time.time() - last["ts"]
    if age > STALE_S:
        st.warning(f"{age:.0f}초 동안 새 데이터가 없습니다. 아래는 마지막으로 받은 값입니다.")
    if last["fault_code"]:
        st.error(f"경고·고장 코드 {last['fault_code']:.0f}")

    cols = st.columns(len(TILES) + 2)
    cols[0].metric("운전 상태", regmap.state_codes.get(int(last["state"]), "알 수 없음"))
    for col, name in zip(cols[1:], TILES):
        reg = regmap.by_name[name]
        col.metric(f"{reg.label} ({reg.unit})", f"{last[name]:g}")
    cols[-1].metric("운전 시간 (h)", f"{last['running_hours']:,.0f}")

    df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    plot = df.iloc[:: max(len(df) // MAX_POINTS, 1)]
    for i in range(0, len(CHARTS), 2):
        for col, name in zip(st.columns(2), CHARTS[i : i + 2]):
            col.altair_chart(line_chart(plot, name), width="stretch")
    with st.expander("최근 측정값 표"):
        st.dataframe(df.drop(columns="ts").tail(60).iloc[::-1], hide_index=True)


live()
