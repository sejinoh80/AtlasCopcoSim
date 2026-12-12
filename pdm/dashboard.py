"""실시간 대시보드: uv run streamlit run pdm/dashboard.py"""

import sys
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # streamlit은 루트를 경로에 넣지 않는다

from common.config import ROOT, load_yaml  # noqa: E402
from common.register_map import RegisterMap  # noqa: E402
from pdm import overview  # noqa: E402
from pdm.analytics import Summary, find_events, summarize  # noqa: E402
from pdm.commander import send_run_command  # noqa: E402
from pdm.storage import read_latest, read_since  # noqa: E402

LINE_COLOR = "#2f9bea"
MAX_POINTS = 1200
STALE_S = 5  # 이보다 긴 공백은 데이터 끊김으로 본다
MAX_EVENTS = 200
COMMAND_TIMEOUT_S = 60
STOPPED, ALARM = 0, 9  # 운전 상태 코드
VIEWS = ["개요", "실시간 추세", "가동·에너지", "이벤트 이력"]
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
    return (line + rule).properties(
        height=170, title=f"{reg.label} ({reg.unit})"
    ).configure(background="transparent")


def duration(hours: float) -> str:
    minutes = round(hours * 60)
    return f"{minutes // 60}시간 {minutes % 60}분" if minutes >= 60 else f"{minutes}분"


def number(value: float | None, fmt: str) -> str:
    return "–" if value is None else format(value, fmt)


def state_chart(summary: Summary) -> alt.LayerChart:
    """운전 상태별 시간."""
    rows = pd.DataFrame(
        {
            "state": regmap.state_codes.get(code, f"코드 {code}"),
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
    bars = base.mark_bar(color=LINE_COLOR, size=18, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=6, color="#a9bac5").encode(text="text:N")
    return (bars + labels).properties(height=34 * len(rows) + 20).configure(
        background="transparent"
    )


def operation_view(df: pd.DataFrame, time_scale: float) -> None:
    s = summarize(df, STALE_S, time_scale)
    if not s.hours:
        st.info("집계할 데이터가 아직 부족합니다.")
        return
    note = f" (배속 ×{time_scale:g} 적용)" if time_scale != 1 else ""
    st.caption(f"선택한 구간 중 데이터가 있는 {duration(s.hours)} 기준{note}")

    st.subheader("가동률")
    cols = st.columns(4)
    cols[0].metric("가동률", number(s.running_ratio, ".1%"), help="기록 시간 중 모터가 돈 비율")
    cols[1].metric("부하율", number(s.load_ratio, ".1%"), help="모터가 돈 시간 중 부하 운전 비율")
    cols[2].metric("모터 가동 시간", duration(s.motor_hours))
    cols[3].metric("기동 횟수", f"{s.starts}회")
    st.altair_chart(state_chart(s), width="stretch")

    st.subheader("에너지")
    cols = st.columns(4)
    cols[0].metric("전력량 (kWh)", f"{s.energy_kwh:,.1f}")
    cols[1].metric("토출 공기량 (m³)", f"{s.air_m3:,.0f}")
    cols[2].metric(
        "평균 비동력 (kW/(m³/min))", number(s.specific_power, ".2f"),
        help="공기 1 m³/min을 만드는 데 든 전력. 낮을수록 효율적이며 무부하·대기 전력을 포함합니다.",
    )
    share = s.unload_energy_kwh / s.energy_kwh if s.energy_kwh else None
    cols[3].metric(
        "무부하 전력량 (kWh)", f"{s.unload_energy_kwh:,.1f}",
        help=f"공기를 만들지 않고 쓴 전력. 전체의 {number(share, '.1%')}",
    )


def trend_view(df: pd.DataFrame) -> None:
    df = df.assign(time=local_time(df["ts"]))
    plot = df.iloc[:: max(len(df) // MAX_POINTS, 1)]
    for i in range(0, len(CHARTS), 2):
        for col, name in zip(st.columns(2), CHARTS[i : i + 2]):
            col.altair_chart(line_chart(plot, name), width="stretch")
    with st.expander("최근 측정값 표"):
        st.dataframe(df.drop(columns="ts").tail(60).iloc[::-1], hide_index=True)


def event_view(df: pd.DataFrame) -> None:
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


def local_time(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(datetime.now().astimezone().tzinfo)


def request_run(run: bool) -> None:
    """버튼 콜백: 명령을 보내고, 운전 상태로 확인될 때까지 대기 중으로 표시한다."""
    st.session_state.pop("command_error", None)
    st.session_state["commands_sent"] = st.session_state.get("commands_sent", 0) + 1
    try:
        send_run_command(regmap, cfg, run)
    except (ConnectionError, PermissionError) as exc:
        st.session_state["command_error"] = f"{'ON' if run else 'OFF'} 명령 실패: {exc}"
    else:
        st.session_state["pending"] = (run, time.time())


@st.fragment(run_every=2)
def controls() -> None:
    """ON/OFF 버튼. 결과는 명령값이 아니라 수집된 운전 상태로 판단한다."""
    latest = read_latest(db_path) if db_path.exists() else pd.DataFrame()
    if latest.empty:
        return
    state, ts = int(latest["state"].iloc[0]), latest["ts"].iloc[0]
    pending = st.session_state.get("pending")
    if pending and ts > pending[1] and (state == ALARM or (state != STOPPED) == pending[0]):
        st.session_state.pop("pending")
        pending = None
    if pending and time.time() - pending[1] > COMMAND_TIMEOUT_S:
        st.session_state.pop("pending")
        st.session_state["command_error"] = (
            f"{COMMAND_TIMEOUT_S}초 안에 운전 상태가 바뀌지 않았습니다. 수집기와 컴프레서를 확인하세요."
        )
        pending = None

    running = pending[0] if pending else state not in (STOPPED, ALARM)
    with st.container(key="controls"):
        on_col, off_col = st.columns(2)
        on_col.button(
            "ON", key="run_on", icon=":material/play_arrow:", width="stretch",
            disabled=running or state == ALARM, on_click=request_run, args=(True,),
        )
        # 명령을 보낼 때마다 key를 바꿔 열려 있던 확인 창을 닫는다.
        popover_key = f"stop_{st.session_state.get('commands_sent', 0)}"
        with off_col.popover(
            "OFF", icon=":material/stop:", width="stretch", disabled=not running, key=popover_key
        ):
            st.write("컴프레서를 정지할까요? 로깅은 계속됩니다.")
            st.button("정지", key="run_off", type="primary", on_click=request_run, args=(False,))
    if pending:
        st.caption(f"{'ON' if pending[0] else 'OFF'} 명령 전송됨, 운전 상태 확인 중…")
    elif state == ALARM:
        st.caption("알람 상태에서는 조작할 수 없습니다.")
    if error := st.session_state.get("command_error"):
        st.error(error)


@st.fragment(run_every=2)
def live() -> None:
    if not db_path.exists():
        st.info("저장된 데이터가 없습니다. 수집기를 먼저 실행하세요.")
        return
    df = read_since(db_path, time.time() - WINDOWS[window])
    if df.empty:
        st.info("이 구간에 데이터가 없습니다. 시뮬레이터와 수집기가 실행 중인지 확인하세요.")
        return

    if view == "개요":
        overview.render(
            df, time.time(), STALE_S, WINDOWS[window], time_scale, cfg["overview"], regmap
        )
        return

    last = df.iloc[-1]
    age = time.time() - last["ts"]
    if age > STALE_S:
        st.warning(f"{age:.0f}초 동안 새 데이터가 없습니다. 아래는 마지막으로 받은 값입니다.")
    if last["fault_code"]:
        code = int(last["fault_code"])
        st.error(f"경고·고장 {code}: {regmap.fault_codes.get(code, '알 수 없는 코드')}")

    cols = st.columns(len(TILES) + 2)
    cols[0].metric("운전 상태", regmap.state_codes.get(int(last["state"]), "알 수 없음"))
    for col, name in zip(cols[1:], TILES):
        reg = regmap.by_name[name]
        col.metric(f"{reg.label} ({reg.unit})", f"{last[name]:g}")
    cols[-1].metric("운전 시간 (h)", f"{last['running_hours']:,.0f}")

    if view == "실시간 추세":
        trend_view(df)
    elif view == "가동·에너지":
        operation_view(df, time_scale)
    else:
        event_view(df)


st.set_page_config(page_title="Atlas Copco GA VSD 모니터", layout="wide")
title_col, control_col = st.columns([3, 2], vertical_alignment="center")
title_col.title("Atlas Copco GA VSD 모니터")
st.html(Path(__file__).with_name("style.css"))
if cfg.get("allow_control", False):
    with control_col:
        controls()

with st.container(horizontal=True, vertical_alignment="bottom"):
    view = st.segmented_control("화면", VIEWS, default=VIEWS[0]) or VIEWS[0]
    window = st.segmented_control("표시 구간", list(WINDOWS), default="5분") or "5분"
    time_scale = st.number_input(
        "시간 배속", min_value=0.1, value=float(cfg.get("time_scale", 1)), format="%g", width=140,
        help="시뮬레이터의 --speed와 같은 값으로 맞추세요. 가동·에너지 집계에 쓰입니다. 실물 GA는 1입니다.",
    )

live()
