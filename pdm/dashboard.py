"""대시보드: uv run streamlit run pdm/dashboard.py [-- --database data/runs/시험.sqlite]"""

import argparse
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # streamlit은 루트를 경로에 넣지 않는다

from common.config import ROOT, load_yaml  # noqa: E402
from common.register_map import RegisterMap  # noqa: E402
from pdm.commander import send_run_command  # noqa: E402
from pdm.storage import read_time_scale  # noqa: E402
from pdm.ui import Data, open_view  # noqa: E402
from pdm.views import (  # noqa: E402
    assets,
    diagnosis,
    energy,
    fault_test,
    home,
    reports,
    service,
    trends,
)

TITLE = "Atlas Copco GA VSD 모니터"
COMMAND_TIMEOUT_S = 60
STOPPED, ALARM = 0, 9  # 운전 상태 코드
VIEWS = {  # 주소의 view 값: (이름, 아이콘)
    "home": ("홈", "home"),
    "assets": ("장비", "precision_manufacturing"),
    "trends": ("추세", "monitoring"),
    "diagnosis": ("진단", "troubleshoot"),
    "service": ("정비", "build"),
    "energy": ("에너지", "bolt"),
    "reports": ("보고서", "bar_chart"),
}
WINDOWED = {"assets": assets.render, "trends": trends.render}  # 표시 구간을 고르는 화면
WINDOWS = {"5분": 300, "30분": 1800, "2시간": 7200, "24시간": 86400}

cfg = load_yaml("pdm.yaml")
_parser = argparse.ArgumentParser()
_parser.add_argument("--database", help="볼 DB 파일. 생략하면 config/pdm.yaml의 database")
_parser.add_argument(
    "--time-scale", type=float, help="시간 배속의 초깃값. 생략하면 DB에 기록된 값, 없으면 설정 파일의 값"
)
args, _ = _parser.parse_known_args()
if args.time_scale is None:
    args.time_scale = read_time_scale(ROOT / (args.database or cfg["database"])) or cfg.get(
        "time_scale", 1
    )
if cfg.get("allow_fault_test", False):
    VIEWS["faults"] = ("고장 시험", "science")


def navigation(current: str) -> None:
    """왼쪽 아이콘 메뉴. 새로고침해도 화면이 유지되도록 선택을 주소에 둔다."""
    with st.container(key="nav"):
        for key, (name, icon) in VIEWS.items():
            if st.button(
                name, key=f"nav_{key}", icon=f":material/{icon}:", width="stretch",
                type="primary" if key == current else "tertiary",
            ):
                open_view(key)


def request_run(run: bool) -> None:
    """버튼 콜백: 명령을 보내고, 운전 상태로 확인될 때까지 대기 중으로 표시한다."""
    st.session_state.pop("command_error", None)
    st.session_state["commands_sent"] = st.session_state.get("commands_sent", 0) + 1
    try:
        send_run_command(RegisterMap.load(), cfg, run)
    except (ConnectionError, PermissionError) as exc:
        st.session_state["command_error"] = f"{'ON' if run else 'OFF'} 명령 실패: {exc}"
    else:
        st.session_state["pending"] = (run, time.time())


@st.fragment(run_every=2)
def controls() -> None:
    """ON/OFF 버튼. 결과는 명령값이 아니라 수집된 운전 상태로 판단한다."""
    last = Data.open(1, args.database).last
    if last is None:
        return
    state, ts = int(last["state"]), last["ts"]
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
def live(view: str, time_scale: float, window_s: float) -> None:
    show(view, time_scale, window_s)


def show(view: str, time_scale: float, window_s: float) -> None:
    data = Data.open(time_scale, args.database)
    if data.last is None:
        st.info("저장된 데이터가 없습니다. 시뮬레이터와 수집기를 먼저 실행하세요.")
        return
    if view != "home":  # 홈에서는 알림 카드로 보여준다
        if data.stale:
            st.warning(
                f"{data.age_s:,.0f}초 동안 새 데이터가 없습니다. 아래는 마지막으로 받은 값입니다."
            )
        if code := int(data.last["fault_code"]):
            st.error(f"경고·고장 {code}: {data.regmap.fault_codes.get(code, '알 수 없는 코드')}")
    if view in WINDOWED:
        WINDOWED[view](data, window_s)
    else:
        {
            "home": home, "service": service, "energy": energy, "reports": reports,
            "faults": fault_test, "diagnosis": diagnosis,
        }[view].render(data)


def toolbar(view: str) -> tuple[float, float]:
    """화면 이름과 표시 설정. (시간 배속, 표시 구간 초)"""
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.subheader(VIEWS[view][0], width="stretch")
        window = st.session_state.get("window", "5분")
        if view in WINDOWED:
            window = st.segmented_control("표시 구간", list(WINDOWS), default=window) or window
            st.session_state["window"] = window  # 다른 화면에 다녀와도 유지
        time_scale = st.number_input(
            "시간 배속", min_value=0.1, value=float(args.time_scale), format="%g",
            width=140, key="time_scale",
            help="시뮬레이터의 --speed와 같은 값으로 맞추세요. 시간·전력량 집계와 하루의 길이에 "
            "쓰입니다. 실물 GA는 1입니다.",
        )
    return time_scale, WINDOWS[window]


st.set_page_config(page_title=TITLE, layout="wide")
st.html(Path(__file__).with_name("style.css"))
view = st.query_params.get("view", "home")
if view not in VIEWS:
    view = "home"
navigation(view)

title_col, control_col = st.columns([3, 2], vertical_alignment="center")
title_col.title(TITLE)
if cfg.get("allow_control", False):
    with control_col:
        controls()

time_scale, window_s = toolbar(view)
if view == "reports":  # 내려받는 중에 화면이 바뀌지 않도록 자동 갱신하지 않는다
    show(view, time_scale, window_s)
else:
    live(view, time_scale, window_s)
