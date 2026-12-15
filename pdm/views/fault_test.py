"""고장 시험: 시뮬레이터에 고장을 켜고 끈다."""

from collections.abc import Callable
from html import escape

import streamlit as st

from common.fault_panel import FaultPanel
from pdm.analytics import ALARM, MOTOR_ON
from pdm.diagnosis import LEVELS, FaultStatus, RulStatus, fault_status, hours_text, rul_status
from pdm.fault_test import FaultState, FaultTest
from pdm.ui import Data, badge

COLUMNS = 3


def _send(what: str, action: Callable, *args) -> None:
    """버튼 콜백: 명령을 보내고 실패하면 이유를 남긴다."""
    st.session_state.pop("fault_error", None)
    try:
        action(*args)
    except (ConnectionError, PermissionError) as exc:
        st.session_state["fault_error"] = f"{what} 실패: {exc}"


def real_duration(hours: float, time_scale: float) -> str:
    """시뮬레이션 시간을 실제 기다릴 시간으로."""
    minutes = hours * 60 / time_scale
    if minutes < 1:
        return f"{minutes * 60:.0f}초"
    return f"{minutes:.0f}분" if minutes < 120 else f"{minutes / 60:.0f}시간"


def _pace(panel: FaultPanel, time_scale: float) -> int:
    codes = list(panel.paces)
    # 다른 화면에 다녀와도 유지되도록 위젯과 별도로 기억한다.
    default = st.session_state.get("fault_pace_saved", codes[0])
    pace = st.segmented_control(
        "진행 속도 (지금부터 켜는 고장에 적용)", codes, default=default,
        format_func=lambda c: panel.paces[c].label, key="fault_pace",
    ) or default
    st.session_state["fault_pace_saved"] = pace
    hours = panel.paces[pace].hours
    st.caption(
        f"모터 운전 {hours:g}시간에 걸쳐 100%까지 진행합니다. 배속 ×{time_scale:g}이면 실제 "
        f"{real_duration(hours, time_scale)}이며, 모터가 멈춰 있는 동안은 진행하지 않습니다."
        if hours else "켜는 즉시 진행률이 100%가 됩니다. 온도처럼 느린 신호는 서서히 변합니다."
    )
    return pace


def _detection(status: FaultStatus | None, rul: RulStatus | None = None) -> str:
    """같은 고장에 대한 예지보전 판정과 잔여 수명. 주입한 고장과 나란히 보여 준다."""
    if status is None:
        return '<div class="ov-sub">탐지: 결과 없음 (탐지기 미실행)</div>'
    text, style = LEVELS[status.level]
    t = status.main
    score = "" if t is None or t.score is None else f" 점수 {t.score:.2f} ({escape(t.label)} {escape(t.diff)})"
    left = f" · 잔여 수명 약 {hours_text(rul.rul_h)}" if rul and rul.fault == status.fault else ""
    return f'<div class="ov-sub">탐지 {badge(text, style)}{score}{escape(left)}</div>'


def _card(
    name: str, panel: FaultPanel, state: FaultState, test: FaultTest, pace: int, status: FaultStatus | None,
    rul: RulStatus | None = None,
) -> None:
    label = panel.faults[name]
    style = "bad" if state.active else "good"
    with st.container(key=f"card_fault_{name}"):
        st.html(
            f'<div class="ov-title">{escape(label)} '
            f'{badge(f"고장 {state.severity:.0%}" if state.active else "정상", style)}</div>'
            f'<div class="ov-sub ov-fault-sign">{escape(panel.signs.get(name, ""))}</div>'
            f'<div class="ov-bar ov-bar-bad ov-bar-full"><i style="width:{min(state.severity, 1.0):.1%}"></i></div>'
            + _detection(status, rul)
        )
        on, off = st.columns(2)
        on.button(
            "ON", key=f"fault_on_{name}", width="stretch", disabled=state.active,
            help="고장을 시작합니다.", on_click=_send, args=(f"{label} ON", test.start, name, pace),
        )
        off.button(
            "OFF", key=f"fault_off_{name}", width="stretch", disabled=not state.active,
            help="정비한 것으로 보고 정상으로 되돌립니다.",
            on_click=_send, args=(f"{label} OFF", test.clear, name),
        )


def render(data: Data) -> None:
    panel = FaultPanel.load()
    test = FaultTest(panel, data.cfg)
    st.caption(
        "시뮬레이터 전용입니다. 고장 상태는 이 화면에만 표시되고 측정 DB에는 저장되지 않습니다. "
        "'탐지'는 예지보전 모델이 측정값만 보고 내린 판정입니다 (진단 화면에 자세히)."
    )
    if error := st.session_state.get("fault_error"):
        st.error(error)
    try:
        states = test.read()
    except (ConnectionError, PermissionError) as exc:
        st.warning(f"고장 시험을 쓸 수 없습니다: {exc}")
        return

    pace = _pace(panel, data.time_scale)
    detected = {f.fault: f for f in fault_status(data.anomaly, data.regmap)} if data.anomaly else {}
    rul = rul_status(data.anomaly, data.regmap, float(data.last["ts"]))
    cols = st.columns(COLUMNS)
    for i, name in enumerate(panel.faults):
        with cols[i % COLUMNS]:
            _card(name, panel, states[name], test, pace, detected.get(name), rul)

    state = int(data.last["state"])
    with cols[len(panel.faults) % COLUMNS], st.container(key="card_fault_reset"):
        alarm = state == ALARM
        st.html(
            f'<div class="ov-title">알람 리셋 {badge("알람" if alarm else "알람 없음", "bad" if alarm else "good")}'
            '</div><div class="ov-sub ov-fault-sign">과열 정지를 풉니다. 재가동은 위쪽 ON 버튼으로 합니다.</div>'
            '<div class="ov-bar" style="visibility:hidden"></div>'
        )
        st.button(
            "리셋", key="fault_reset", width="stretch", disabled=not alarm,
            help="출구 온도가 경고 온도 아래로 식어야 리셋됩니다.",
            on_click=_send, args=("알람 리셋 (식을 때까지 기다려야 할 수 있음)", test.reset_alarm),
        )
    if state not in MOTOR_ON and any(s.active and s.severity < 1 for s in states.values()):
        st.info("모터가 멈춰 있어 고장이 더 진행되지 않습니다.")
