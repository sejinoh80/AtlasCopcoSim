"""홈: 알림 카드, 이벤트, 가용률, 설비 그림, 정비, 에너지.

산업용 원격 모니터링 포털의 카드 배치를 참고했다. 로고·상표·장비 사진은 쓰지 않는다.
"""

from base64 import b64encode
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from common.register_map import RegisterMap
from pdm.analytics import find_events, merge
from pdm.history import Day
from pdm.ui import (
    BLUE,
    GRADE_COLORS,
    GREEN,
    MUTED,
    ORANGE,
    RED,
    STALE_S,
    Data,
    Grade,
    badge,
    card_header,
    data_notices,
    day_axis,
    energy_chart,
    energy_grade,
    finish,
    uptime_grade,
)

HISTORY_DAYS = 30
PIPE_ON, PIPE_OFF = "#0a9bd6", "#4a5f6c"
STATE_COLORS = {0: "#8497a3", 1: BLUE, 2: GREEN, 3: ORANGE, 4: "#8497a3", 9: RED}


def plant_svg(last: pd.Series, regmap: RegisterMap) -> str:
    """컴프레서 → 리시버 탱크 → 공장. 측정값이 있는 설비만 그린다."""

    def val(name: str) -> str:
        reg = regmap.by_name[name]
        return escape(f"{last[name]:g} {reg.unit}".strip())

    def label(x: int, y: int, w: int, title: str, rows: list[tuple[str, str]]) -> str:
        out = (
            f'<rect x="{x}" y="{y}" width="{w}" height="{34 + 24 * len(rows)}" rx="4" '
            f'fill="#22323f" stroke="#2c414f"/>'
            f'<text x="{x + 12}" y="{y + 23}" font-weight="700" fill="#fff">{title}</text>'
        )
        for i, (k, v) in enumerate(rows):
            ty = y + 47 + 24 * i
            out += (
                f'<text x="{x + 12}" y="{ty}" fill="{MUTED}">{k}</text>'
                f'<text x="{x + w - 12}" y="{ty}" text-anchor="end" fill="#fff">{v}</text>'
            )
        return out

    state = int(last["state"])
    state_name = escape(regmap.state_codes.get(state, f"코드 {state}"))
    color = STATE_COLORS.get(state, MUTED)
    supply = PIPE_ON if last["fad"] > 0 else PIPE_OFF
    plant = PIPE_ON if last["discharge_pressure"] > 0.1 else PIPE_OFF
    vents = "".join(
        f'<line x1="72" x2="142" y1="{y}" y2="{y}" stroke="#5d6c78" stroke-width="3"/>'
        for y in range(150, 206, 11)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 450" font-size="15"
     font-family="'Malgun Gothic', 'Apple SD Gothic Neo', 'Noto Sans KR', sans-serif">
  <path d="M220 165 H370" stroke="{supply}" stroke-width="12" fill="none"/>
  <path d="M450 165 H600" stroke="{plant}" stroke-width="12" fill="none"/>
  <text x="295" y="146" text-anchor="middle" fill="#fff">{val("fad")}</text>

  <rect x="50" y="78" width="170" height="162" rx="5" fill="#7b8a96"/>
  <rect x="158" y="78" width="10" height="162" fill="{PIPE_ON}"/>
  <rect x="50" y="240" width="170" height="10" fill="#4b5a66"/>
  <rect x="176" y="96" width="34" height="24" rx="2" fill="#0f1820"/>
  <rect x="181" y="101" width="24" height="14" fill="{color}"/>
  {vents}
  <circle cx="62" cy="48" r="8" fill="{color}"/>
  <text x="80" y="54" font-size="18" font-weight="700" fill="#fff">{state_name}</text>

  <rect x="370" y="92" width="80" height="140" rx="34" fill="#a9b6bf"/>
  <rect x="382" y="104" width="12" height="116" rx="6" fill="#d5dde2"/>
  <path d="M384 230 L376 252 M436 230 L444 252" stroke="#a9b6bf" stroke-width="7"/>
  <circle cx="410" cy="76" r="15" fill="#0f1820" stroke="#a9b6bf" stroke-width="3"/>
  <path d="M410 76 L418 68" stroke="{RED}" stroke-width="3"/>

  <path d="M600 250 V128 L648 98 V128 L696 98 V128 L744 98 V250 Z" fill="#7b8a96"/>
  <path d="M620 160 h26 v22 h-26z M662 160 h26 v22 h-26z M704 160 h26 v22 h-26z
           M620 200 h26 v22 h-26z M662 200 h26 v22 h-26z M704 200 h26 v22 h-26z" fill="#22323f"/>

  {label(20, 282, 250, "GA VSD", [
      ("회전수", val("motor_speed")), ("소비 전력", val("power")),
      ("모터 전류", val("motor_current")), ("출구 온도", val("element_outlet_temp")),
      ("진동", val("vibration")),
  ])}
  {label(290, 282, 240, "리시버 탱크", [
      ("압력", val("discharge_pressure")), ("설정값", val("pressure_setpoint")),
  ])}
  {label(550, 282, 230, "오일 회로", [
      ("오일 온도", val("oil_temp")), ("오일 압력", val("oil_pressure")),
  ])}
  <text x="672" y="76" text-anchor="middle" font-weight="700" fill="#fff">공장</text>
</svg>"""


def uptime_chart(data: Data, days: list[Day]) -> alt.Chart:
    limits = data.cfg["home"]["uptime_pct"]
    labels = [data.day_label(d) for d in days]
    df = pd.DataFrame(
        [
            {"day": label, "pct": d.summary.availability * 100,
             "grade": uptime_grade(d.summary.availability * 100, limits).label}
            for d, label in zip(days, labels)
            if d.summary and d.summary.hours
        ]
    )
    chart = alt.Chart(df).mark_bar(size=4).encode(
        x=day_axis(labels),
        y=alt.Y("pct:Q", title=None, scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(values=[0, 50, 100], labelExpr="datum.value + '%'")),
        color=alt.Color("grade:N", legend=None, scale=alt.Scale(
            domain=list(GRADE_COLORS), range=list(GRADE_COLORS.values()))),
        tooltip=[alt.Tooltip("day:N", title="날짜"),
                 alt.Tooltip("pct:Q", title="가용률 (%)", format=".2f"),
                 alt.Tooltip("grade:N", title="등급")],
    )
    return finish(chart, 165)


def _headline(title: str, value: str, grade: Grade | None, note: str) -> str:
    mark = badge(grade.label, grade.style) if grade else ""
    return (
        f'<div class="ov-title">{title}</div><span class="ov-big">{value}</span>{mark}'
        f'<div class="ov-sub">{note}</div>'
    )


def _tint(grade: Grade | None) -> str:
    """카드 색이 등급을 따라가도록 key에 등급을 넣는다 (style.css 참고)."""
    return f"tint_{grade.style}" if grade else "tint_none"


def _events_card(data: Data) -> None:
    events = find_events(data.today, STALE_S, data.regmap.state_codes, data.regmap.fault_codes)
    with st.container(key="card_events"):
        card_header('<div class="ov-title">이벤트 (최근 하루)</div>', "assets")
        chips = "".join(
            f'<span class="ov-chip"><i>{(events["kind"] == k).sum()}</i>{k}</span>'
            for k in ("경고·고장", "통신", "운전")
        )
        recent = "".join(
            f'<div class="ov-row"><span>{escape(e.detail)}</span>'
            f'<span class="ov-sub">{pd.Timestamp.fromtimestamp(e.ts):%H:%M:%S}</span></div>'
            for e in events.head(2).itertuples()
        ) or '<div class="ov-sub">이벤트가 없습니다.</div>'
        st.html(chips + recent)


def _uptime_card(data: Data, days: list[Day]) -> None:
    total = merge([d.summary for d in days if d.summary])
    limits = data.cfg["home"]["uptime_pct"]
    grade = None if total.availability is None else uptime_grade(total.availability * 100, limits)
    with st.container(key=f"card_uptime_{_tint(grade)}"):
        if grade is None:
            st.html(_headline("가용률", "–", None, "집계할 데이터가 부족합니다."))
            return
        st.html(_headline(
            "가용률", f"{total.availability * 100:.2f} %", grade,
            f"최근 {HISTORY_DAYS}일 중 고장 정지가 아닌 시간",
        ))
        st.altair_chart(uptime_chart(data, days), width="stretch")
        st.html(
            '<div class="ov-legend">'
            f'<i style="background:{RED}"></i>낮음 &lt; {limits["good"]}%'
            f'<i style="background:{BLUE}"></i>양호'
            f'<i style="background:{GREEN}"></i>최적 ≥ {limits["optimal"]}%</div>'
        )


def _energy_card(data: Data, days: list[Day]) -> None:
    value = merge([d.summary for d in days if d.summary]).specific_energy
    grade = value and energy_grade(value, data.cfg["home"]["specific_energy_j_l"])
    with st.container(key=f"card_energy_{_tint(grade)}"):
        if not value:
            card_header(_headline("에너지", "–", None, "토출한 공기가 없습니다."), "energy")
            return
        card_header(_headline(
            "에너지", f"{value:,.1f} J/l", grade, f"최근 {HISTORY_DAYS}일, 공기 1 L당 전력량"
        ), "energy")
        if chart := energy_chart(data, days, 227):
            st.altair_chart(chart, width="stretch")
        else:
            st.html('<div class="ov-sub">하루 기록이 1시간을 넘으면 추이가 표시됩니다.</div>')


def _service_card(data: Data) -> None:
    with st.container(key="card_service"):
        card_header('<div class="ov-title">정비</div>', "service")
        rows = "".join(
            f'<div class="ov-row">{badge(text, style)}'
            f"<b>{sum(x.status == status for x in data.services)}</b></div>"
            for status, text, style in (
                ("future", "정비 예정", "good"), ("due", "정비 도래", "warn"),
                ("overdue", "정비 초과", "bad"),
            )
        )
        st.html(rows)


def render(data: Data) -> None:
    items = data_notices(data) or [("good", "이상 없음", "지금 조치할 항목이 없습니다.")]
    st.html('<div class="ov-notices">' + "".join(
        f'<div class="ov-notice {kind}"><b>{escape(title)}</b><span>{escape(text)}</span></div>'
        for kind, title, text in items
    ) + "</div>")

    days = data.days(HISTORY_DAYS)
    left, center, right = st.columns([1, 2.05, 1])
    with left:
        _events_card(data)
        _uptime_card(data, days)
    with center, st.container(key="card_plant"):
        # st.html은 인라인 SVG를 제거하므로 이미지로 넣는다.
        src = b64encode(plant_svg(data.last, data.regmap).encode()).decode()
        st.html(
            '<div class="ov-title">설비 현황</div>'
            f'<img alt="컴프레서, 리시버 탱크, 공장의 현재 측정값" width="100%" '
            f'src="data:image/svg+xml;base64,{src}">'
        )
    with right:
        _service_card(data)
        _energy_card(data, days)
