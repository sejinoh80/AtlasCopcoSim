"""개요 화면: 알림 카드, 이벤트, 가용률, 설비 그림, 정비, 에너지.

산업용 원격 모니터링 포털의 카드 배치를 참고했다. 로고·상표·장비 사진은 쓰지 않는다.
"""

from base64 import b64encode
from dataclasses import dataclass
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from common.register_map import RegisterMap
from pdm.analytics import (
    ALARM,
    Service,
    Summary,
    bucketize,
    find_events,
    service_status,
    summarize,
)

RED, BLUE, GREEN, ORANGE = "#e5484d", "#2f9bea", "#5bd98a", "#f08c2e"
PIPE_ON, PIPE_OFF = "#0a9bd6", "#4a5f6c"
MUTED = "#a9bac5"
STATE_COLORS = {0: "#8497a3", 1: BLUE, 2: GREEN, 3: ORANGE, 4: "#8497a3", 9: RED}
MIN_HOURS_FOR_STARTS = 1.0  # 이보다 짧은 기록으로는 시간당 기동 횟수를 판단하지 않는다


@dataclass(frozen=True)
class Grade:
    label: str
    style: str  # style.css의 ov-* 이름


def uptime_grade(pct: float, limits: dict) -> Grade:
    if pct >= limits["optimal"]:
        return Grade("최적", "good")
    return Grade("양호", "info") if pct >= limits["good"] else Grade("낮음", "bad")


def energy_grade(j_l: float, limits: dict) -> Grade:
    if j_l <= limits["optimal"]:
        return Grade("최적", "good")
    return Grade("양호", "info") if j_l <= limits["good"] else Grade("높음", "bad")


def notices(
    last: pd.Series, age_s: float, stale_s: float, s: Summary, services: list[Service],
    cfg: dict, fault_codes: dict[int, str],
) -> list[tuple[str, str, str]]:
    """지금 조치가 필요한 항목 (종류, 제목, 설명)을 급한 순서로."""
    result = []
    if code := int(last["fault_code"]):
        result.append(("bad", "경고·고장", f"{fault_codes.get(code, '알 수 없는 코드')} ({code})"))
    if age_s > stale_s:
        result.append(("bad", "데이터 수신 끊김", f"{age_s:.0f}초 동안 새 데이터가 없습니다."))
    for status, kind, title in (("overdue", "bad", "정비 초과"), ("due", "warn", "정비 시기 도래")):
        if names := [x.name for x in services if x.status == status]:
            result.append((kind, title, ", ".join(names)))
    limit = cfg["max_starts_per_hour"]
    if s.hours >= MIN_HOURS_FOR_STARTS and s.starts_per_hour > limit:
        result.append((
            "advice", "기동이 잦습니다",
            f"시간당 {s.starts_per_hour:.1f}회 (기준 {limit}회). 저부하 운전 조건을 확인하세요.",
        ))
    if s.specific_energy and s.specific_energy > cfg["specific_energy_j_l"]["good"]:
        result.append((
            "info", "에너지 효율 개선 여지",
            f"무부하 전력량 {s.unload_energy_kwh:,.1f} kWh, 비에너지 {s.specific_energy:,.0f} J/l",
        ))
    return result or [("good", "이상 없음", "지금 조치할 항목이 없습니다.")]


def _html_notices(items: list[tuple[str, str, str]]) -> str:
    cards = "".join(
        f'<div class="ov-notice {kind}"><b>{escape(title)}</b><span>{escape(text)}</span></div>'
        for kind, title, text in items
    )
    return f'<div class="ov-notices">{cards}</div>'


def _headline(title: str, value: str, grade: Grade | None, note: str) -> str:
    badge = f'<span class="ov-badge ov-{grade.style}">{grade.label}</span>' if grade else ""
    return (
        f'<div class="ov-title">{title}</div><span class="ov-big">{value}</span>{badge}'
        f'<div class="ov-sub">{note}</div>'
    )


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


def _time(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, unit="s", utc=True)


def _x_axis(buckets: pd.DataFrame) -> alt.Axis:
    if buckets["end"].max() - buckets["start"].min() < 600:  # 짧은 구간은 초까지
        return alt.Axis(format="%H:%M:%S", grid=False, tickCount=3)
    return alt.Axis(format="%H:%M", grid=False, tickCount=4)


def uptime_chart(buckets: pd.DataFrame, limits: dict) -> alt.Chart:
    grades = [uptime_grade(v * 100, limits).label for v in buckets["availability"]]
    pad = (buckets["end"] - buckets["start"]) * 0.22
    df = pd.DataFrame(
        {
            "time": _time(buckets["start"]),
            "x1": _time(buckets["start"] + pad),
            "x2": _time(buckets["end"] - pad),
            "pct": buckets["availability"] * 100,
            "zero": 0,
            "grade": grades,
        }
    )
    return (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("x1:T", title=None, axis=_x_axis(buckets)),
            x2="x2:T",
            y=alt.Y("pct:Q", title=None, scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(values=[0, 50, 100], labelExpr="datum.value + '%'")),
            y2="zero:Q",
            color=alt.Color(
                "grade:N", scale=alt.Scale(domain=["낮음", "양호", "최적"], range=[RED, BLUE, GREEN]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("time:T", title="시작", format="%H:%M:%S"),
                alt.Tooltip("pct:Q", title="가용률 (%)", format=".1f"),
                alt.Tooltip("grade:N", title="등급"),
            ],
        )
        .properties(height=170)
        .configure(background="transparent")
    )


def energy_chart(buckets: pd.DataFrame, limits: dict) -> alt.LayerChart | None:
    df = buckets.dropna(subset=["specific_energy"])
    if df.empty:
        return None
    df = pd.DataFrame({"time": _time((df["start"] + df["end"]) / 2), "v": df["specific_energy"]})
    # 기동 직후처럼 토출이 거의 없는 칸은 값이 치솟으므로 축 범위를 제한한다.
    top = min(max(df["v"].max(), limits["good"]) * 1.03, limits["good"] * 1.6)
    bottom = min(df["v"].min(), limits["optimal"]) * 0.95
    x = alt.X("time:T", title=None, axis=_x_axis(buckets))
    y = alt.Y("v:Q", title=None, scale=alt.Scale(domain=[bottom, top], nice=False, zero=False),
              axis=alt.Axis(tickCount=4))
    base = alt.Chart(df)
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["time"], empty=False)
    area = base.mark_area(color=GREEN, opacity=0.15, clip=True).encode(
        x=x, y=y, y2=alt.datum(bottom)
    )
    line = base.mark_line(color=GREEN, strokeWidth=2, clip=True).encode(x=x, y=y)
    rule = base.mark_rule(color="#ffffff").encode(
        x=x,
        opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
        tooltip=[
            alt.Tooltip("time:T", title="시각", format="%H:%M:%S"),
            alt.Tooltip("v:Q", title="비에너지 (J/l)", format=",.0f"),
        ],
    ).add_params(hover)
    marks = pd.DataFrame(
        {"v": [limits["optimal"], limits["good"]],
         "text": [f"최적 ≤ {limits['optimal']}", f"높음 > {limits['good']}"],
         "c": [GREEN, RED]}
    )
    guides = alt.Chart(marks).mark_rule(strokeDash=[6, 4]).encode(
        y=alt.Y("v:Q"), color=alt.Color("c:N", scale=None)
    )
    texts = alt.Chart(marks).mark_text(align="left", dx=4, dy=-7, color=MUTED, fontSize=11).encode(
        x=alt.value(0), y=alt.Y("v:Q"), text="text:N"
    )
    return (area + line + guides + texts + rule).properties(height=227).configure(
        background="transparent"
    )


def render(
    df: pd.DataFrame, now: float, stale_s: float, window_s: float, time_scale: float,
    cfg: dict, regmap: RegisterMap,
) -> None:
    last = df.iloc[-1]
    s = summarize(df, stale_s, time_scale)
    buckets = bucketize(df, stale_s, window_s / 30)
    services = service_status(last["running_hours"], cfg["services"], cfg["service_due_soon_h"])
    events = find_events(df, stale_s, regmap.state_codes, regmap.fault_codes)

    st.html(_html_notices(
        notices(last, now - last["ts"], stale_s, s, services, cfg, regmap.fault_codes)
    ))
    left, center, right = st.columns([1, 2.05, 1])

    with left:
        with st.container(key="card_events"):
            chips = "".join(
                f'<span class="ov-chip"><i>{(events["kind"] == k).sum()}</i>{k}</span>'
                for k in ("경고·고장", "통신", "운전")
            )
            recent = "".join(
                f'<div class="ov-row"><span>{escape(e.detail)}</span>'
                f'<span class="ov-sub">{pd.Timestamp.fromtimestamp(e.ts):%H:%M:%S}</span></div>'
                for e in events.head(3).itertuples()
            ) or '<div class="ov-sub">선택한 구간에 이벤트가 없습니다.</div>'
            st.html(f'<div class="ov-title">이벤트</div>{chips}{recent}')
        with st.container(key="card_uptime"):
            if s.availability is None:
                st.html(_headline("가용률", "–", None, "집계할 데이터가 부족합니다."))
            else:
                pct = s.availability * 100
                grade = uptime_grade(pct, cfg["uptime_pct"])
                st.html(_headline("가용률", f"{pct:.2f} %", grade, "고장 정지가 아닌 시간의 비율"))
                st.altair_chart(uptime_chart(buckets, cfg["uptime_pct"]), width="stretch")
                low, best = cfg["uptime_pct"]["good"], cfg["uptime_pct"]["optimal"]
                st.html(
                    '<div class="ov-legend">'
                    f'<i style="background:{RED}"></i>낮음 &lt; {low}%'
                    f'<i style="background:{BLUE}"></i>양호'
                    f'<i style="background:{GREEN}"></i>최적 ≥ {best}%</div>'
                )

    with center, st.container(key="card_plant"):
        # st.html은 인라인 SVG를 제거하므로 이미지로 넣는다.
        src = b64encode(plant_svg(last, regmap).encode()).decode()
        st.html(
            '<div class="ov-title">설비 현황</div>'
            f'<img alt="컴프레서, 리시버 탱크, 공장의 현재 측정값" width="100%" '
            f'src="data:image/svg+xml;base64,{src}">'
        )

    with right:
        with st.container(key="card_service"):
            rows = "".join(
                f'<div class="ov-row"><span class="ov-badge ov-{style}">{text}</span>'
                f'<b>{sum(x.status == status for x in services)}</b></div>'
                for status, text, style in (
                    ("future", "정비 예정", "good"), ("due", "정비 도래", "warn"),
                    ("overdue", "정비 초과", "bad"),
                )
            )
            nearest = services[0]
            left_h = nearest.remaining_h
            note = f"{left_h:,.0f} h 남음" if left_h > 0 else f"{-left_h:,.0f} h 지남"
            st.html(
                f'<div class="ov-title">정비</div>{rows}'
                f'<div class="ov-sub">가장 급한 항목: {escape(nearest.name)}, {note}</div>'
            )
        with st.container(key="card_energy"):
            if s.specific_energy is None:
                st.html(_headline("에너지", "–", None, "이 구간에 토출한 공기가 없습니다."))
            else:
                grade = energy_grade(s.specific_energy, cfg["specific_energy_j_l"])
                st.html(_headline(
                    "에너지", f"{s.specific_energy:,.1f} J/l", grade, "공기 1 L를 만드는 데 쓴 전력량"
                ))
                if chart := energy_chart(buckets, cfg["specific_energy_j_l"]):
                    st.altair_chart(chart, width="stretch")
