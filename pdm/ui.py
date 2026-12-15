"""화면들이 함께 쓰는 데이터 접근, 등급, 색, 그래프 조각."""

import time
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from common.config import ROOT, load_yaml
from common.register_map import RegisterMap
from pdm import diagnosis
from pdm.analytics import Service, Summary, service_status, summarize
from pdm.detector import Results, read_results
from pdm.history import DAY_S, Day, recent_days
from pdm.storage import read_first_ts, read_latest, read_since

RED, BLUE, GREEN, ORANGE, YELLOW = "#e5484d", "#2f9bea", "#5bd98a", "#f08c2e", "#f2b632"
MUTED = "#a9bac5"
STALE_S = 5  # 이보다 긴 공백은 데이터 끊김으로 본다
MIN_HOURS_FOR_STARTS = 1.0  # 이보다 짧은 기록으로는 시간당 기동 횟수를 판단하지 않는다
SUMMARY_COLUMNS = ("ts", "state", "power", "fad")
STATE_STYLES = {0: "info", 1: "info", 2: "good", 3: "warn", 4: "info", 9: "bad"}
GRADE_COLORS = {"낮음": RED, "양호": BLUE, "최적": GREEN}


# --- 데이터 ---------------------------------------------------------------


@st.cache_data(show_spinner="지난 기록을 집계하는 중…", max_entries=500)
def _completed_day(path: str, first_ts: float, start: float, end: float, scale: float):
    """끝난 날의 집계는 바뀌지 않으므로 캐시한다. first_ts는 DB를 새로 만들었을 때를 구분한다."""
    return _summarize_range(path, start, end, scale)


def _summarize_range(path: str, start: float, end: float, scale: float) -> Summary | None:
    df = read_since(path, start, end, SUMMARY_COLUMNS)
    return summarize(df, STALE_S, scale) if len(df) > 1 else None


@dataclass
class Data:
    """한 번의 화면 갱신에 쓰는 데이터. 필요한 것만 읽는다."""

    cfg: dict
    regmap: RegisterMap
    path: Path
    time_scale: float

    @classmethod
    def open(cls, time_scale: float, database: str | None = None) -> "Data":
        """database를 생략하면 config/pdm.yaml의 DB를 연다."""
        cfg = load_yaml("pdm.yaml")
        return cls(cfg, RegisterMap.load(), ROOT / (database or cfg["database"]), time_scale)

    @cached_property
    def last(self) -> pd.Series | None:
        df = read_latest(self.path) if self.path.exists() else pd.DataFrame()
        return None if df.empty else df.iloc[0]

    @property
    def age_s(self) -> float:
        return time.time() - self.last["ts"]

    @property
    def stale(self) -> bool:
        return self.age_s > STALE_S

    @cached_property
    def today(self) -> pd.DataFrame:
        """마지막 측정 이전 하루(컴프레서 기준 24시간)의 측정값."""
        return read_since(self.path, self.last["ts"] - DAY_S / self.time_scale)

    @cached_property
    def today_summary(self) -> Summary:
        return summarize(self.today, STALE_S, self.time_scale)

    def days(self, count: int) -> list[Day]:
        path, first = str(self.path), read_first_ts(self.path)

        def load(start: float, end: float, completed: bool) -> Summary | None:
            if end <= first:
                return None
            if completed:
                return _completed_day(path, first, start, end, self.time_scale)
            return _summarize_range(path, start, end, self.time_scale)

        offset = datetime.now().astimezone().utcoffset().total_seconds()
        return recent_days(count, self.last["ts"], self.time_scale, offset, load)

    @cached_property
    def anomaly(self) -> Results | None:
        """탐지기 결과. 탐지기가 이 DB를 처리한 적이 없으면 None."""
        return read_results(self.path)

    @cached_property
    def services(self) -> list[Service]:
        c = self.cfg["home"]
        return service_status(
            self.last["running_hours"], c["services"], c["service_due_soon_h"]
        )

    def day_label(self, day: Day) -> str:
        if self.time_scale == 1:
            return f"{datetime.fromtimestamp(day.start):%m/%d}"
        return f"{day.ago}일 전" if day.ago else "최근"


def local_time(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(datetime.now().astimezone().tzinfo)


# --- 판정 -----------------------------------------------------------------


@dataclass(frozen=True)
class Grade:
    label: str
    style: str  # style.css의 ov-* 이름


LOW, GOOD, OPTIMAL = Grade("낮음", "bad"), Grade("양호", "info"), Grade("최적", "good")


def uptime_grade(pct: float, limits: dict) -> Grade:
    if pct >= limits["optimal"]:
        return OPTIMAL
    return GOOD if pct >= limits["good"] else LOW


def energy_grade(j_l: float, limits: dict) -> Grade:
    """비에너지는 작을수록 좋다."""
    if j_l <= limits["optimal"]:
        return OPTIMAL
    return GOOD if j_l <= limits["good"] else LOW


def notices(
    last: pd.Series, age_s: float, s: Summary, services: list[Service],
    cfg: dict, fault_codes: dict[int, str],
) -> list[tuple[str, str, str]]:
    """지금 조치가 필요한 항목 (종류, 제목, 설명)을 급한 순서로."""
    result = []
    if code := int(last["fault_code"]):
        result.append(("bad", "경고·고장", f"{fault_codes.get(code, '알 수 없는 코드')} ({code})"))
    if age_s > STALE_S:
        result.append(("bad", "데이터 수신 끊김", f"{age_s:,.0f}초 동안 새 데이터가 없습니다."))
    for status, kind, title in (("overdue", "bad", "정비 초과"), ("due", "warn", "정비 시기 도래")):
        if names := [x.name for x in services if x.status == status]:
            result.append((kind, title, ", ".join(names)))
    limit = cfg["max_starts_per_hour"]
    if s.hours >= MIN_HOURS_FOR_STARTS and s.starts_per_hour > limit:
        result.append((
            "advice", "기동이 잦습니다", f"최근 하루 시간당 {s.starts_per_hour:.1f}회 (기준 {limit}회)"
        ))
    if s.specific_energy and s.specific_energy > cfg["specific_energy_j_l"]["good"]:
        result.append((
            "info", "에너지 효율 개선 여지",
            f"최근 하루 비에너지 {s.specific_energy:,.0f} J/l, 무부하 {s.unload_energy_kwh:,.1f} kWh",
        ))
    return result


def data_notices(data: Data) -> list[tuple[str, str, str]]:
    items = notices(
        data.last, data.age_s, data.today_summary, data.services, data.cfg["home"],
        data.regmap.fault_codes,
    )
    return with_anomaly(items, diagnosis.notices(data.anomaly, data.regmap, data.last["ts"]))


def with_anomaly(items: list[tuple[str, str, str]], anomaly: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """예지보전 이상 징후는 컨트롤러 경고와 데이터 끊김 다음, 정비 안내보다 앞에 둔다."""
    first = {"경고·고장", "데이터 수신 끊김"}
    at = next((i for i, (_, title, _) in enumerate(items) if title not in first), len(items))
    return items[:at] + anomaly + items[at:]


# --- 화면 조각 ------------------------------------------------------------


def badge(text: str, style: str) -> str:
    return f'<span class="ov-badge ov-{style}">{escape(text)}</span>'


def blue_cards(items: list[tuple[str, str, str]]) -> None:
    """파란 지표 카드. items: (값, 이름, 보조 설명)"""
    st.html('<div class="ov-metrics">' + "".join(
        f'<div class="ov-metric"><b>{escape(v)}</b><span>{escape(name)}</span>'
        f'<small>{escape(note)}</small></div>'
        for v, name, note in items
    ) + "</div>")


def open_view(view: str) -> None:
    st.query_params["view"] = view
    st.rerun()


def card_header(html: str, view: str) -> None:
    """카드 제목과 오른쪽 위의 상세 화면 이동 버튼."""
    title, link = st.columns([6, 1])
    title.html(html)
    if link.button("", key=f"open_{view}", icon=":material/open_in_new:", type="tertiary",
                   help="상세 화면 열기"):
        open_view(view)


def finish(chart: alt.Chart | alt.LayerChart, height: int) -> alt.Chart | alt.LayerChart:
    return chart.properties(height=height).configure(background="transparent")


def day_axis(labels: list[str], every: int | None = None) -> alt.X:
    """날짜 칸 축. every가 없으면 처음과 끝만 표시한다."""
    shown = [labels[0], labels[-1]] if every is None else labels[::-1][::every]
    return alt.X(
        "day:N", title=None, sort=None, scale=alt.Scale(domain=labels),
        axis=alt.Axis(values=shown, labelAngle=0, ticks=False, labelOverlap=False),
    )


def _threshold_gradient(limits: dict, top: float, bottom: float) -> alt.Gradient:
    """top~bottom 높이의 도형을 기준값에서 색이 바뀌도록 칠한다."""

    def at(value: float) -> float:
        return min(max((top - value) / (top - bottom), 0.0), 1.0)

    low, best = at(limits["good"]), at(limits["optimal"])
    colors = [(RED, 0.0), (RED, low), (BLUE, low), (BLUE, best), (GREEN, best), (GREEN, 1.0)]
    return alt.Gradient(
        gradient="linear", x1=0, x2=0, y1=0, y2=1,
        stops=[alt.GradientStop(color=c, offset=o) for c, o in colors],
    )


def energy_chart(
    data: Data, days: list[Day], height: int, every: int | None = None
) -> alt.LayerChart | None:
    """일별 비에너지 선. 등급 구간마다 색이 바뀐다."""
    limits = data.cfg["home"]["specific_energy_j_l"]
    labels = [data.day_label(d) for d in days]
    # 기록이 1시간도 안 되는 날은 기동 구간만 있어 값이 치솟으므로 뺀다.
    df = pd.DataFrame(
        [
            {"day": label, "v": d.summary.specific_energy,
             "grade": energy_grade(d.summary.specific_energy, limits).label}
            for d, label in zip(days, labels)
            if d.summary and d.summary.hours >= 1 and d.summary.specific_energy
        ]
    )
    if df.empty:
        return None
    high, low = df["v"].max(), df["v"].min()
    domain = [min(low, limits["optimal"]) * 0.95, max(high, limits["good"]) * 1.05]
    x = day_axis(labels, every)
    y = alt.Y("v:Q", title=None, axis=alt.Axis(tickCount=4),
              scale=alt.Scale(domain=domain, nice=False, zero=False))
    base = alt.Chart(df)
    layers = []
    if high - low > 1e-6:
        layers += [
            base.mark_area(
                color=_threshold_gradient(limits, high, domain[0]), opacity=0.18,
                interpolate="monotone",
            ).encode(x=x, y=y, y2=alt.datum(domain[0])),
            base.mark_line(
                color=_threshold_gradient(limits, high, low), strokeWidth=2, interpolate="monotone"
            ).encode(x=x, y=y),
        ]
    layers.append(
        base.mark_point(filled=True, size=45, opacity=1).encode(
            x=x, y=y,
            color=alt.Color("grade:N", legend=None, scale=alt.Scale(
                domain=list(GRADE_COLORS), range=list(GRADE_COLORS.values()))),
            tooltip=[alt.Tooltip("day:N", title="날짜"),
                     alt.Tooltip("v:Q", title="비에너지 (J/l)", format=",.1f"),
                     alt.Tooltip("grade:N", title="등급")],
        )
    )
    marks = pd.DataFrame({
        "v": [limits["optimal"], limits["good"]],
        "text": [f"최적 ≤ {limits['optimal']}", f"낮음 > {limits['good']}"],
        "c": [GREEN, RED],
    })
    guide = alt.Chart(marks)
    layers += [
        guide.mark_rule(strokeDash=[6, 4], opacity=0.7).encode(
            y="v:Q", color=alt.Color("c:N", scale=None)),
        guide.mark_text(align="left", dx=4, dy=-7, color=MUTED, fontSize=11).encode(
            x=alt.value(0), y="v:Q", text="text:N"),
    ]
    return finish(alt.layer(*layers).resolve_scale(color="independent"), height)
