"""에너지: 전력량, 공기량, CO₂, 비용과 일별 추이."""

import altair as alt
import pandas as pd
import streamlit as st

from pdm.analytics import merge
from pdm.history import Day
from pdm.ui import BLUE, YELLOW, Data, blue_cards, day_axis, energy_chart, finish

PERIODS = {"7일": 7, "30일": 30}


def daily_table(data: Data, days: list[Day]) -> pd.DataFrame:
    """날짜별 집계. 기록이 없는 날은 뺀다. 보고서 화면에서도 쓴다."""
    c = data.cfg["energy"]
    return pd.DataFrame(
        [
            {
                "날짜": data.day_label(d),
                "기록 시간 (h)": s.hours,
                "가용률 (%)": None if s.availability is None else s.availability * 100,
                "전력량 (kWh)": s.energy_kwh,
                "무부하 전력량 (kWh)": s.unload_energy_kwh,
                "토출 공기량 (m³)": s.air_m3,
                "비에너지 (J/l)": s.specific_energy,
                "CO₂ (kg)": s.energy_kwh * c["co2_kg_per_kwh"],
                f"비용 ({c['currency']})": s.energy_kwh * c["cost_per_kwh"],
            }
            for d in days
            if (s := d.summary)
        ]
    )


def _bars(table: pd.DataFrame, labels: list[str], column: str, color: str, every: int) -> alt.Chart:
    return finish(
        alt.Chart(table.rename(columns={"날짜": "day", column: "v"}))
        .mark_bar(color=color, size=12, cornerRadiusEnd=4)
        .encode(
            x=day_axis(labels, every),
            y=alt.Y("v:Q", title=None, axis=alt.Axis(tickCount=4)),
            tooltip=[alt.Tooltip("day:N", title="날짜"),
                     alt.Tooltip("v:Q", title=column, format=",.1f")],
        ),
        170,
    )


def render(data: Data) -> None:
    period = st.segmented_control(
        "기간", list(PERIODS), default="7일", key="energy_period", label_visibility="collapsed"
    ) or "7일"
    days = data.days(PERIODS[period])
    s = merge([d.summary for d in days if d.summary])
    if not s.hours:
        st.info("집계할 데이터가 아직 부족합니다.")
        return

    c = data.cfg["energy"]
    cost, unit = s.energy_kwh * c["cost_per_kwh"], c["currency"]
    per_m3 = f"공기 1 m³당 {cost / s.air_m3:,.1f} {unit}" if s.air_m3 else "토출한 공기 없음"
    blue_cards([
        (f"{s.energy_kwh:,.1f} kWh", "총 전력량",
         f"무부하 {s.unload_energy_kwh:,.1f} kWh ({s.unload_energy_kwh / s.energy_kwh:.1%})"
         if s.energy_kwh else ""),
        (f"{s.air_m3:,.0f} m³", "토출 공기량", f"기록 시간 {s.hours:,.1f} h"),
        (f"{s.energy_kwh * c['co2_kg_per_kwh']:,.1f} kg", "CO₂ 배출량",
         f"임시 계수 {c['co2_kg_per_kwh']} kg/kWh"),
        (f"{cost:,.0f} {unit}", "전기 비용", f"{per_m3}, 임시 단가 {c['cost_per_kwh']} {unit}/kWh"),
    ])

    # 단위가 다른 세 값은 축을 겹치지 않고 같은 날짜 축으로 위아래에 둔다.
    table, labels = daily_table(data, days), [data.day_label(d) for d in days]
    every = 1 if len(days) <= 7 else 5
    with st.container(key="card_daily"):
        for column, color in (("전력량 (kWh)", YELLOW), ("토출 공기량 (m³)", BLUE)):
            st.html(f'<div class="ov-title">일별 {column}</div>')
            st.altair_chart(_bars(table, labels, column, color, every), width="stretch")
        if chart := energy_chart(data, days, 200, every):
            st.html('<div class="ov-title">일별 비에너지 (J/l)</div>')
            st.altair_chart(chart, width="stretch")
    st.dataframe(
        table.iloc[::-1], hide_index=True,
        column_config={
            name: st.column_config.NumberColumn(format="%,.1f") for name in table.columns[1:]
        },
    )
