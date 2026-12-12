"""보고서: 일별 집계와 측정 데이터 내려받기."""

import time
from datetime import datetime

import pandas as pd
import streamlit as st

from common.register_map import RegisterMap
from pdm.storage import read_since
from pdm.ui import Data, local_time
from pdm.views.energy import daily_table

REPORT_DAYS = {"최근 7일": 7, "최근 30일": 30}
DATA_WINDOWS = {"최근 1시간": 3600, "최근 24시간": 86400, "최근 7일": 7 * 86400}


def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")  # 엑셀에서 한글이 깨지지 않게 BOM 포함


def measurement_table(df: pd.DataFrame, regmap: RegisterMap) -> pd.DataFrame:
    """측정값을 사람이 읽는 열 이름으로 바꾼다."""
    out = pd.DataFrame({"시각": local_time(df["ts"]).dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]})
    for reg in regmap.registers:
        out[f"{reg.label} ({reg.unit})" if reg.unit else reg.label] = df[reg.name]
    out["운전 상태 이름"] = df["state"].map(regmap.state_codes)
    return out


def render(data: Data) -> None:
    stamp = f"{datetime.now():%Y%m%d_%H%M}"
    left, right = st.columns(2)
    with left, st.container(key="report_daily"):
        st.html(
            '<div class="ov-report"><b>일별 집계 보고서</b>'
            "<span>가용률, 전력량, 공기량, 비에너지, CO₂, 비용을 하루 한 줄로</span></div>"
        )
        period = st.selectbox("기간", list(REPORT_DAYS), key="report_days")
        st.download_button(
            "보고서 내려받기", icon=":material/download:", mime="text/csv", on_click="ignore",
            data=lambda: to_csv(daily_table(data, data.days(REPORT_DAYS[period])).round(3)),
            file_name=f"daily_report_{stamp}.csv",
        )
    with right, st.container(key="report_raw"):
        st.html(
            '<div class="ov-report"><b>측정 데이터</b>'
            "<span>1초 간격으로 저장한 모든 신호. 기간은 실제 시각 기준</span></div>"
        )
        window = st.selectbox("기간", list(DATA_WINDOWS), key="report_window")
        st.download_button(
            "데이터 내려받기", icon=":material/download:", mime="text/csv", on_click="ignore",
            data=lambda: to_csv(measurement_table(
                read_since(data.path, time.time() - DATA_WINDOWS[window]), data.regmap
            )),
            file_name=f"measurements_{stamp}.csv",
        )
    st.caption(
        "CSV 파일로 저장됩니다. CO₂와 비용은 config/pdm.yaml의 임시 계수로 계산합니다."
    )
