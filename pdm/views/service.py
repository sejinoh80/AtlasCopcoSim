"""정비: 운전 시간 기준 정비 항목의 상태와, 예지보전 모델이 추정한 잔여 수명."""

from datetime import datetime
from html import escape

import streamlit as st

from pdm.diagnosis import FAULTS, hours_text, no_estimate, rul_status
from pdm.ui import Data, badge

STATUS = {"future": ("정비 예정", "good"), "due": ("정비 도래", "warn"), "overdue": ("정비 초과", "bad")}


def render(data: Data) -> None:
    st.html('<div class="ov-counts">' + "".join(
        f'<div class="ov-count">{badge(text, style)}'
        f"<b>{sum(s.status == status for s in data.services)}</b></div>"
        for status, (text, style) in STATUS.items()
    ) + "</div>")

    rows = ""
    for s in data.services:
        text, style = STATUS[s.status]
        used = min(max(1 - s.remaining_h / s.interval_h, 0), 1)
        left = f"{s.remaining_h:,.0f} h 남음" if s.remaining_h > 0 else f"{-s.remaining_h:,.0f} h 지남"
        rows += (
            f"<tr><td><b>{escape(s.name)}</b></td><td>{badge(text, style)}</td><td>{left}</td>"
            f'<td><div class="ov-bar ov-bar-{style}"><i style="width:{used:.0%}"></i></div></td>'
            f"<td>{s.interval_h:,.0f} h</td><td>{s.last_h:,.0f} h</td>"
            f"<td>{s.last_h + s.interval_h:,.0f} h</td></tr>"
        )
    st.html(
        '<table class="ov-table"><thead><tr><th>항목</th><th>상태</th><th>남은 시간</th>'
        "<th>주기 사용</th><th>주기</th><th>마지막 정비</th><th>다음 정비</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )
    st.caption(
        f"현재 운전 시간 {data.last['running_hours']:,.0f} h 기준입니다. 주기와 마지막 정비 시점은 "
        "config/pdm.yaml의 임시값이며, 정비한 뒤에는 last_h를 고쳐야 합니다."
    )

    st.markdown("**상태 기반 예측 (잔여 수명)**")
    rul = rul_status(data.anomaly, data.regmap, float(data.last["ts"]))
    if data.anomaly is None or not data.anomaly.rul_model_name:
        st.caption("탐지기나 RUL 모델이 없어 잔여 수명을 추정하지 않습니다.")
    elif rul is None:
        st.caption("지금 잔여 수명을 추정 중인 고장이 없습니다. 이상 징후가 보이면 여기와 진단 화면에 나타납니다.")
    else:
        st.html(
            '<table class="ov-table"><thead><tr><th>고장</th><th>근거</th><th>잔여 수명</th><th>예측 구간</th>'
            "<th>예상 시점</th></tr></thead><tbody>"
            f"<tr><td><b>{escape(rul.name)}</b></td><td>{escape(rul.target.label)}</td>"
            f"<td>{badge(hours_text(rul.rul_h), 'warn')}</td><td>{rul.lo_h:,.0f} ~ {rul.hi_h:,.0f} h</td>"
            f"<td>{datetime.fromtimestamp(rul.due_ts):%m/%d %H:%M}</td></tr></tbody></table>"
        )
        st.caption("잔여 수명은 컴프레서 기준 시간입니다. 추세와 근거는 진단 화면에서 볼 수 있습니다.")
    if skipped := no_estimate(data.anomaly):
        st.caption(f"{', '.join(FAULTS.get(f, f) for f in skipped)}: 탐지만 하고 잔여 수명은 예측하지 않습니다.")
