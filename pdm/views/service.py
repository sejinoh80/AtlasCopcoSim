"""정비: 운전 시간 기준 정비 항목의 상태."""

from html import escape

import streamlit as st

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
