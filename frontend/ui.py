"""Small, themed UI elements common to the Streamlit views."""
from html import escape
from base64 import b64encode
from statistics import mean

import streamlit as st

from frontend.records import COLORS

PATHS = {
    "locations": '<path d="M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="3"/>',
    "critical": '<path d="m10.4 4-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.6-3l-8-14a1.85 1.85 0 0 0-3.2 0ZM12 9v4m0 4h.01"/>',
    "review": '<path d="M10 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5M8 9h3m-3 5h6M18 2v5m0 3h.01"/>',
    "confidence": '<path d="M12 2 4 5v6q0 7 8 11 8-4 8-11V5ZM8.5 12l2.3 2.3 5-5"/>',
    "map": '<path d="m3 5 6-3 6 3 6-3v17l-6 3-6-3-6 3ZM9 2v17m6-14v17"/>',
    "rank": '<path d="M8 6h13M8 12h9M8 18h5M3 6h.01M3 12h.01M3 18h.01"/>',
    "chart": '<path d="M4 4v16h17M8 16v-4m5 4V6m5 10V9"/>',
    "arrow": '<path d="m9 6 6 6-6 6"/>',
    "alert": '<path d="M12 7v6m0 4h.01"/><circle cx="12" cy="12" r="10"/>',
}


def svg_image(svg):
    data = b64encode(svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1).encode()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{data}">'


def icon(name, size=18):
    color = {"critical":"#ff7283", "review":"#fabe60", "confidence":"#85adff",
             "alert":"#ffb064","arrow":"#91a6be"}.get(name, "#39dcc2")
    path = PATHS.get(name, PATHS.get("locations", ""))  # fallback to locations dot
    return svg_image((f'<svg aria-hidden="true" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" '
            f'stroke-linejoin="round">{path}</svg>').replace("currentColor", color))


def brand():
    logo = svg_image("""<svg width="37" height="37" viewBox="0 0 40 40" fill="none">
    <circle cx="20" cy="20" r="16" stroke="#2dd7bf" stroke-width="2.5"/>
    <circle cx="20" cy="20" r="10" stroke="#29bda8" stroke-width="1.5"/>
    <path d="M20 20L30 6A17 17 0 0 1 37 20Z" fill="#36d9bd" opacity=".38"/>
    <path d="M20 1v6M20 33v6M1 20h6M33 20h6M20 20 31 6" stroke="#48e6cc" stroke-width="2.4"/>
    <circle cx="20" cy="20" r="4" fill="#45e7c9"/></svg>""")
    st.html(f"""<div class="brand">{logo}
    <div>DisasterLens <b>AI</b><small>TEAM CODENOVA</small></div></div>""")


def fmt(value):
    return "—" if value is None else f"{value:.1f}".rstrip("0").rstrip(".")


def pill(priority):
    color = COLORS[priority]
    return f'<span class="pill" style="color:{color};background:{color}19">{priority}</span>'


def title(text, glyph, aside=""):
    st.html(f'<div class="panel-title">{icon(glyph)}{escape(text)}<small>{escape(aside)}</small></div>')


def counts(visible):
    confidence = f'{mean(r["confidence"] for r in visible):.0f}%' if visible else "—"
    stats = [
        ("Locations", len(visible), "locations", "#3bdcc4"),
        ("Critical zones", sum(r["priority"] == "Critical" for r in visible), "critical", "#ff7283"),
        ("Needs review", sum(r["review_required"] for r in visible), "review", "#fabe60"),
        ("Avg. confidence", confidence, "confidence", "#85adff"),
    ]
    items = "".join(f'<div class="stat"><div class="stat-icon" style="color:{color};background:{color}16">'
                    f'{icon(glyph, 23)}</div><div><small>{label}</small><strong>{value}</strong></div></div>'
                    for label, value, glyph, color in stats)
    st.html(f'<div class="stat-grid">{items}</div>')


def legend():
    dots = "".join(f'<span><i style="background:{color}"></i>{name}</span>' for name, color in COLORS.items())
    st.html(f'<div class="legend">{dots}</div>')


def navigate(page):
    st.session_state.page = page


def choose(location):
    st.session_state.selected = location
    navigate("Evidence Analysis")


def ranking(rows):
    with st.container(border=True, key="board", gap=None):
        title("Priority ranking", "rank", "SCORE")
        for i, r in enumerate(rows[:7], 1):
            with st.container(key=f"pick_{i}", gap=None):
                name = escape(r["location"])
                color = COLORS[r["priority"]]
                st.html(f"""<div class="rank-line"><span class="rank-num">{i:02}</span>
                    <div class="rank-name">{name}<div class="track"><div style="background:{color};
                    width:{r['priority_score'] or 0}%"></div></div></div>
                    {pill(r['priority'])}<strong>{fmt(r['priority_score'])}</strong>{icon("arrow", 14)}</div>""")
                st.button(f"Inspect {r['location']}", key=f"inspect_{i}", width="stretch",
                          on_click=choose, args=(r["location"],))
        if not rows:
            st.caption("No locations match these filters.")
        st.button("View all rankings", icon=":material/arrow_forward:", icon_position="right",
                  key="all_rankings", width="stretch", on_click=navigate, args=("Rescue Priority",))
