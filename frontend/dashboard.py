"""Application state, navigation, filters and view routing."""
from __future__ import annotations
import streamlit as st

from frontend import views
from engine.nasa_cases import CASES
from frontend.integration import BACKEND, PREVIEW, LOCAL, assess
from frontend.records import COLORS, ROOT, SCENARIOS, IMPORTED, HISTORICAL, DEMO, ranked
from frontend.ui import brand, counts, icon, navigate, ranking

PAGES = {
    "Dashboard Overview":     "space_dashboard",
    "Satellite Intelligence": "satellite_alt",
    "Incident Reports":       "article",
    "Image Analysis":         "image_search",
    "AI Text Analysis":       "psychology",
    "Evidence Analysis":      "fact_check",
    "Evidence Fusion":        "merge_type",
    "Damage Assessment":      "emergency",
    "Rescue Priority":        "leaderboard",
    "Interactive Map":        "map",
    "Model Evaluation":       "query_stats",
    "Download Centre":        "file_download",
    "About":                  "info",
}

ALL_LABELS = {
    **{k: f"{k.title()} · Demo" for k in SCENARIOS},
    **{k: f"{name} · Demo" for k, name in IMPORTED.items()},
    **DEMO, **HISTORICAL,
}


def initialize():
    defaults = {
        "runs": {}, "errors": {}, "local_profiles": {}, "active_profile": False, "page": "Dashboard Overview",
        "selected": None, "mode": LOCAL,
        "scenario": "cyclone", "minimum": 0,
        "priorities": [], "areas": [], "revision": 0,
        "sat_before": None, "sat_after": None, "sat_meta": {},
        "incident_reports": [],
        "pipeline_run": None,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def change_context():
    s = st.session_state
    s.sat_before = s.sat_after = s.pipeline_run = None
    s.sat_meta = {}
    s.incident_reports = []
    s.pop("rw_location", None)
    s.minimum = 0
    s.priorities = []
    s.selected = None; s.areas = []; s.revision += 1


def change_models():
    # A model switch must never display/export an earlier profile's scores.
    s = st.session_state
    # Keep each profile separate. Returning to an assessed profile is read-only.
    s.local_profiles[s.active_profile] = {k:v for k,v in s.runs.items() if k[0] == LOCAL}
    s.active_profile = bool(s.advanced_models)
    s.runs = {k:v for k,v in s.runs.items() if k[0] != LOCAL}
    s.runs.update(s.local_profiles.get(s.active_profile, {}))
    s.errors = {k:v for k,v in s.errors.items() if k[0] != LOCAL}
    s.pipeline_run = None
    change_context()


def reset_filters():
    s = st.session_state
    s.minimum = 0; s.priorities = []; s.areas = []; s.revision += 1


def run_assessment():
    s = st.session_state
    key = s.mode, s.scenario
    s.runs.pop(key, None); s.errors.pop(key, None); s.revision += 1
    try:
        s.runs[key] = assess(*key)
    except Exception as exc:
        s.errors[key] = str(exc) or type(exc).__name__


def sidebar():
    s = st.session_state
    with st.sidebar:
        brand()
        with st.expander("Filter locations", icon=":material/tune:"):
            holder = st.container(key="filters")
        st.html('<div class="side-label">Workspace</div>')
        with st.container(gap=None, key="navigation"):
            for name, symbol in PAGES.items():
                if name == "Model Evaluation":
                    st.html('<div class="side-label secondary-label">Insights</div>')
                if name == "Download Centre":
                    st.html('<div class="side-label secondary-label">Export</div>')
                key = "current_page" if name == s.page else "nav_" + symbol
                st.button(name, key=key, icon=f":material/{symbol}:",
                          width="stretch", type="tertiary",
                          on_click=navigate, args=(name,))
        with st.expander("Analysis settings"):
            st.selectbox("Analysis mode", (LOCAL, PREVIEW, BACKEND), key="mode", on_change=change_context,
                         help="Preview uses fixed examples. Backend requires a separate backend.service installation.")
        from engine.encoders import advanced
        if s.mode == LOCAL:
            use_new = st.toggle("DINOv2 Base + BGE Base", value=s.active_profile, key="advanced_models",
                                on_change=change_models,
                                help="Experimental. Each profile keeps separate local results. Run Assessment refreshes them. "
                                     "CLIP and MiniLM take over if the new models cannot load.")
            advanced.set(use_new)
        else:
            advanced.set(False)
        return holder


def header():
    s = st.session_state
    mode_lbl = {PREVIEW: "Simulated preview",
                LOCAL:   "AI · Local analysis",
                BACKEND: "External backend"}[s.mode]
    loc = (CASES[s.scenario][1] if s.scenario in CASES else
           "Vijayawada" if s.scenario in DEMO else "Visakhapatnam")
    with st.container(horizontal=True, vertical_alignment="center", key="topline"):
        # Streamlit reuses the header node. Change its animation only on navigation.
        motion = "dl-page-" + PAGES.get(s.page, "default")
        st.html(f"""<style>
            @keyframes {motion} {{
                from {{opacity:.72;translate:0 8px}}
                to {{opacity:1;translate:0 0}}
            }}
            .heading {{--dl-page:{motion}}}
        </style><div class="heading"><h1>{s.page}</h1>
            <div class="subtitle">{icon("locations",15)}{loc}
            <span class="split">/</span>
            <span class="data-mode">{mode_lbl}</span></div></div>""")
        with st.container(horizontal=True, vertical_alignment="center",
                          width="content", key="actions"):
            opts = tuple(ALL_LABELS) if s.mode == LOCAL else SCENARIOS
            st.selectbox("Scenario", opts,
                         format_func=lambda v: ALL_LABELS.get(v, v.replace("_", " ").title()),
                         label_visibility="collapsed",
                         key="scenario", width=305, icon=":material/cyclone:",
                         on_change=change_context)
            return st.button("▶ Run Assessment", type="primary", key="run")


def controls(holder, rows):
    s = st.session_state
    locs = sorted(r["location"] for r in rows)
    if any(l not in locs for l in s.areas):
        s.areas = []
    with holder:
        st.caption("Applies to the map, ranking and filtered downloads.")
        st.multiselect("Locations", locs, key="areas",
                       placeholder="All locations", label_visibility="collapsed")
        st.multiselect("Priority", list(COLORS), key="priorities",
                       placeholder="All priorities", label_visibility="collapsed")
        st.slider("Min confidence", 0, 100, key="minimum", format="%d%%")
        st.button("Reset Filters", icon=":material/restart_alt:", key="reset",
                  on_click=reset_filters, width="stretch")


def _source_caption(s, rows):
    if s.mode == LOCAL and rows:
        if s.scenario in HISTORICAL:
            src = "NASA Earth Observatory · " + HISTORICAL[s.scenario]
        elif s.scenario in DEMO:
            src = ALL_LABELS[s.scenario]
        elif s.scenario in IMPORTED:
            src = "Imported synthetic grid"
        else:
            src = "CodeNova simulation"
        stamp = rows[0]["assessment_timestamp"][11:19]
        st.caption(f"{src} · {len(rows)} locations · Computed `{stamp}` UTC")
    elif s.mode == PREVIEW:
        st.caption("Simulated preview · Fixed examples only. Select Local Analysis to calculate scores.")
    elif s.mode == BACKEND and rows:
        kinds = ", ".join(sorted({r['data_kind'] for r in rows}))
        st.caption(f"Backend · {kinds}")


def render():
    st.html(ROOT / "assets" / "style.css")
    initialize()
    s = st.session_state
    if s.scenario not in (ALL_LABELS if s.mode == LOCAL else SCENARIOS):
        s.scenario = "cyclone"
        change_context()
    if s.page == "Government Reports":
        s.page = "Incident Reports"
    holder = sidebar()
    clicked = header()
    key = s.mode, s.scenario

    # Auto-run on first load for LOCAL/PREVIEW
    if clicked or (s.mode in (LOCAL, PREVIEW) and
                   key not in s.runs and key not in s.errors):
        with st.spinner("Running AI assessment…"):
            run_assessment()
        if clicked and key in s.runs:
            st.toast("Assessment complete.")

    result = s.runs.get(key)
    rows   = result.rows if result else []
    controls(holder, rows)

    if s.page == "About":
        views.about(); return

    if key in s.errors:
        st.error(f"Assessment failed: {s.errors[key]}")
        st.button("Retry", icon=":material/refresh:", on_click=run_assessment)
        return

    if result is None:
        st.info("Select Run Assessment to load backend results.")
        return

    visible = ranked(rows, s.minimum, s.priorities, s.areas)
    _source_caption(s, rows)
    if len(visible) != len(rows):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"Filters active · {len(visible)} of {len(rows)} locations · minimum confidence {s.minimum}%")
            st.button("Clear filters", key="clear_active", on_click=reset_filters)
    if s.mode == LOCAL:
        if s.get("advanced_models"):
            visual = sorted({r.get("image_method", "unknown") for r in rows})
            reports = sorted({r.get("text_method", "unknown") for r in rows})
            st.caption("Experimental run · " + " / ".join(visual + reports))
        if s.scenario in CASES:
            st.caption("Shared regional imagery and prepared summaries. No verified local damage labels.")
        st.caption("Screening estimates only. Confidence measures evidence support. Verify damage independently.")

    page = s.page
    meta = CASES[s.scenario][2:7] if s.scenario in CASES else None

    if page == "Dashboard Overview":
        views.dashboard_overview(rows, visible, s, meta)

    elif page == "Satellite Intelligence":
        views.satellite_intel(rows, s)

    elif page == "Incident Reports":
        views.incident_reports_page(rows, s)

    elif page == "Image Analysis":
        views.image_analysis_page(rows, s)

    elif page == "AI Text Analysis":
        views.ai_text_analysis_page(rows, s)

    elif page == "Evidence Analysis":
        views.evidence(rows, visible)

    elif page == "Evidence Fusion":
        views.evidence_fusion_page(rows, visible, s)

    elif page == "Damage Assessment":
        views.damage_assessment_page(rows, visible)

    elif page == "Rescue Priority":
        counts(visible)
        views.response_csv(visible, "rank_csv")
        views.rescue_priority_table(rows, visible)
        if st.button("Compare completed scenarios", key="show_comparison"):
            views.comparison()
        views.urgent_queue(rows, visible)

    elif page == "Interactive Map":
        views.map_panel(visible, large=True)
        views.table(visible)
        views.urgent_queue(rows, visible)

    elif page == "Model Evaluation":
        views.evaluation_page(result, s.scenario)

    elif page == "Download Centre":
        views.download_centre(rows, visible, s.scenario, result)
