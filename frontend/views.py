"""Dashboard views. Each uses a saved assessment, never a service call."""
from html import escape
import io
import warnings

import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from frontend.geo import show_map
from engine.nasa_cases import CASES, source as nasa_source
from frontend.integration import PREVIEW, LOCAL, experiment
from frontend.records import DEMO, HISTORICAL, IMPORTED, modality_ranks, COLORS, METHODS, METRICS, csv_bytes, exports, local_path, ranked, urgent
from frontend.ui import choose, fmt, icon, legend, navigate, pill, ranking, title

import numpy as np
from PIL import Image as _PIL


def download(rows, kind="Filtered"):
    state = st.session_state
    mode = "preview" if state.mode == PREVIEW else "local" if state.mode == LOCAL else "backend"
    st.download_button(f"{kind} CSV", csv_bytes(rows),
                       f"disasterlens_{state.scenario}_{mode}_{kind.lower()}.csv",
                       mime="text/csv", icon=":material/download:", on_click="ignore", width="stretch",
                       key=f"download_{kind}")


def table(rows):
    if not rows:
        st.info("No matching locations. Lower minimum confidence or reset filters.")
        return
    frame = pd.DataFrame([{
        "Rank": n, "Location": r["location"], "Priority": r["priority"],
        "Score": r["priority_score"], "Confidence": r["confidence"],
        "Conflict": "Yes" if r["conflict"] else "No",
        "Review": "Required" if r["review_required"] else "—",
    } for n, r in enumerate(rows, 1)])
    st.caption("Select a row to inspect evidence. The offline table follows the map filters.")
    key = f"locations_{st.session_state.revision}"
    event = st.dataframe(frame, key=key, hide_index=True, selection_mode="single-row",
                         width="stretch", on_select="rerun", placeholder="—",
                         column_config={"Confidence": st.column_config.NumberColumn(format="%.1f%%"),
                                        "Score": st.column_config.NumberColumn(format="%.1f")})
    if event.selection.rows:
        choose(rows[event.selection.rows[0]]["location"])
        st.session_state.revision += 1
        st.rerun()


def coordinate_map(rows, large):
    """Offline geographic scatter for regions without a bundled basemap."""
    points = go.Scatter(
        x=[r["longitude"] for r in rows], y=[r["latitude"] for r in rows],
        mode="markers+text", text=[str(i) for i in range(1, len(rows)+1)],
        textposition="middle center", textfont=dict(color="#07131e", size=12),
        marker=dict(color=[COLORS[r["priority"]] for r in rows], size=24, line=dict(color="white", width=1)),
        customdata=[[r["location"], r["priority"], r["confidence"]] for r in rows],
        hovertemplate="%{customdata[0]} · %{customdata[1]}<br>Support %{customdata[2]:.1f}%"
                      "<br>%{y:.4f}° N, %{x:.4f}° E<extra></extra>")
    fig = go.Figure(points)
    fig.update_layout(height=480 if large else 335, margin=dict(l=8,r=10,t=15,b=10),
                      clickmode="event+select", dragmode="pan")
    lat = np.mean([r["latitude"] for r in rows])
    fig.update_xaxes(title="Longitude (°E)", tickformat=".3f", gridcolor="#29455e")
    fig.update_yaxes(title="Latitude (°N)", tickformat=".3f", gridcolor="#29455e",
                     scaleanchor="x", scaleratio=1 / np.cos(np.radians(lat)))
    event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points",
                            key=f"offline_geo_{large}_{st.session_state.revision}")
    if event.selection.points:
        return rows[event.selection.points[0]["point_index"]]["location"]
    return None


def map_panel(rows, large=False):
    with st.container(border=True, key="map_card", gap="small"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title("Priority map", "map")
            if not large:
                st.button("Expand", icon=":material/open_in_full:", key="expand",
                          on_click=navigate, args=("Interactive Map",), type="tertiary")
            else:
                st.button("Dashboard Overview", icon=":material/grid_view:", type="tertiary",
                          on_click=navigate, args=("Dashboard Overview",))
        if rows:
            try:
                if rows[0]["scenario_id"] in (*DEMO, *HISTORICAL):
                    selected = coordinate_map(rows, large)
                else:
                    selected = show_map(rows, f"map{st.session_state.revision}_{large}", 535 if large else 380)
            except Exception as exc:
                st.warning(f"Map unavailable ({exc}). Use the location table below.")
            else:
                if selected:
                    choose(selected)
                    st.session_state.revision += 1
                    st.rerun()
        else:
            st.info("No locations match these filters. Try Reset Filters.")
        legend()
        if rows and rows[0]["scenario_id"] in (*DEMO, *HISTORICAL):
            st.caption("Offline coordinate map · Select a numbered point to inspect its evidence. Numbers follow the filtered list.")
        else:
            st.caption("Approximate demo coordinates · © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) · ODbL")


def urgent_queue(rows, visible):
    important = [r for r in ranked(rows) if urgent(r)]
    if not important:
        return
    with st.container(border=True, key="urgent"):
        title("Urgent reports", "alert", f"{len(important)}  ·  All filters bypassed")
        for r in important:
            tag = "Outside filters" if r not in visible else f"{fmt(r['confidence'])}% confidence"
            with st.container(horizontal=True, vertical_alignment="center"):
                st.html(f"""<div class="notice"><b>{escape(r['location'])}</b>
                      <span>Report {fmt(r['text_score'])}/100 &nbsp; · &nbsp; {tag}</span>
                      <p>{escape(r['report'])}</p></div>""")
                st.button("Inspect", icon=":material/arrow_forward:", icon_position="right",
                          key=f"urgent_{r['location']}", on_click=choose, args=(r["location"],))


def evidence_picture(path, label):
    st.markdown(f"**{label}**")
    if not path:
        st.info("No image provided.")
        return
    try:
        file = local_path(path)
        if not file or not file.is_file():
            raise OSError
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(file) as image:
                image.thumbnail((1300, 900))
                st.image(image.convert("RGB"), width="stretch")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        st.warning("Image unavailable. Check the file path and image format.")


def score_breakdown(row):
    if row.get("image_weight") is None:
        return
    def term(key, name):
        score = row[key + "_score"]
        if score is None:
            return f"{name} unavailable"
        return (f"{name} {score:.1f} × {row[key + '_weight']:.1%} "
                f"= {row[key + '_contribution']:.1f} pts")
    st.markdown(f"**{term('image','Image')}**  ·  **{term('text','Report')}**")
    if row["disagreement"] is not None:
        st.caption(f"Gap {row['disagreement']:.1f} pts · Weights follow relative source quality. "
                   "The weighted points add up to the priority score before rounding.")
    else:
        st.caption("Missing evidence requires review. Only usable inputs contribute.")


def evidence(rows, visible):
    if not rows:
        st.info("No location records are available.")
        return
    state = st.session_state
    options = [r["location"] for r in ranked(rows)]
    if state.selected not in options:
        state.selected = options[0]
    def select():
        state.selected = state.evidence_location
    state.evidence_location = state.selected
    st.selectbox("Evidence location", options, key="evidence_location", on_change=select,
                 icon=":material/location_on:")
    r = next(r for r in rows if r["location"] == state.selected)
    if r not in visible:
        st.info("This location is outside the current map and ranking filters.")
    with st.container(border=True):
        status = "Simulated preview" if state.mode == PREVIEW else f"{state.mode} · {r['data_kind']} inputs"
        st.html(f"""<div class="location-title">{escape(r['location'])} {pill(r['priority'])}</div>
           <div class="muted">{status} &nbsp; · &nbsp; Approx. {r['latitude']:.4f}°, {r['longitude']:.4f}°
            &nbsp; · &nbsp; {escape(r['assessment_timestamp'])}</div>""")
        measures = st.columns(4)
        for col, (label, value) in zip(measures, (
            ("Priority score", fmt(r["priority_score"])), ("Confidence", f"{fmt(r['confidence'])}%"),
            ("Image contribution", fmt(r["image_contribution"])),
            ("Report contribution", fmt(r["text_contribution"])))):
            col.metric(label, value + (" pts" if "contribution" in label and value != "—" else ""))
        score_breakdown(r)
        with st.expander("Model details and uncertainty", expanded=state.mode == PREVIEW):
            st.text(r["explanation"])
        flags = []
        if r["conflict"]:
            flags.append("Sources disagree")
        if urgent(r):
            flags.append("Urgent report")
        if r["text_score"] is None or r["image_score"] is None:
            flags.append("Incomplete evidence")
        if r["review_required"]:
            st.warning("Review required" + (" · " + " · ".join(flags) if flags else ""))
        else:
            st.caption("No review flag returned." if not flags else " · ".join(flags))
    left, right = st.columns([1.6, 1])
    with left, st.container(border=True):
        title("Image evidence", "map", f"Score  {fmt(r['image_score'])}")
        before, after = st.columns(2)
        with before:
            evidence_picture(r["before_image_path"], "Before")
        with after:
            evidence_picture(r["image_path"], "After")
        st.caption(r["image_source"] or "No image source supplied.")
        if r["image_score"] is None:
            st.caption("Image score unavailable.")
    with right, st.container(border=True):
        title("Incident report", "review", f"Score  {fmt(r['text_score'])}")
        st.text(r["report"] or "No incident report provided.")
        st.caption(r["report_source"] or "No report source supplied.")
        if r["text_score"] is None:
            st.caption("Report score unavailable.")
    if r["conflict"]:
        stronger = "report" if r["text_score"] > r["image_score"] else "image"
        st.warning(f"The {stronger} score is higher. Visual change and reported urgency measure different things. "
                   "The gap reduces support and triggers human review. Check dates, location and visibility before acting.")
    if state.mode == LOCAL:
        if r["scenario_id"] in HISTORICAL:
            st.caption(f"[NASA Earth Observatory · regional imagery and credits]({nasa_source(r['scenario_id'])})")
        sandbox(r, rows)
    st.button("Compare priority rankings", on_click=navigate, args=("Rescue Priority",))
    st.button("Return to map", icon=":material/map:", on_click=navigate, args=("Interactive Map",))


def sandbox(row, rows):
    key = f"{row['scenario_id']}_{row['location']}"
    with st.expander("Try a different report or image pair", icon=":material/science:"):
        st.caption("Private trial only. The saved run, exports and reference comparison stay unchanged. "
                   "Use simulated inputs. Clear the report to test missing text.")
        with st.form("trial_" + key):
            report = st.text_area("Trial report", value=row["report"] or "", key="report_" + key,
                                  max_chars=4000)
            st.caption("Optional aligned image pair · Matching dimensions · Up to 4 megapixels per image")
            left,right = st.columns(2)
            before = left.file_uploader("Before image", type=["png","jpg","jpeg"], key="before_"+key)
            after = right.file_uploader("After image", type=["png","jpg","jpeg"], key="after_"+key)
            submitted = st.form_submit_button("Compare trial", type="primary")
        if not submitted:
            return
        if (before is None) != (after is None):
            st.warning("Supply both images or leave both blank to reuse the current pair.")
            return
        if before is not None:
            b, a = _read_upload(before), _read_upload(after)
            if b is None or a is None:
                return
            if b.size != a.size:
                st.warning("Use two images of matching dimensions.")
                return
        try:
            trial = experiment(row, report.strip() or None, before, after)
        except (Image.DecompressionBombError, OSError, ValueError):
            st.warning("Unable to process those inputs. Check the files and try again.")
            return
        trial_rows = ranked([dict(r, **trial) if r == row else r for r in rows])
        trial_rank = next(i for i,r in enumerate(trial_rows,1) if r["location"]==row["location"])
        st.subheader("Trial result")
        st.write(f"**{trial['priority']}** · Score {fmt(trial['priority_score'])} · "
                 f"Confidence {fmt(trial['confidence'])}% · Unfiltered position {trial_rank} of {len(rows)}")
        st.write(f"Image {fmt(trial['image_contribution'])} pts · Report {fmt(trial['text_contribution'])} pts")
        st.text(trial["explanation"])


def chart_layout(fig, height):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=5, r=20, t=12, b=5), font=dict(color="#b9c9dc"),
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor="#27394f")
    fig.update_yaxes(gridcolor="#27394f", automargin=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, theme=None)


def distribution(visible):
    if not visible:
        return
    with st.container(border=True):
        title("Priority distribution", "chart", "Filtered locations")
        counts = [sum(r["priority"] == name for r in visible) for name in COLORS]
        chart = go.Figure(go.Bar(x=list(COLORS), y=counts, marker_color=list(COLORS.values()),
                                 width=.52, text=counts, textposition="outside", cliponaxis=False))
        chart.update_yaxes(dtick=1, range=[0, max(counts) + 1])
        chart_layout(chart, 230)


def comparison():
    state = st.session_state
    runs = {sid: run.rows for (mode, sid), run in state.runs.items() if mode == state.mode and run.rows}
    with st.container(border=True):
        title("Compare completed scenarios", "chart", "Unfiltered")
        if len(runs) < 2:
            st.caption("Complete another scenario in this mode to compare location ranks and priority scores.")
            return
        locations = sorted({r["location"] for rows in runs.values() for r in rows})
        frame = pd.DataFrame({"Location": locations})
        fig = go.Figure()
        palette = ("#36d7bd", "#88aaff", "#ffac6a", "#e889c0", "#abdb81", "#f0de8b", "#9cc5e0", "#ab89ee", "#e76469", "#59e4ff")
        for (sid, rows), color in zip(runs.items(), palette):
            scores = {r["location"]: r["priority_score"] for r in rows}
            ranks = {r["location"]: f"#{i} · {fmt(r['priority_score'])}" if r["priority_score"] is not None
                     else "Unassessed" for i, r in enumerate(ranked(rows), 1)}
            label = sid.replace("_"," ").title()
            frame[label] = [ranks.get(name, "Missing") for name in locations]
            fig.add_bar(name=label, x=[scores.get(name) for name in locations],
                        y=locations, orientation="h", marker_color=color)
        fig.update_xaxes(range=[0, 100], title="Priority score")
        chart_layout(fig, max(385, len(locations)*40))
        st.dataframe(frame, hide_index=True, width="stretch")


def conflicts(rows, visible):
    flagged = [r for r in ranked(rows) if r["conflict"]]
    st.caption("All disagreements in this scenario remain visible. The demo flags gaps of 35 points or more.")
    if not flagged:
        st.info("No conflicts flagged in this assessment.")
    for r in flagged:
        with st.container(border=True):
            title(r["location"], "alert", "Outside filters" if r not in visible else r["priority"])
            for col, label, name in zip(st.columns(4), ("Image", "Report", "Gap", "Confidence"),
                                        ("image_score", "text_score", None, "confidence")):
                value = r[name] if name else abs(r["image_score"] - r["text_score"])
                col.metric(label, fmt(value) + ("%" if name == "confidence" else " pts"))
            st.text(r["explanation"])
            st.button("Inspect evidence", key=f"conflict_{r['location']}", on_click=choose, args=(r["location"],))


def evaluation(result):
    metrics = result.metrics
    if not metrics:
        st.subheader("Evaluation pending")
        st.write("Comparable labelled cases are needed for image-only, text-only and fused precision, recall and F1.")
        if result.evaluation_error:
            st.warning(result.evaluation_error)
        if st.session_state.mode == PREVIEW:
            st.caption("The preview contains simulated display records only. It has no reference labels.")
        return
    st.subheader("Demo reference comparison")
    st.text(f"{metrics['n']} of {len(result.rows)} locations · {len(result.rows)-metrics['n']} excluded · {metrics['reference_type']} · Positive class {metrics['positive_class']}")
    if st.session_state.mode == LOCAL:
        st.caption("Only labelled locations with two usable inputs are compared. Synthetic examples share scene templates. These scores do not measure real-world accuracy.")
    frame = pd.DataFrame([{"Method": name, **{k.title(): metrics[key][k] for k in METRICS},
                           **{k.upper(): metrics[key][k] for k in ("tp","fp","fn","tn") if k in metrics[key]}}
                          for key, name in METHODS.items()])
    st.dataframe(frame, hide_index=True, placeholder="Undefined", width="stretch",
                 column_config={k.title(): st.column_config.NumberColumn(format="%.3f") for k in METRICS})
    if "matched_labels" in metrics:
        st.caption("High or Critical starts at 60 points. TP and TN count correct positives and negatives. "
                   "FP counts false alarms and FN counts missed positives. Filters do not affect evaluation.")
        agreement = metrics.get("rank_agreement")
        if agreement and agreement["compared"]:
            st.markdown(f"**Ranking agreement · {agreement['fraction']:.1%}**")
            st.caption(f"Fusion placed {agreement['agreed']} of {agreement['compared']} comparable pairs in "
                       "the same order as the synthetic reference scores. Tied pairs are excluded.")
        st.subheader("Results by location")
        audit = []
        for row in ranked(result.rows):
            label = metrics["matched_labels"].get(row["location"])
            predicted = row["priority_score"]
            outcome = ("Excluded" if label is None else "Match" if (predicted >= 60) == label
                       else "Missed high priority" if label else "False alarm")
            if label is None:
                outcome = metrics.get("exclusions", {}).get(row["location"], "Excluded")
            ref = "—" if label is None else "High / Critical" if label else "Below High"
            audit.append({"Location":row["location"], "Reference":ref, "Fused":row["priority"],
                          "Result":outcome, "Score":predicted})
        st.dataframe(pd.DataFrame(audit), hide_index=True, width="stretch", placeholder="—",
                     column_config={"Score":st.column_config.NumberColumn(format="%.1f")})
        st.caption("Excluded rows lack a reference label or one of the two scores.")
        missed = [r["Location"] for r in audit if r["Result"] in ("Missed high priority", "False alarm")]
        if missed:
            name = st.selectbox("Review a mismatch", missed)
            st.button("Inspect model error", on_click=choose, args=(name,))

    chart = go.Figure()
    for metric, color in zip(METRICS, ("#48dbbf", "#8aabfc", "#ffbd67")):
        chart.add_bar(name=metric.title(), x=frame["Method"], y=frame[metric.title()], marker_color=color)
    chart.update_yaxes(range=[0, 1])
    chart_layout(chart, 310)
    st.caption("All methods use the same labelled cases with both sources. Undefined values are left blank. "
               "Reference labels are for evaluation only. Results on a small set may not generalize.")


def reports(rows, visible):
    st.caption("Filtered CSV follows the ranked table. Full, Critical and Conflict use the complete scenario.")
    for col, (kind, subset) in zip(st.columns(4), exports(rows, visible).items()):
        with col, st.container(border=True):
            st.metric(f"{kind} rows", len(subset))
            download(subset, kind)
    st.caption("Each CSV includes both sources, scores, review flags and UTC timestamps. Empty fields indicate missing values.")
    table(visible)


def about():
    st.subheader("DisasterLens AI")
    st.write("Team CodeNova · IGNITE 2026 · Hard Problem 04")
    st.write("This research prototype explores damage prioritization in simulated and historical cases. "
             "Use it for demonstration only. It does not provide emergency guidance.")
    st.markdown("""#### How to read an assessment
- **Local Analysis** offers seven simulations and three historical cases. Vijayawada is an illustrative flood exercise. NASA images provide regional context, with visual support capped at 0.25. Cyclone, flood and landslide use aligned diagrams. Port cyclone, flash flood and cloud cover use the imported 18-zone grid.
- Aligned images use the fraction of pixels changing by more than 35 intensity levels, scaled by 1,500 and capped at 100. Imported scenes use RGB histogram distance times 225, capped at 100. Colour change is a proxy and can reflect lighting or different buildings. Bright haze can exclude a scene.
- Local runs use CLIP or DINOv2 features alongside colour differences and MiniLM or BGE passage embeddings alongside a lexical classifier. Missing encoders activate labelled colour or TF-IDF fallbacks. The report classifiers use only 32 scripted examples.
- Local confidence is (100 minus the score gap) times the weaker support factor, 40 for one input or 0 for neither. Agreement can still be wrong. SQLite stores a snapshot per run. Changing filters reuses it.
- **Development Preview** displays scripted records and reusable simulated diagrams. Coordinates are approximate. No model runs in this mode.
- **External backend** optionally connects to a separate backend.service installation. Outputs are estimates. Check the evidence and source labels before interpreting a score.
- Local fusion normalizes the two support factors to obtain weights. Each contribution is shown in points. Critical starts at 80, High at 60 and Moderate at 35. Lower scores are Low.
- An absolute gap of **35 points** or more flags conflicting evidence. Report scores of **80 or higher** always enter the urgent review list.
- With one input, that source carries the score alone and requires review at lower confidence. With neither, the location is **Unassessed** with zero confidence. Missing evidence cannot establish safety.
- Confidence is a heuristic. The mean includes zero for unassessed locations. The preview numbers illustrate the interface. Reference labels stay separate from inference.
- Maps, rankings and the filtered CSV follow the same filters. Comparisons, urgent reports, conflicts, evaluation and full downloads cover complete assessments.
""")
    st.caption("Local cartography © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) "
               "under ODbL. Leaflet 1.9.4 · Folium. Team CodeNova created the simulated scenes and reports.")


def _load_rgb(path_str):
    """Load an image from a local project-relative path, return RGB numpy array."""
    file = local_path(path_str)
    if not file or not file.is_file():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("error", _PIL.DecompressionBombWarning)
        try:
            with _PIL.open(file) as im:
                # Downsample to max 1200px on longest side to keep UI fast
                im.thumbnail((1200, 1200))
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception:
            return None


def _heatmap_image(before_arr, after_arr):
    """Return a colour-coded change heatmap PIL image (pure NumPy, fast)."""
    # Align sizes
    if before_arr.shape != after_arr.shape:
        nh = min(before_arr.shape[0], after_arr.shape[0])
        nw = min(before_arr.shape[1], after_arr.shape[1])
        before_arr = before_arr[:nh, :nw]
        after_arr  = after_arr[:nh, :nw]
    diff = np.abs(before_arr.astype(np.int16) - after_arr.astype(np.int16)).mean(axis=2).astype(np.float32)
    norm = np.clip(diff / 80.0, 0, 1)  # 0=no change, 1=max change
    # HSV: hue goes 0.33 (green) → 0.0 (red) as norm increases, s=0.85, v=0.9
    s, v = 0.85, 0.9
    hue = (1.0 - norm) * 0.33
    h6 = hue * 6.0
    hi = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = np.full_like(norm, v * (1.0 - s))
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    vv = np.full_like(norm, v)
    Rs = [vv, q,  p,  p,  t,  vv]
    Gs = [t,  vv, vv, q,  p,  p ]
    Bs = [p,  p,  t,  vv, vv, q ]
    R = np.zeros_like(norm)
    G = np.zeros_like(norm)
    B = np.zeros_like(norm)
    for idx in range(6):
        m = (hi == idx)
        R[m] = Rs[idx][m]
        G[m] = Gs[idx][m]
        B[m] = Bs[idx][m]
    rgb = np.stack([R, G, B], axis=2)
    return _PIL.fromarray((rgb * 255).clip(0, 255).astype(np.uint8), "RGB")


def satellite_analysis(rows, is_historical):
    """Satellite Analysis page – before/after comparison + change heatmap."""
    # --- pick which record to show (first one with both images) ---
    candidate = next((r for r in rows if r.get("before_image_path") and r.get("image_path")), None)
    if not rows:
        st.info("Run an assessment first.")
        return

    if is_historical:
        st.info(
            "\U0001f6f0\ufe0f **Pakistan Floods 2022 – Historical NASA Imagery**  \n"
            "Source: NASA Earth Observatory · OLI on Landsat 8/9 · August 4 & August 28 2022  \n"
            "These images show the Sindh–Balochistan region. They are **not** Visakhapatnam."
        )
    else:
        st.caption("Simulated diagnostic images · CodeNova synthetic scenes")

    # Scenario summary metrics
    if rows:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Locations assessed", len(rows))
        col2.metric("Critical", sum(1 for r in rows if r["priority"] == "Critical"))
        col3.metric("High", sum(1 for r in rows if r["priority"] == "High"))
        col4.metric("Conflicts", sum(1 for r in rows if r["conflict"]))

    if not candidate:
        st.warning("No image pair found in this scenario.")
        return

    # --- location selector ---
    image_rows = [r for r in rows if r.get("before_image_path") and r.get("image_path")]
    location_names = [r["location"] for r in image_rows]
    chosen_name = st.selectbox("Select location", location_names, icon=":material/location_on:")
    r = next(r for r in image_rows if r["location"] == chosen_name)

    before_arr = _load_rgb(r["before_image_path"])
    after_arr  = _load_rgb(r["image_path"])

    # --- side-by-side comparison ---
    with st.container(border=True):
        title("Before / After comparison", "compare_arrows",
              f"Image score: {fmt(r['image_score'])}")
        left, right = st.columns(2)
        with left:
            st.markdown("**Before**")
            if before_arr is not None:
                st.image(before_arr, width="stretch")
            else:
                st.warning("Before image unavailable.")
            st.caption(r.get("image_source") or "")
        with right:
            st.markdown("**After**")
            if after_arr is not None:
                st.image(after_arr, width="stretch")
            else:
                st.warning("After image unavailable.")
            st.caption(r.get("image_source") or "")

    # --- change heatmap ---
    if before_arr is not None and after_arr is not None:
        with st.container(border=True):
            title("Change heatmap", "thermostat", "Green = no change · Red = high change")
            try:
                heatmap = _heatmap_image(before_arr, after_arr)
                st.image(heatmap, width="stretch")
                # Changed-pixel percentage (threshold 35)
                aligned_b = before_arr[:min(before_arr.shape[0], after_arr.shape[0]),
                                       :min(before_arr.shape[1], after_arr.shape[1])]
                aligned_a = after_arr[:aligned_b.shape[0], :aligned_b.shape[1]]
                diff = np.abs(aligned_b.astype(np.int16) - aligned_a.astype(np.int16)).mean(axis=2)
                pct_changed = float((diff > 35).mean()) * 100
                st.caption(
                    f"Estimated visual change: **{pct_changed:.1f}%** of pixels changed by more than 35 intensity levels. "
                    "Visual change is a proxy. Clouds, lighting and seasonal variation also affect this value."
                )
                if pct_changed > 50:
                    st.warning("⚠️ Large visual change detected. Manual inspection recommended.")
            except Exception as exc:
                st.warning(f"Heatmap generation failed ({exc}).")

    # --- fusion summary for this location ---
    with st.container(border=True):
        title("Fusion summary", "merge_type", r["priority"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Image score", fmt(r["image_score"]))
        c2.metric("Text score",  fmt(r["text_score"]))
        c3.metric("Final score", fmt(r["priority_score"]))
        c4.metric("Confidence",  f"{fmt(r['confidence'])}%")
        st.text(r["explanation"])
        if r["conflict"]:
            st.error("⚠️ Conflicting evidence – flagged for human review.")
        if r["review_required"]:
            st.warning("Human review required.")

    if is_historical:
        st.caption(
            "Attribution: NASA Earth Observatory images by Lauren Dauphin, using Landsat data "
            "from the U.S. Geological Survey. Story by Sara E. Pratt. "
            "Source: https://science.nasa.gov/earth/earth-observatory/devastating-floods-in-pakistan-150279/"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# SATELLITE INTEL PAGE  (replaces old satellite_analysis)
# ═══════════════════════════════════════════════════════════════════════════════

def nasa_pair(rows, sid):
    label, _, _, _, before, after, _, sensor, _ = CASES[sid]
    st.subheader(label)
    st.caption(sensor)
    for column, field, stage, date in zip(st.columns(2), ("before_image_path", "image_path"),
                                          ("Before", "After"), (before, after)):
        with column:
            evidence_picture(rows[0][field], f"{stage} · {date}")
    st.caption(f"[NASA Earth Observatory · source and image credits]({nasa_source(sid)}) · "
               "Regional observations. Reports are prepared summaries. Scores are unverified.")


_NASA_PAIR_PATHS = (
    ("india_fani", "assets/scenes/fani_before.jpg", "assets/scenes/fani_after.jpg"),
    ("japan_hokkaido", "assets/scenes/hokkaido_before.jpg", "assets/scenes/hokkaido_after.jpg"),
    ("pakistan_floods", "assets/scenes/pakistan_before.jpg", "assets/scenes/pakistan_after.jpg"),
)


def _cached_gibs_pairs():
    """Return matching cached NASA GIBS before/after PNG pairs on disk."""
    import re
    from engine.satellite import CACHE_DIR
    pat = re.compile(r"^geo2_(.+)_(\d{4}-\d{2}-\d{2})_(\d+_\d+_\d+_\d+x\d+)\.png$")
    groups = {}
    if CACHE_DIR.is_dir():
        for path in sorted(CACHE_DIR.glob("geo2_*.png")):
            m = pat.match(path.name)
            if m:
                groups.setdefault((m.group(1), m.group(3)), []).append((m.group(2), path))
    pairs = []
    for (layer, grid), items in sorted(groups.items()):
        items.sort()
        if len(items) >= 2:
            (d1, p1), (d2, p2) = items[0], items[-1]
            if d1 < d2:
                pairs.append((f"{layer} · {d1} → {d2}", layer, grid, d1, d2, p1, p2))
    return pairs


def _load_nasa_to_state(sid, state):
    _, before_rel, after_rel = next(p for p in _NASA_PAIR_PATHS if p[0] == sid)
    label, _, lat, lon, bd, ad, _, sensor, _ = CASES[sid]
    imgs = []
    for rel in (before_rel, after_rel):
        path = local_path(rel)
        with _PIL.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((1600, 1600))
            imgs.append(im.copy())
    state.sat_before, state.sat_after = imgs
    state.sat_meta = {
        "before_source": f"NASA Earth Observatory ({label})",
        "after_source": f"NASA Earth Observatory ({label})",
        "before_date": bd, "after_date": ad,
        "before_grid": (lat, lon, sensor), "after_grid": (lat, lon, sensor),
    }


def _load_cached_gibs_to_state(pair, state):
    _, layer, grid, d1, d2, p1, p2 = pair
    imgs = []
    for p in (p1, p2):
        with _PIL.open(p) as im:
            imgs.append(im.convert("RGB").copy())
    state.sat_before, state.sat_after = imgs
    state.sat_meta = {
        "before_source": "NASA GIBS (cached)", "after_source": "NASA GIBS (cached)",
        "before_date": d1, "after_date": d2,
        "before_grid": (layer, grid), "after_grid": (layer, grid),
    }


def _clear_sat_state(state):
    state.sat_before = state.sat_after = None
    state.sat_meta = {}


def _nasa_download(path, label, key):
    file_path = local_path(path)
    if file_path and file_path.is_file():
        st.download_button(label, file_path.read_bytes(), file_name=file_path.name,
                           mime="image/jpeg", icon=":material/download:",
                           on_click="ignore", key=key)


def nasa_gallery(active_scenario=None):
    """Display and download all bundled NASA Earth Observatory & cached regional pairs."""
    hudhud = (
        "satellite_images/before/visakhapatnam_hudhud_before_2014-10-05.jpg",
        "satellite_images/after/visakhapatnam_hudhud_after_2014-10-16.jpg",
    )
    has_hudhud = all((local_path(p) and local_path(p).is_file()) for p in hudhud)
    tab_labels = [CASES[sid][0] for sid, _, _ in _NASA_PAIR_PATHS]
    if has_hudhud:
        tab_labels.append("Visakhapatnam · Hudhud 2014 (GIBS)")
    with st.expander("All NASA satellite imagery & downloads", expanded=True):
        tabs = st.tabs(tab_labels)
        for tab, (sid, before_path, after_path) in zip(tabs, _NASA_PAIR_PATHS):
            label, place, _, _, bd, ad, _, sensor, _ = CASES[sid]
            with tab:
                st.caption(f"{place} · {sensor}")
                c1, c2 = st.columns(2)
                with c1:
                    evidence_picture(before_path, f"Before · {bd}")
                    _nasa_download(before_path, f"Download Before ({bd})", f"dl_nasa_{sid}_before")
                with c2:
                    evidence_picture(after_path, f"After · {ad}")
                    _nasa_download(after_path, f"Download After ({ad})", f"dl_nasa_{sid}_after")
                note = " · Active scenario" if sid == active_scenario else ""
                st.caption(f"[NASA Earth Observatory · source and image credits]({nasa_source(sid)}){note}")
        if has_hudhud:
            with tabs[-1]:
                st.caption(
                    "Visakhapatnam, India · NASA GIBS MODIS Terra True Color (250m regional imagery) · "
                    "Scattered clouds and orbital swath edge on the 2014-10-16 frame. Separate from the simulated demo diagrams."
                )
                c1, c2 = st.columns(2)
                with c1:
                    evidence_picture(hudhud[0], "Before · 2014-10-05")
                    _nasa_download(hudhud[0], "Download Before (2014-10-05)", "dl_nasa_hudhud_before")
                with c2:
                    evidence_picture(hudhud[1], "After · 2014-10-16")
                    _nasa_download(hudhud[1], "Download After (2014-10-16)", "dl_nasa_hudhud_after")


def _read_upload(file):
    from PIL import Image
    if file is None:
        return None
    file.seek(0)
    try:
        with Image.open(file) as image:
            if image.format not in ("PNG", "JPEG") or image.width * image.height > 4_000_000:
                raise ValueError
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        st.warning("Choose a readable PNG or JPEG up to 4 megapixels.")
        return None
    finally:
        file.seek(0)


def _valid_pair(meta):
    if meta.get("before_grid") != meta.get("after_grid"):
        st.warning("Fetch both dates at the same coordinates and layer.")
        return False
    if meta.get("before_date", "") >= meta.get("after_date", ""):
        st.warning("Choose a before date earlier than the after date.")
        return False
    return True


def satellite_intel(rows, state):
    """Satellite Intelligence page: GIBS fetch, before/after, heatmap, manual upload."""
    from frontend.records import HISTORICAL

    is_historical = state.scenario in HISTORICAL

    st.subheader("Satellite Image Intelligence")

    # ── Top notice ──────────────────────────────────────────────────────────────
    if not is_historical:
        location = st.selectbox("Study location", [r["location"] for r in rows], key="sat_location")
        row = next(r for r in rows if r["location"] == location)
        st.caption("Simulated inputs · The selected pair belongs to this location record.")
        for column, field, label in zip(st.columns(2), ("before_image_path", "image_path"), ("Before", "After")):
            with column:
                evidence_picture(row[field], label)
        st.caption(row["image_source"] or "Image missing")
        st.button("Inspect paired report", on_click=choose, args=(location,))
        lat, lon, date = row["latitude"], row["longitude"], "2024-09-04"
    else:
        nasa_pair(rows, state.scenario)
        case = CASES[state.scenario]
        lat, lon, date = case[2], case[3], case[5]
    nasa_gallery(state.scenario)
    if not st.checkbox("Explore other dates or upload a separate pair", key="custom_"+state.scenario):
        return

    # ── NASA GIBS Live Fetch ────────────────────────────────────────────────────
    with st.container(border=True):
        title("Fetch NASA Satellite Image", "map", "NASA GIBS · No API key required")
        st.caption(
            "NASA GIBS (Global Imagery Browse Services) provides public satellite imagery "
            "within ~3 hours of observation. Enter coordinates and date to fetch real imagery."
        )
        c1, c2, c3 = st.columns(3)
        lat_in = c1.number_input("Latitude", value=lat, min_value=-90.0, max_value=90.0, step=0.01, format="%.4f", key="gibs_lat_"+state.scenario)
        lon_in = c2.number_input("Longitude", value=lon, min_value=-180.0, max_value=180.0, step=0.01, format="%.4f", key="gibs_lon_"+state.scenario)
        from datetime import date as _date, timedelta
        default_date = _date.fromisoformat(date)
        fetch_date = c3.date_input("Image date", value=default_date, key="gibs_date_"+state.scenario)

        layer_choice = st.selectbox("Imagery layer", [
            "MODIS Terra True Color", "MODIS Aqua True Color", "VIIRS SNPP True Color"
        ], key="gibs_layer")

        col_btn1, col_btn2, _ = st.columns([1, 1, 3])
        fetch_before = col_btn1.button("Fetch Before Image", icon=":material/satellite_alt:", key="fetch_before_btn")
        fetch_after  = col_btn2.button("Fetch After Image",  icon=":material/compare:",       key="fetch_after_btn")

        if fetch_before or fetch_after:
            from engine.satellite import fetch_gibs_image
            with st.spinner("Contacting NASA GIBS servers…"):
                result_img = fetch_gibs_image(
                    float(lat_in), float(lon_in),
                    fetch_date.strftime("%Y-%m-%d"),
                    layer_choice
                )
            side = "before" if fetch_before else "after"
            state["sat_" + side] = None
            for part in ("source", "date", "grid"):
                state.sat_meta.pop(side + "_" + part, None)
            if result_img["error"]:
                st.error(f"NASA GIBS: {result_img['error']}")
                st.info("**Offline demo**: Use manual upload below, or switch to Pakistan Floods 2022 scenario for real imagery.")
            else:
                state.sat_meta[side + "_grid"] = (lat_in, lon_in, layer_choice)
                img = result_img["image"]
                label = "Before" if fetch_before else "After"
                cached_note = " (cached)" if result_img["cached"] else ""
                st.success(f"✅ {label} image fetched — {result_img['source']}{cached_note} · {fetch_date}")
                if fetch_before:
                    state.sat_before = img
                    state.sat_meta["before_source"] = result_img["source"]
                    state.sat_meta["before_date"]   = result_img["date"]
                else:
                    state.sat_after = img
                    state.sat_meta["after_source"] = result_img["source"]
                    state.sat_meta["after_date"]   = result_img["date"]

    # ── Manual Upload ───────────────────────────────────────────────────────────
    with st.expander("Manual image upload (before & after)", icon=":material/upload:"):
        st.caption("Upload any satellite imagery pair (PNG/JPG, up to 4 megapixels each). "
                   "These will be used for change detection below.")
        uc1, uc2 = st.columns(2)
        up_before = uc1.file_uploader("Before image", type=["png","jpg","jpeg"], key="up_before_"+state.scenario)
        up_after  = uc2.file_uploader("After image",  type=["png","jpg","jpeg"], key="up_after_"+state.scenario)
    manual = up_before is not None or up_after is not None
    if manual:
        st.info("Showing uploads only. Remove both uploads to return to the fetched images. Verify alignment separately.")
        before_img, after_img = _read_upload(up_before), _read_upload(up_after)
        meta = {k + "_source": "Manual upload" for k in ("before","after")}
    else:
        before_img, after_img, meta = state.sat_before, state.sat_after, state.sat_meta
    if before_img is None and after_img is None:
        st.caption("Fetch or upload both images for a separate comparison.")
        return

    # ── Before / After comparison ───────────────────────────────────────────────
    with st.container(border=True):
        b_src = meta.get("before_source", "Missing")
        a_src = meta.get("after_source", "Missing")
        title("Before / After Comparison", "compare_arrows", "")
        lc, rc = st.columns(2)
        with lc:
            st.markdown("**Before**")
            if before_img is not None:
                st.image(before_img, width="stretch")
            else:
                st.info("No before image. Use Fetch or upload above.")
            st.caption(f"Source: {b_src}  ·  Date: {meta.get('before_date','—')}")
        with rc:
            st.markdown("**After**")
            if after_img is not None:
                st.image(after_img, width="stretch")
            else:
                st.info("No after image. Use Fetch or upload above.")
            st.caption(f"Source: {a_src}  ·  Date: {meta.get('after_date','—')}")

    # ── Change heatmap + stats ──────────────────────────────────────────────────
    if before_img is not None and after_img is not None:
        if before_img.size != after_img.size:
            st.warning("Use two images of matching dimensions.")
            return
        if not manual and not _valid_pair(meta):
            return
        from engine.satellite import image_change_stats
        b_arr = np.asarray(before_img.convert("RGB"), dtype=np.uint8)
        a_arr = np.asarray(after_img.convert("RGB"),  dtype=np.uint8)
        stats = image_change_stats(_PIL.fromarray(b_arr), _PIL.fromarray(a_arr))

        with st.container(border=True):
            title("Change Heatmap", "thermostat", "Green = no change · Red = high change")
            if stats["warning"]:
                st.warning(f"⚠️ {stats['warning']}")
            elif stats["heatmap"]:
                st.image(stats["heatmap"], width="stretch")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Changed pixels", f"{stats['change_pct']:.1f}%")
                m2.metric("Image score",    f"{stats['image_score']:.0f}/100")
                st.text(stats.get("image_evidence", ""))
                m3.metric("Heuristic support",    f"{stats['reliability']*100:.0f}%")
                m4.metric("Threshold", "35 intensity units")
                st.caption(
                    "Visual change is an estimated proxy. Clouds, lighting and seasonal variation "
                    "also affect pixel values. Building-level damage detection is not supported "
                    "at this resolution."
                )

    # ── Download imagery ────────────────────────────────────────────────────────
    if after_img is not None:
        buf = io.BytesIO()
        after_img.save(buf, "JPEG", quality=85)
        st.download_button("Download after image (JPEG)", buf.getvalue(),
                           file_name="satellite_after.jpg", mime="image/jpeg",
                           icon=":material/download:", key="dl_sat")

# ═══════════════════════════════════════════════════════════════════════════════
# INCIDENT REPORTS PAGE
# ═══════════════════════════════════════════════════════════════════════════════

_REPORT_TYPE_HINTS = {
    "Floods": (
        "Water intrusion or inundation reported — verify road depth and drainage status",
        "Floodwater impact reported near residential or market areas — confirm evacuation routes",
        "High water levels noted — inspect bridges, utilities and local shelter access",
    ),
    "Cyclone": (
        "High-wind or storm impact reported — inspect roofs, power lines and fallen trees",
        "Storm disruption reported — verify blocked exits, coastal access and utility outages",
        "Strong winds reported — confirm shelter readiness, comms and emergency route clearance",
    ),
    "Earthquake": (
        "Ground shaking reported — check buildings, cracks and structural stability",
        "Seismic impact reported — inspect bridges, power/gas lines and access corridors",
        "Tremor effects reported — confirm safe assembly points and medical facility status",
    ),
    "Landslide": (
        "Slope instability or debris reported — inspect blocked roads and retaining walls",
        "Mud and rockfall risk noted — verify hillside settlements and evacuation clearance",
        "Landslide movement reported — check drainage channels, power poles and detour routes",
    ),
    "Wildfire": (
        "Smoke or fire activity reported — check visibility, air quality and perimeter distance",
        "Heat or ember risk noted — verify dry vegetation buffers and access roads",
        "Fire disruption reported — confirm local shelter status and utility shutoffs",
    ),
    "Other": (
        "Incident reported — verify site conditions, access routes and local impact",
        "Disruption noted — confirm affected area, safety status and responder needs",
        "Field event logged — replace with verified observations and source confirmation",
    ),
}
_DRAFT_ANGLES = ("Field assessment", "Access check", "Shelter check")


def _draft_report_summary(title, location, report_date, disaster, variant=0):
    hints = _REPORT_TYPE_HINTS.get(disaster, _REPORT_TYPE_HINTS["Other"])
    hint = hints[variant % len(hints)]
    return (
        f"[Draft auto-filled] {disaster} report '{title}' for {location} on {report_date}. "
        f"{hint}. Replace with verified field observations before operational use."
    )


def _autofill_manual_report(rows, state):
    from datetime import date as _date
    candidates = [r for r in rows if r.get("report")] or list(rows)
    idx = st.session_state.get("mr_autofill_idx", 0)
    st.session_state["mr_autofill_idx"] = idx + 1
    sample = candidates[idx % len(candidates)] if candidates else {}
    cycle = idx // max(1, len(candidates))
    sid = state.scenario
    dtype = (
        "Cyclone" if sid in ("cyclone", "port_cyclone", "india_fani")
        else "Landslide" if sid in ("landslide", "japan_hokkaido")
        else "Floods" if sid in ("flood", "flash_flood", "vijayawada_floods", "pakistan_floods")
        else "Other"
    )
    if sid in CASES:
        report_date = _date.fromisoformat(CASES[sid][5])
        url = nasa_source(sid)
    else:
        stamp = (sample.get("assessment_timestamp") or "")[:10]
        try:
            report_date = _date.fromisoformat(stamp)
        except ValueError:
            report_date = _date.today()
        url = ""
    loc = sample.get("location") or "Visakhapatnam"
    if cycle == 0 and (sample.get("report") or "").strip():
        title_text = f"{dtype} report · {loc}"
        summary_text = sample["report"].strip()
    else:
        angle = _DRAFT_ANGLES[idx % len(_DRAFT_ANGLES)]
        title_text = f"{dtype} report · {loc} ({angle})"
        summary_text = _draft_report_summary(title_text, loc, report_date, dtype, variant=idx)
    st.session_state["mr_title"] = title_text
    st.session_state["mr_location"] = loc
    st.session_state["mr_date"] = report_date
    st.session_state["mr_dtype"] = dtype
    st.session_state["mr_summary"] = summary_text[:2000]
    st.session_state["mr_url"] = url


def _clear_manual_report():
    for key in ("mr_title", "mr_location", "mr_summary", "mr_url"):
        st.session_state[key] = ""


def incident_reports_page(rows, state):
    """Incident Reports: NASA EONET, ReliefWeb, demo data, manual entry."""
    st.subheader("Incident Report Collection")
    st.caption("Inputs used in this assessment")
    st.dataframe(pd.DataFrame([{"Location":r["location"], "Report":r["report"], "Source":r["report_source"]}
                               for r in rows]), hide_index=True, width="stretch", placeholder="Missing")
    st.caption(
        "The saved assessment uses the case reports. Separate API or manual reports do not change the ranked list. "
        "To rescore a location with another report, open Evidence Analysis and use the trial form."
    )

    # ── Auto-fetch tab ──────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["Auto-Fetch", "Demo Data", "Manual Entry"])

    with tab1:
        st.markdown("**Fetch from public APIs** (requires internet)")
        fc1, fc2, fc3 = st.columns(3)
        from engine.incidents import fetch_reliefweb, fetch_eonet, save_reports, ReportError, safe_link
        import sqlite3
        country = {"pakistan_floods": "Pakistan", "japan_hokkaido": "Japan"}.get(state.scenario, "India")
        api_location = fc1.text_input("Country/Region", value=country, key="rw_location")
        api_disaster = fc2.selectbox("Disaster type", ["Floods","Cyclone","Earthquake","Landslide","Wildfire"], key="rw_disaster")
        api_source = fc3.selectbox("Source", ["ReliefWeb", "NASA EONET"], key="rw_source")
        if api_source == "NASA EONET":
            st.caption("Exact words in event titles · up to 100 global events over 90 days, at most 15 matches. "
                       "Names can be ambiguous or missing. No country boundaries are checked.")
        else:
            st.caption("Exact primary country · at most 10 reports. ReliefWeb requires an approved appname.")
        if st.button("Fetch Reports", icon=":material/cloud_download:", key="fetch_reports_btn"):
            state.incident_reports = []
            try:
                with st.spinner("Fetching from public APIs…"):
                    reports = (fetch_reliefweb(api_location, api_disaster) if api_source == "ReliefWeb"
                               else fetch_eonet(api_disaster, days=90, limit=15, location=api_location))
                if reports:
                    state.incident_reports = reports
                    save_reports(reports)
                    st.success(f"{len(reports)} reports fetched from {api_source}.")
                else:
                    st.info("No matching reports in this search. Try a different location or source.")
            except ReportError as exc:
                st.warning(str(exc))
            except (sqlite3.Error, OSError):
                st.warning("Reports fetched but could not be saved locally.")

    with tab2:
        st.caption("Prepared reports for this scenario")
        if st.button("Load case reports", key="load_demo_reports"):
            from engine.incidents import get_demo_reports
            state.incident_reports = get_demo_reports(state.scenario)

    with tab3:
        st.markdown("**Add a report manually**")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button("Auto-fill from scenario", icon=":material/auto_fix_high:",
                      key="mr_autofill_btn", on_click=_autofill_manual_report, args=(rows, state))
            st.button("Clear form", icon=":material/clear:",
                      key="mr_clear_btn", on_click=_clear_manual_report)
        with st.form("manual_report_form"):
            mr_title    = st.text_input("Title", placeholder="e.g. Flooding in Sector 4", key="mr_title")
            mr_location = st.text_input("Location", placeholder="e.g. Vijayawada, AP", key="mr_location")
            mr_date     = st.date_input("Date", key="mr_date")
            mr_disaster = st.selectbox("Type", ["Floods","Cyclone","Earthquake","Landslide","Wildfire","Other"], key="mr_dtype")
            mr_summary  = st.text_area("Summary / description", max_chars=2000, key="mr_summary",
                                       placeholder="Leave blank to auto-fill a draft summary on submit.")
            auto_fill_summary = st.checkbox("Auto-fill summary if left blank", value=True, key="mr_autofill_summary")
            mr_url      = st.text_input("Source URL (optional)", key="mr_url")
            submitted   = st.form_submit_button("Add Report", type="primary")
        if submitted:
            mr_title, mr_summary, mr_location, mr_url = (v.strip() for v in (mr_title, mr_summary, mr_location, mr_url))
            auto_filled = False
            if not mr_summary and auto_fill_summary and mr_title and mr_location and mr_date:
                variant = st.session_state.get("mr_draft_idx", 0)
                st.session_state["mr_draft_idx"] = variant + 1
                mr_summary = _draft_report_summary(mr_title, mr_location, mr_date, mr_disaster, variant=variant)
                auto_filled = True
            if not (mr_title and mr_summary and mr_location and mr_date):
                st.warning("Enter a title, location, date and summary.")
            elif mr_url and not safe_link(mr_url):
                st.warning("Use an HTTP or HTTPS source URL.")
            else:
                report = dict(source="Manual entry", title=mr_title, location=mr_location,
                              date=str(mr_date), disaster=mr_disaster, summary=mr_summary, url=mr_url)
                try:
                    if save_reports([report]):
                        state.incident_reports = [report] + state.incident_reports
                        if auto_filled:
                            st.info("Summary was auto-filled as a draft template.")
                        st.success("Report added.")
                    else:
                        st.warning("A manual report with this title and date already exists.")
                except (sqlite3.Error, OSError):
                    st.error("Report could not be saved locally. Your input is still in the form.")

    reports = state.incident_reports
    if reports:
        st.markdown(f"#### {len(reports)} report(s) loaded")
        for i, r in enumerate(reports):
            with st.container(border=True):
                col_h, col_s = st.columns([3, 1])
                col_h.text(r.get("title", ""))
                col_s.caption(r.get("source","") + " · " + r.get("date",""))
                if r.get("location"):
                    st.caption(f"📍 {r['location']}")
                if r.get("summary"):
                    st.text(r["summary"][:500])
                if safe_link(r.get("url")):
                    st.link_button("Source", r["url"])
    else:
        st.info("No reports loaded. Use Auto-Fetch or Demo Data above.")


# ═══════════════════════════════════════════════════════════════════════════════
# AI ANALYSIS PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def ai_analysis_page(rows, visible, state):
    """Compatibility view for callers using the former combined page."""
    ai_text_analysis_page(rows, state)
    evidence_fusion_page(rows, visible, state)


def response_csv(rows, key):
    """Export the same filtered order used on the map and ranking page."""
    if not rows:
        return
    from engine.export import export_csv
    sid = rows[0]["scenario_id"]
    st.download_button(f"Response CSV ({len(rows)})", export_csv(rows),
                       file_name=f"response_{sid}_filtered.csv", mime="text/csv",
                       icon=":material/download:", on_click="ignore", key=key)


def rescue_priority_table(rows, visible):
    """Full rescue priority ranking with advisory indicators."""
    if not rows:
        st.info("No assessment data. Run an assessment first.")
        return

    import pandas as pd

    all_ranked = ranked(visible)
    if not all_ranked:
        st.info("No locations match these filters.")
        return
    st.caption("Sorted by the same screening score used in exports. Verify urgency and access independently. "
               "Disagreement does not establish road conditions or deployment times.")

    ranks = modality_ranks(all_ranked)
    st.caption("Compare image-only, report-only and combined ranks among visible locations. Ties share a rank. "
               "Blank ranks mean missing evidence. Select a row to see the inputs.")
    frame = pd.DataFrame([{
        "Location": r["location"],
        "Image rank": ranks[r["location"]][0],
        "Report rank": ranks[r["location"]][1],
        "Fused rank": ranks[r["location"]][2],
        "Image pts": r["image_contribution"],
        "Report pts": r["text_contribution"],

        "Priority":           r["priority"],
        "Damage Score":       f"{r['priority_score']:.1f}" if r["priority_score"] is not None else "—",
        "Confidence":         f"{r['confidence']:.0f}%",
        "Conflict":           "⚠️" if r["conflict"] else "—",
        "Urgent Report":      "🔴" if urgent(r) else "—",
        "Status":             "Review required" if r["review_required"] else "AI estimate",
    } for r in all_ranked])

    key = f"rescue_table_{st.session_state.revision}"
    event = st.dataframe(frame, key=key, hide_index=True, selection_mode="single-row",
                         width="stretch", on_select="rerun", placeholder="—",
                         column_config={k: st.column_config.NumberColumn(format="%.1f") for k in ("Image pts", "Report pts")})
    if event.selection.rows:
        choose(all_ranked[event.selection.rows[0]]["location"])
        st.session_state.revision += 1
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# DOWNLOAD CENTRE
# ═══════════════════════════════════════════════════════════════════════════════

def download_centre(rows, visible, scenario, result):
    """Full export: PDF, CSV, GeoJSON, JSON."""
    from engine.export import export_csv, export_geojson, export_json, export_pdf
    from frontend.records import ranked as _ranked

    st.subheader("Download Centre")
    st.caption(
        "Filtered downloads use the visible ranking. Full downloads include every location. "
        "Use JSON for the full inputs, scores and evaluation."
    )

    full = _ranked(rows)
    metrics = result.metrics if result else None
    stamp   = rows[0]["assessment_timestamp"][:10] if rows else "unknown"

    if not rows:
        st.info("Run an assessment first to generate exports.")
        return

    # ── Metric summary ──────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total locations", len(rows))
    m2.metric("Critical",        sum(1 for r in rows if r["priority"] == "Critical"))
    m3.metric("Conflicts",       sum(1 for r in rows if r["conflict"]))
    m4.metric("Need review",     sum(1 for r in rows if r["review_required"]))

    st.divider()

    st.subheader("Filtered response priorities")
    omitted = [r["location"] for r in rows if urgent(r) and r not in visible]
    if omitted:
        st.warning("The current filters exclude urgent reports from " + ", ".join(omitted)
                   + ". Review these separately or clear the filters before downloading.")
    response_csv(visible, "dl_csv_filtered")
    if visible:
        from engine.response import response_pdf
        st.caption(f"{len(visible)} of {len(full)} locations match the current filters. "
                   "The A4 list includes coordinates, contributions, support and review flags.")
        st.download_button("Download filtered response PDF",
                           response_pdf(visible, scenario, st.session_state.minimum, len(full), st.session_state.mode + (" / DINO + BGE requested" if st.session_state.get("advanced_models") else "")),
                           file_name=f"response_{scenario}_{stamp}.pdf", mime="application/pdf",
                           key="dl_response", on_click="ignore")
    else:
        st.info("No locations match the filters. The full scenario exports remain available below.")

    # ── Export cards ────────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("#### 📄 PDF Assessment Report")
            st.caption("Full formatted report with rankings, evidence summaries and disclaimer.")
            if st.button("Generate PDF", icon=":material/picture_as_pdf:", key="gen_pdf", type="primary"):
                with st.spinner("Generating PDF…"):
                    pdf_bytes = export_pdf(full, scenario, metrics)
                st.download_button(
                    "⬇️ Download PDF",
                    pdf_bytes,
                    file_name=f"disasterlens_{scenario}_{stamp}.pdf",
                    mime="application/pdf",
                    key="dl_pdf",
                )

        with st.container(border=True):
            st.markdown("#### 📊 CSV Priority List")
            st.caption("Ranked locations with all scores, flags and explanations.")
            csv_bytes = export_csv(full)
            st.download_button(
                "⬇️ Download CSV",
                csv_bytes,
                file_name=f"disasterlens_{scenario}_{stamp}.csv",
                mime="text/csv",
                icon=":material/table:",
                key="dl_csv_full",
            )

    with col2:
        with st.container(border=True):
            st.markdown("#### 🌍 GeoJSON Affected Locations")
            st.caption("Geographic point data compatible with GIS tools.")
            geo_bytes = export_geojson(full)
            st.download_button(
                "⬇️ Download GeoJSON",
                geo_bytes,
                file_name=f"disasterlens_{scenario}_{stamp}.geojson",
                mime="application/geo+json",
                icon=":material/language:",
                key="dl_geojson",
            )

        with st.container(border=True):
            st.markdown("#### 🔧 JSON Analysis Results")
            st.caption("Full machine-readable results including evaluation metrics.")
            json_bytes = export_json(full, scenario, metrics)
            st.download_button(
                "⬇️ Download JSON",
                json_bytes,
                file_name=f"disasterlens_{scenario}_{stamp}.json",
                mime="application/json",
                icon=":material/data_object:",
                key="dl_json",
            )

    # ── Critical only ───────────────────────────────────────────────────────────
    critical = [r for r in full if r["priority"] == "Critical"]
    if critical:
        st.divider()
        st.markdown(f"#### Critical zones only ({len(critical)} locations)")
        crit_csv = export_csv(critical)
        st.download_button(
            "⬇️ Download Critical CSV",
            crit_csv,
            file_name=f"disasterlens_{scenario}_{stamp}_critical.csv",
            mime="text/csv",
            icon=":material/emergency:",
            key="dl_csv_critical",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE STATUS WIDGET  (used by Dashboard Overview)
# ═══════════════════════════════════════════════════════════════════════════════

from frontend.ui import counts as _counts, ranking as _ranking  # noqa: avoid circular at module top

def _pipeline_badge(status: str) -> str:
    colors = {
        "pending":   ("#64748b", "⬜"),
        "running":   ("#38bdf8", "🔄"),
        "done":      ("#22c55e", "✅"),
        "failed":    ("#ef4444", "❌"),
        "skipped":   ("#94a3b8", "⏭️"),
    }
    color, icon_ = colors.get(status, ("#64748b", "?"))
    return f'<span style="color:{color};font-size:12px">{icon_} {status.upper()}</span>'


def pipeline_progress(run) -> None:
    """Render a pipeline stage progress table from a PipelineRun."""
    if run is None:
        return
    from engine.pipeline import STAGES
    rows_html = ""
    for sid, lbl, desc in STAGES:
        sr = run.stage(sid)
        status  = sr.status   if sr else "pending"
        message = sr.message  if sr else "Waiting…"
        elapsed = f"{sr.elapsed_s:.1f}s" if sr and sr.elapsed_s else ""
        badge   = _pipeline_badge(status)
        rows_html += (
            f'<tr style="border-bottom:1px solid #1e3a5f">'
            f'<td style="padding:7px 10px;color:#c8d8f0;font-size:13px">{lbl}</td>'
            f'<td style="padding:7px 10px">{badge}</td>'
            f'<td style="padding:7px 10px;color:#8aabcf;font-size:12px">{escape(message)}</td>'
            f'<td style="padding:7px 10px;color:#5c7a99;font-size:12px">{elapsed}</td>'
            f'</tr>'
        )
    st.html(
        f'<table style="width:100%;border-collapse:collapse;background:#0d1727;'
        f'border-radius:10px;overflow:hidden">'
        f'<thead><tr style="background:#0a1120">'
        f'<th style="padding:8px 10px;color:#38bdf8;text-align:left;font-size:12px">Stage</th>'
        f'<th style="padding:8px 10px;color:#38bdf8;text-align:left;font-size:12px">Status</th>'
        f'<th style="padding:8px 10px;color:#38bdf8;text-align:left;font-size:12px">Message</th>'
        f'<th style="padding:8px 10px;color:#38bdf8;text-align:left;font-size:12px">Time</th>'
        f'</tr></thead><tbody>{rows_html}</tbody></table>'
    )


# ═══════════════════════════════════════════════════════════════════════════════
# DASHBOARD OVERVIEW  (11-module landing page + "Run Complete Analysis" button)
# ═══════════════════════════════════════════════════════════════════════════════

def dashboard_overview(rows, visible, state, meta):
    """One saved run drives the evidence, map, ranks and exports."""
    _counts(visible)
    if visible:
        names = [r["location"] for r in visible]
        if state.get("judge_zone") not in names:
            state.judge_zone = names[0]
        with st.container(horizontal=True, vertical_alignment="center", key="study_controls"):
            zone = st.selectbox("Study zone", names, key="judge_zone", label_visibility="collapsed",
                                icon=":material/location_on:")
            st.button("Load images and reports", key="load_zone", on_click=choose, args=(zone,))
            conflict = max((r for r in visible if r["conflict"]),
                           key=lambda r: abs(r["image_score"] - r["text_score"]), default=None)
            if conflict:
                st.button("Inspect disagreement", key="judge_gap", on_click=choose,
                          args=(conflict["location"],), help=f"Largest visible gap · {conflict['location']}")
        chosen = next(r for r in visible if r["location"] == zone)
        with st.expander(f"Evidence preview · {zone} · {chosen['priority']} · {fmt(chosen['confidence'])}% confidence"):
            before, after, report = st.columns([1, 1, 1.45])
            with before:
                evidence_picture(chosen["before_image_path"], "Before")
            with after:
                evidence_picture(chosen["image_path"], "After")
            with report:
                st.markdown("**Incident report**")
                st.text(chosen["report"] or "No report available.")
                st.caption(chosen["report_source"] or "Missing source")
            st.caption(chosen["image_source"] or "Missing imagery")
            score_breakdown(chosen)
    if rows:
        left, right = st.columns([1.45, 1], gap="small")
        with left:
            map_panel(visible)
        with right:
            _ranking(visible)
        with st.container(horizontal=True, vertical_alignment="center"):
            response_csv(visible, "overview_csv")
            st.button("Compare priority rankings", key="overview_ranks", on_click=navigate, args=("Rescue Priority",))
            st.button("Check evaluation", key="overview_eval", on_click=navigate, args=("Model Evaluation",))
        urgent_queue(rows, visible)
        table(visible)
        distribution(visible)
    if meta and state.mode == LOCAL:
        with st.expander("Regional imagery and credits"):
            nasa_pair(rows, state.scenario)
        regional_pipeline(state, meta)


def regional_pipeline(state, meta):
    from engine.pipeline import run_pipeline, STATUS_DONE

    # ── RUN COMPLETE ANALYSIS button ───────────────────────────────────────────
    with st.expander("Optional regional pipeline · network sources and demo reports"):
        title("Complete Disaster Analysis Pipeline", "alert",
              "11 modules · satellite → reports → fusion → priority → map")
        st.caption(
            "Executes all analysis stages in sequence: "
            "NASA satellite fetch → incident reports → image analysis → "
            "NLP scoring → evidence fusion → damage scores → ISRO reference → "
            "evaluation → rescue ranking → map → export."
        )
        lat, lon, bd, ad, dtype = meta
        c1, c2, c3 = st.columns(3)
        c1.metric("Location", f"{lat:.3f}°N, {lon:.3f}°E")
        c2.metric("Before date", bd)
        c3.metric("After date",  ad)

        run_col, _ = st.columns([1, 3])
        run_pipeline_btn = run_col.button(
            "🚀 RUN COMPLETE DISASTER ANALYSIS",
            type="primary", key="run_full_pipeline",
            help="Executes all 11 analysis modules end-to-end"
        )

    # ── Pipeline execution ──────────────────────────────────────────────────────
    if run_pipeline_btn:
        with st.spinner("Running complete pipeline…"):
            state.pipeline_run = run_pipeline(
                scenario=state.scenario, lat=lat, lon=lon, before_date=bd, after_date=ad,
                disaster_type=dtype, assessment=state.runs[state.mode, state.scenario])
    # ── Show last pipeline run result ──────────────────────────────────────────
    pr = state.pipeline_run
    if pr:
        with st.expander("📊 Last pipeline run results", expanded=True):
            failed = sum(x.status == "failed" for x in pr.stages)
            skipped = sum(x.status == "skipped" for x in pr.stages)
            done = sum(x.status == STATUS_DONE for x in pr.stages)
            (st.warning if failed else st.info)(f"Regional pipeline · {done} complete · {skipped} skipped · {failed} failed")
            pipeline_progress(pr)
            # Show satellite imagery if available
            sat = pr.result("satellite")
            if sat:
                b_img = (sat.get("before") or {}).get("image")
                a_img = (sat.get("after")  or {}).get("image")
                if b_img and a_img:
                    st.markdown("**Satellite imagery fetched:**")
                    im1, im2 = st.columns(2)
                    with im1:
                        st.image(b_img, caption="Before", width="stretch")
                    with im2:
                        st.image(a_img, caption="After",  width="stretch")
            # Show fusion result
            fusion = pr.result("fusion") or {}
            if fusion.get("priority_score") is not None:
                st.info(
                    f"🔀 **Regional screening score: {fusion['priority_score']:.1f}** → "
                    f"{fusion['priority']}  |  "
                    f"Image: {fmt(fusion.get('image_score'))}  |  "
                    f"Text: {fmt(fusion.get('text_score'))}  |  "
                    f"Confidence: {fusion.get('confidence', 0):.0f}%"
                )
                st.text(fusion["explanation"])
                for key in ("image_evidence", "text_evidence"):
                    if fusion.get(key):
                        st.text(fusion[key])
                st.caption("Rankings and downloads use scenario records separately from this regional check.")
            if fusion.get("conflict"):
                st.warning("⚠️ Evidence conflict detected — verify manually.")



def image_analysis_page(rows, state):
    """Full image analysis: preprocessing, change detection, heatmap, stats."""
    st.subheader("Image Analysis")
    st.caption(
        "DINOv2 or CLIP compares image features when cached. The heatmap shows raw pixel differences. "
        "Lighting, viewpoint and clouds can mimic change. No verified damage or flood extent."
    )

    # ── Image source selector ──────────────────────────────────────────────────
    with st.container(border=True):
        title("Select Image Source", "image_search", "")
        source = st.radio("Image source", [
            "Current scenario imagery",
            "NASA GIBS fetched images",
            "Manually uploaded images",
        ], horizontal=True, key="img_anal_src")

    before_img = after_img = None
    src_note = ""

    if source == "Current scenario imagery":
        pairs = {r["location"]: r for r in rows if r.get("before_image_path") and r.get("image_path")}
        candidate = pairs[st.selectbox("Image location", list(pairs))] if pairs else None
        if candidate:
            b_arr = _load_rgb(candidate["before_image_path"])
            a_arr = _load_rgb(candidate["image_path"])
            if b_arr is not None:
                before_img = _PIL.fromarray(b_arr)
            if a_arr is not None:
                after_img  = _PIL.fromarray(a_arr)
            src_note = candidate.get("image_source", "Scenario imagery")
        else:
            st.info("No image pair found in current scenario.")

    elif source == "NASA GIBS fetched images":
        before_img = state.sat_before
        after_img  = state.sat_after
        src_note = state.sat_meta.get("before_source", "NASA GIBS")
        if before_img and after_img:
            if not _valid_pair(state.sat_meta):
                return
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption(f"Loaded: {src_note} · {state.sat_meta.get('before_date','')} → {state.sat_meta.get('after_date','')}")
                st.button("Clear / switch NASA pair", key="ia_clear_sat", on_click=_clear_sat_state, args=(state,))
        else:
            st.info("No NASA GIBS images are loaded in this session yet. Load a bundled NASA Earth Observatory pair "
                    "or cached GIBS pair below, or fetch new dates in Satellite Intelligence.")
            nasa_ids = [sid for sid, _, _ in _NASA_PAIR_PATHS]
            pick_nasa = st.selectbox("Bundled NASA Earth Observatory pair", nasa_ids,
                                     format_func=lambda sid: CASES[sid][0], key="ia_nasa_pick")
            cached_pairs = _cached_gibs_pairs()
            with st.container(horizontal=True, vertical_alignment="center"):
                st.button("Load NASA pair", type="primary", key="ia_load_nasa",
                          on_click=_load_nasa_to_state, args=(pick_nasa, state))
                st.button("Open Satellite Intelligence", key="ia_open_sat",
                          on_click=navigate, args=("Satellite Intelligence",))
            if cached_pairs:
                pick_gibs = st.selectbox("Cached NASA GIBS pair (on disk)", range(len(cached_pairs)),
                                         format_func=lambda i: cached_pairs[i][0], key="ia_gibs_pick")
                st.caption("Note: cached regional MODIS imagery can include heavy cloud cover or orbital swath gaps.")
                st.button("Load cached GIBS pair", key="ia_load_gibs",
                          on_click=_load_cached_gibs_to_state, args=(cached_pairs[pick_gibs], state))

    else:  # Manual upload
        uc1, uc2 = st.columns(2)
        up_b = uc1.file_uploader("Before image", type=["png","jpg","jpeg"], key="ia_before")
        up_a = uc2.file_uploader("After image",  type=["png","jpg","jpeg"], key="ia_after")
        before_img, after_img = _read_upload(up_b), _read_upload(up_a)
        src_note = "Manual upload"

    if before_img is None or after_img is None:
        return

    b_arr = np.asarray(before_img.convert("RGB"), dtype=np.uint8)
    a_arr = np.asarray(after_img.convert("RGB"),  dtype=np.uint8)

    # ── Preprocessing info ─────────────────────────────────────────────────────
    with st.container(border=True):
        title("Image Preprocessing", "tune", "")
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Before size", f"{before_img.width}×{before_img.height}")
        pm2.metric("After size",  f"{after_img.width}×{after_img.height}")
        pm3.metric("Channels", "RGB (3)")
        pm4.metric("Source", src_note[:20])
        if b_arr.shape != a_arr.shape:
            st.warning("Use two images of matching dimensions.")
            return
        h = min(b_arr.shape[0], a_arr.shape[0])
        w = min(b_arr.shape[1], a_arr.shape[1])
        b_arr = b_arr[:h, :w]; a_arr = a_arr[:h, :w]
        st.caption(f"Matching dimensions do not guarantee alignment · {w}×{h} for comparison.")

    # ── Change detection ───────────────────────────────────────────────────────
    if source == "Current scenario imagery" and state.scenario in IMPORTED:
        st.info("These tiles are unaligned. The priority score uses whole-scene features or colour distribution. "
                "Pixel differences below cannot locate damage.")
    diff = np.abs(b_arr.astype(np.int16) - a_arr.astype(np.int16))
    mean_diff = diff.mean(axis=2).astype(np.float32)
    changed_mask = (mean_diff > 35)
    change_pct   = float(changed_mask.mean()) * 100.0

    # Cloud/haze check
    brightness   = a_arr.astype(np.float32).mean(axis=2)
    haze_pct     = float((brightness > 200).mean())

    # Flood / water detection: low red, moderate blue+green
    b_f = a_arr.astype(np.float32)
    water_mask = (b_f[:,:,2] > 60) & (b_f[:,:,1] > 50) & (b_f[:,:,0] < b_f[:,:,2])
    water_pct  = float(water_mask.mean()) * 100.0

    # Contour approximation (count clusters in changed mask)
    # Simplified: label connected components via flood fill proxy
    # We use a row-col scan to estimate cluster count
    n_clusters = 0
    visited = np.zeros_like(changed_mask, dtype=bool)
    for i in range(0, h, 20):
        for j in range(0, w, 20):
            if changed_mask[i, j] and not visited[i, j]:
                n_clusters += 1
                r0, r1 = max(0,i-15), min(h,i+15)
                c0, c1 = max(0,j-15), min(w,j+15)
                visited[r0:r1, c0:c1] = True

    if source == "Current scenario imagery":
        image_score = candidate["image_score"]
        quality = candidate.get("image_quality")
        patches = candidate.get("patch_distances")
        st.text(candidate.get("image_evidence", "Saved scenario score"))
    else:
        from engine.analysis import array_evidence
        aligned = st.checkbox("Same view and pixel alignment", value=source.startswith("NASA"))
        details = {}
        image_score, quality, note = array_evidence(b_arr, a_arr, aligned, details)
        patches = details.get("patch_distances")
        st.text(note)


    # ── Side-by-side: original, diff, heatmap ──────────────────────────────────
    with st.container(border=True):
        title("Analysis Results", "compare_arrows",
              f"Change score: {fmt(image_score)}")
        c1, c2, c3, c4 = st.columns(4)

        c1.markdown("**Before**")
        c1.image(before_img, width="stretch")

        c2.markdown("**After**")
        c2.image(after_img, width="stretch")

        # Difference image
        diff_vis = np.clip(mean_diff * 3, 0, 255).astype(np.uint8)
        diff_rgb = np.stack([diff_vis]*3, axis=2)
        c3.markdown("**Difference map**")
        c3.image(_PIL.fromarray(diff_rgb), width="stretch")

        # Heatmap
        try:
            heatmap = _heatmap_image(b_arr, a_arr)
            c4.markdown("**Change heatmap**")
            c4.image(heatmap, width="stretch")
        except Exception:
            pass

    if patches is not None:
        st.subheader(("DINOv2" if len(patches) == 16 else "CLIP") + " feature change by patch")
        fig = go.Figure(go.Heatmap(z=patches, zmin=0, zmax=max(.2, float(np.max(patches))),
                                   colorscale="Viridis", colorbar_title="Cosine distance",
                                   hovertemplate="Column %{x}, row %{y}<br>Distance %{z:.4f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", scaleanchor="x")
        fig.update_layout(height=370, margin=dict(t=12, b=20))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Each cell compares contextual features at one of {len(patches)**2} positions. "
                   "The largest 10% of distances drive the feature score. This grid cannot locate building damage.")

    # ── Metrics ────────────────────────────────────────────────────────────────
    with st.container(border=True):
        title("Computed Metrics", "query_stats", "")
        m1,m2,m3,m4,m5,m6 = st.columns(6)
        m1.metric("Changed pixels",    f"{change_pct:.1f}%")
        m2.metric("Image score",       f"{fmt(image_score)}")
        m3.metric("Bright pixels",     f"{haze_pct*100:.1f}%")
        m4.metric("Blue pixels",   f"{water_pct:.1f}%")
        m5.metric("Sampled changes",   str(n_clusters))
        m6.metric("Support factor", f"{quality:.2f}" if quality is not None else "—")

        if haze_pct > 0.4:
            st.warning("⚠️ High cloud/haze detected. Scores may be unreliable.")
        st.caption(
            "Changed pixels: fraction with >35 intensity difference (threshold aligned with existing engine). "
            "Feature cosine distance × 500 and colour scores are capped at 100 before blending. "
            "Water area: heuristic RGB proxy. "
            "Building-level damage detection is not supported at this resolution."
        )

    # ── Flood indicator ────────────────────────────────────────────────────────
    if water_pct > 5:
        with st.container(border=True):
            title("RGB colour proxy", "water_drop", f"Est. {water_pct:.1f}% blue pixels")
            # Overlay water mask in blue on the after image
            water_overlay = a_arr.copy()
            water_overlay[water_mask] = [30, 100, 220]
            st.image(_PIL.fromarray(water_overlay), caption="Candidate pixels highlighted in blue",
                     width="stretch")
            st.caption(
                "Water detection uses RGB heuristics only. "
                "Accurate flood mapping requires SAR or multispectral (NIR) imagery."
            )


# ═══════════════════════════════════════════════════════════════════════════════
# AI TEXT ANALYSIS PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def ai_text_analysis_page(rows, state):
    """Local passage evidence and lexical matches."""
    st.subheader("AI Text Analysis")
    st.caption(
        "Local passage screening with BGE or MiniLM and a TF-IDF baseline. "
        "Scores are uncalibrated. Verify negation, time and location."
    )
    from engine.analysis import report_evidence, text_model

    # ── Live analyser ──────────────────────────────────────────────────────────
    with st.container(border=True):
        title("Live Text Analyser", "psychology", "Local models")
        EXAMPLES = {
            "Critical – trapped":    "People trapped under collapsed buildings. Urgent rescue needed. Exit completely blocked.",
            "High – flooding":       "Major flooding across the district. Roads submerged. Thousands displaced.",
            "Moderate – partial":    "Water entering ground-floor shops near the river. No casualties yet.",
            "Low – normal":          "Roads clear and dry. No flooding observed. Normal traffic.",
            "Conflict demo":         "Minor water pooling on roads but residents report serious flooding and people trapped.",
        }
        def load_preset():
            st.session_state.nlp2_input = EXAMPLES[st.session_state.nlp2_preset]
        preset = st.selectbox("Load example report", list(EXAMPLES.keys()), key="nlp2_preset", on_change=load_preset)
        input_text = st.text_area("Incident description",
                                  value=EXAMPLES[preset], max_chars=3000, key="nlp2_input",
                                  height=100)
        if st.button("Analyse Report", icon=":material/psychology:", key="nlp2_btn", type="primary"):
            score, quality, evidence = report_evidence(input_text)
            st.text(evidence)
            if score is None:
                st.warning("Insufficient support. Review manually.")
            else:
                lvl = ("🔴 Critical" if score >= 80 else
                       "🟠 High"     if score >= 60 else
                       "🟡 Moderate" if score >= 35 else "🟢 Low")
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Severity score", f"{score:.1f}/100")
                r2.metric("Priority level", lvl)
                r3.metric("Review required", "Yes" if score >= 80 or quality < .6 else "No")
                r4.metric("Support factor", f"{quality:.2f}")
                st.progress(int(score))

                # Keyword extraction (simple TF-IDF top terms)
                try:
                    model = text_model()
                    vec = model[0]
                    words = vec.get_feature_names_out()
                    tfidf_row = vec.transform([input_text]).toarray()[0]
                    top_idx = tfidf_row.argsort()[-8:][::-1]
                    keywords = [words[i] for i in top_idx if tfidf_row[i] > 0]
                    if keywords:
                        st.caption("Lexical matches only: " + " · ".join(f"**{k}**" for k in keywords))
                except Exception:
                    pass

    # ── Current scenario scores ────────────────────────────────────────────────
    if rows:
        with st.container(border=True):
            title("Scenario Text Scores", "article", f"{len(rows)} locations")
            import pandas as pd
            df = pd.DataFrame([{
                "Location":   r["location"],
                "Report excerpt": (r.get("report") or "")[:80],
                "Text Score": r["text_score"],
                "Priority":   r["priority"],
                "Urgent":     "🔴 Yes" if urgent(r) else "No",
            } for r in rows])
            st.dataframe(df, hide_index=True, width="stretch")

    # ── Method explanation ─────────────────────────────────────────────────────
    with st.expander("How the NLP model works", icon=":material/info:"):
        st.markdown("""
Frozen BGE or MiniLM embeddings feed a logistic classifier fitted to 32 scripted English phrases.
The nearest example gives context, not a verified match. Cosine similarity below 0.28 causes abstention.
P10–P90 measures sensitivity to 32 balanced bootstrap refits of the semantic classifier for the selected passage.
It excludes passage selection, lexical and encoder uncertainty. It is not a calibrated prediction interval.
The highest supported passage sets the score. A single outdated sentence can dominate.
The lexical classifier contributes 30% where terms match and runs alone if neither encoder is available. BGE uses CLS vectors centered on the training examples.
Negation, hypothetical reports, unfamiliar languages and long passages can be misread.
""")


# ═══════════════════════════════════════════════════════════════════════════════
# EVIDENCE FUSION PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def evidence_fusion_page(rows, visible, state):
    """Multimodal evidence fusion: per-location breakdown, weight config, conflicts."""
    st.subheader("Multimodal Evidence Fusion")
    st.caption(
        "Combines image analysis and text analysis for the same location. "
        "Local weights follow alignment, feature agreement and report similarity. Confidence is a support index, not a probability."
    )

    # ── Weight config ──────────────────────────────────────────────────────────
    with st.container(border=True):
        title("Test alternative weights", "merge_type", "Trial only")
        st.caption("Saved scores use each source’s support divided by total support. "
                   "Confidence equals (100 − score gap) × weaker support. One usable source gives 40% and none gives 0%.")
        iw = st.slider("Trial image weight", 0, 100, 60, key="ev_iw", format="%d%%")
        tw = 100 - iw
        st.caption(
            f"Formula: Final = (Image × {iw/100:.2f}) + (Text × {tw/100:.2f})  |  "
            "What-if only. Saved scores and exports stay unchanged. "
            "Adjust here to explore sensitivity."
        )

    # ── Per-location breakdown ─────────────────────────────────────────────────
    if not rows:
        st.info("Run an assessment first.")
        return

    with st.container(border=True):
        title("Evidence Breakdown by Location", "image_search", "Full scenario")
        for r in rows:
            with st.container(border=True):
                hdr_col, pill_col = st.columns([3, 1])
                hdr_col.markdown(f"**{r['location']}**")
                pill_col.html(pill(r["priority"]))

                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Image score",   fmt(r["image_score"]),   help="Visual change proxy")
                c2.metric("Text score",    fmt(r["text_score"]),    help="From NLP report analysis")
                c3.metric("Final score",   fmt(r["priority_score"]),help="Sum of weighted points")
                c4.metric("Confidence",    f"{fmt(r['confidence'])}%")
                c5.metric("Conflict",      "⚠️ Yes" if r["conflict"] else "No")

                score_breakdown(r)
                # Contribution bar
                if r["priority_score"] is not None and r["priority_score"] > 0:
                    img_contrib  = (r["image_contribution"] or 0) / r["priority_score"]
                    txt_contrib  = (r["text_contribution"]  or 0) / r["priority_score"]
                    bar_html = (
                        f'<div style="display:flex;height:8px;border-radius:4px;overflow:hidden;margin:4px 0">'
                        f'<div style="width:{img_contrib*100:.0f}%;background:#38bdf8"></div>'
                        f'<div style="width:{txt_contrib*100:.0f}%;background:#f97316"></div>'
                        f'</div>'
                        f'<div style="font-size:11px;color:#8aabcf">'
                        f'🔵 Image {fmt(r["image_contribution"])} pts&nbsp;&nbsp;'
                        f'🟠 Text {fmt(r["text_contribution"])} pts</div>'
                    )
                    st.html(bar_html)

                if "clip_delta" in r:
                    st.caption(f"CLIP report similarity · Before {r['clip_before']:.4f} · After {r['clip_after']:.4f} "
                               f"· Shift {r['clip_delta']:+.4f} · Diagnostic only, no extra priority points")
                st.text(r.get("explanation", ""))
                if r.get("disagreement") is not None:
                    st.caption(f"Gap {r['disagreement']:.1f} pts · Support factors {r['image_quality']:.2f} image, "
                               f"{r['text_quality']:.2f} report · Single-source sensitivity "
                               f"{min(r['image_score'], r['text_score']):.1f}–{max(r['image_score'], r['text_score']):.1f} pts")
                if all(r[k] is not None for k in ("image_score", "text_score")):
                    st.caption(f"What-if score {(iw*r['image_score'] + tw*r['text_score'])/100:.1f}")
                if r.get("conflict"):
                    st.warning("⚠️ Sources disagree by ≥35 points — manual verification required.")
                if r.get("review_required") and not r.get("conflict"):
                    st.warning("Review required — weak support, incomplete evidence or urgent report.")

    # ── Conflict summary ───────────────────────────────────────────────────────
    conflicts_ = [r for r in rows if r.get("conflict")]
    if conflicts_:
        with st.container(border=True):
            title("Conflict Summary", "difference",
                  f"{len(conflicts_)} location(s) with disagreeing evidence")
            import pandas as pd
            df = pd.DataFrame([{
                "Location":   r["location"],
                "Image":      fmt(r["image_score"]),
                "Text":       fmt(r["text_score"]),
                "Gap (pts)":  fmt(abs((r["image_score"] or 0) - (r["text_score"] or 0))),
                "Confidence": f"{fmt(r['confidence'])}%",
                "Action":     "Manual verification required",
            } for r in conflicts_])
            st.dataframe(df, hide_index=True, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════════
# DAMAGE ASSESSMENT PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def damage_assessment_page(rows, visible):
    """Damage scores, classification thresholds, distribution charts."""
    st.subheader("Damage Assessment")
    st.caption(
        "Scores are AI estimates for decision support only. "
        "Verify with field teams before any emergency action."
    )

    if not rows:
        st.info("Run an assessment first.")
        return

    # ── Thresholds ─────────────────────────────────────────────────────────────
    THRESHOLDS = [
        (80, 100, "Critical", "#ef4444"),
        (60, "&lt;80", "High", "#f97316"),
        (35, "&lt;60", "Moderate", "#eab308"),
        (0, "&lt;35", "Low", "#22c55e"),
    ]
    th_html = "".join(
        f'<div style="display:flex;align-items:center;gap:8px;padding:4px 0">'
        f'<div style="width:14px;height:14px;border-radius:3px;background:{c}"></div>'
        f'<span style="color:{c};font-weight:600">{lbl}</span>'
        f'<span style="color:#8aabcf;font-size:12px">{lo}–{hi}</span></div>'
        for lo, hi, lbl, c in THRESHOLDS
    )
    with st.container(border=True):
        title("Damage Classification Thresholds", "emergency", "No usable evidence means unassessed")
        st.html(f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px">{th_html}</div>')

    # ── Distribution ───────────────────────────────────────────────────────────
    distribution(visible)

    # ── Full table ─────────────────────────────────────────────────────────────
    with st.container(border=True):
        title("Filtered locations", "leaderboard", "")
        import pandas as pd
        df = pd.DataFrame([{
            "Location":     r["location"],
            "Damage Score": fmt(r["priority_score"]),
            "Priority":     r["priority"],
            "Image Score":  fmt(r["image_score"]),
            "Text Score":   fmt(r["text_score"]),
            "Confidence":   f"{fmt(r['confidence'])}%",
            "Conflict":     "⚠️" if r["conflict"] else "—",
            "Review":       "🔍" if r["review_required"] else "—",
        } for r in visible])
        st.dataframe(df, hide_index=True, width="stretch")

    # ── Comparison ─────────────────────────────────────────────────────────────
    comparison()


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL EVALUATION PAGE  (enhanced with ISRO reference)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluation_page(result, scenario):
    """Show saved metrics and distinguish illustrative labels from external documents."""
    st.subheader("Model Evaluation")
    if scenario in HISTORICAL:
        if result and result.rows and st.session_state.mode == LOCAL:
            from frontend.reference_review import historical_review
            historical_review(result.rows, scenario)
        else:
            st.warning("Evaluation Unavailable · Run historical Local Analysis first.")
        return

    st.info("Demo metrics only · The bundled labels are illustrative or synthetic. "
            "Select Pakistan floods 2022, Cyclone Fani or Hokkaido in Local Analysis "
            "to import an independent response-priority reference.")
    if result and result.metrics:
        evaluation(result)
    else:
        st.warning("Evaluation Unavailable · No matching reference labels for this run.")
        st.info("Select Cyclone · Demo in Local Analysis to see labelled examples, or Port cyclone · Demo for ranking agreement.")
    if scenario not in DEMO:
        return

    # ── ISRO reference section ─────────────────────────────────────────────────
    with st.container(border=True):
        title("ISRO maps for context only", "satellite_alt", "Not used as labels")
        from engine.isro import load_reference
        ref = load_reference(scenario)
        if ref.get("documents"):
            st.markdown("**Available reference documents:**")
            for doc in ref["documents"]:
                status_icon = ("✅" if doc["status"] in ("cached","downloaded")
                               else "❌" if doc["status"] == "unavailable"
                               else "⬜")
                st.write(f"{status_icon} **{doc['label']}** ({doc['date']}) — "
                         f"[Source]({doc['url']})")
                if doc.get("local_path"):
                    st.caption(f"Local: `{doc['local_path']}`")
        else:
            st.info("No ISRO reference documents configured for this scenario.")

        st.caption(ref.get("source_note", ""))

