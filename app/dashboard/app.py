from __future__ import annotations

import math
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import httpx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app.dashboard.chart_builder import clip_probs_chart
from app.dashboard.chart_builder import disagreement_bar_chart
from app.dashboard.chart_builder import disagreement_gauge_chart
from app.dashboard.chart_builder import evaluation_grouped_bar
from app.dashboard.chart_builder import sandbox_before_after_chart
from app.dashboard.chart_builder import stacked_contribution_chart
from app.dashboard.map_builder import DEFAULT_STUDY_CENTER
from app.dashboard.map_builder import build_zones_map
from app.dashboard.map_builder import extract_zone_centroid
from app.dashboard.map_builder import haversine_km
from app.dashboard.styles import get_dashboard_css

API_BASE = os.environ.get("DISASTERLENS_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="DisasterLens AI — Multimodal Geospatial Damage Assessment Engine",
    page_icon="🛰",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(get_dashboard_css(), unsafe_allow_html=True)


# ── API helpers (trust_env=False keeps localhost safe behind proxies) ────────

def _fetch_scenarios() -> dict[str, Any] | None:
    try:
        with httpx.Client(trust_env=False, timeout=10) as client:
            r = client.get(f"{API_BASE}/api/scenarios")
            r.raise_for_status()
            return r.json()
    except Exception:
        return None


def _fetch_zones(
    scenario_id: str,
    min_confidence: float,
    hazard_tag: str | None = None,
) -> dict[str, Any] | None:
    params: dict[str, Any] = {"scenario": scenario_id, "min_confidence": min_confidence}
    if hazard_tag and hazard_tag != "All":
        params["hazard_tag"] = hazard_tag
    try:
        with httpx.Client(trust_env=False, timeout=120) as client:
            r = client.get(f"{API_BASE}/api/zones", params=params)
            r.raise_for_status()
            return r.json()
    except Exception as exc:
        st.error(f"Could not fetch zones from {API_BASE}/api/zones: {exc}")
        return None


def _recompute_zones(scenario_id: str, min_confidence: float) -> dict[str, Any] | None:
    try:
        with httpx.Client(trust_env=False, timeout=180) as client:
            r = client.post(
                f"{API_BASE}/api/zones/recompute",
                params={"scenario": scenario_id, "min_confidence": min_confidence},
            )
            r.raise_for_status()
            return r.json()
    except Exception as exc:
        st.error(f"Live AI recompute failed: {exc}")
        return None


def _fetch_evaluation(scenario_id: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(trust_env=False, timeout=120) as client:
            r = client.get(f"{API_BASE}/api/evaluation", params={"scenario": scenario_id})
            r.raise_for_status()
            return r.json()
    except Exception as exc:
        st.error(f"Evaluation fetch failed: {exc}")
        return None


def _post_zone_action(scenario_id: str, zone_id: str, action: str, notes: str = "") -> bool:
    try:
        with httpx.Client(trust_env=False, timeout=10) as client:
            r = client.post(
                f"{API_BASE}/api/zones/{zone_id}/action",
                json={"scenario_id": scenario_id, "action": action, "notes": notes, "actor": "ops_commander"},
            )
            r.raise_for_status()
            return True
    except Exception as exc:
        st.error(f"Action save failed: {exc}")
        return False


def _fetch_export(scenario_id: str, min_confidence: float, fmt: str) -> bytes | None:
    try:
        with httpx.Client(trust_env=False, timeout=30) as client:
            r = client.get(
                f"{API_BASE}/api/export",
                params={"scenario": scenario_id, "min_confidence": min_confidence, "format": fmt},
            )
            r.raise_for_status()
            return r.content
    except Exception:
        return None


def _resolve_media_url(url_path: str | None) -> str | None:
    if not url_path:
        return None
    if url_path.startswith("http"):
        return url_path
    return f"{API_BASE}{url_path}"


def _status_pill_html(status: str) -> str:
    cls_map = {
        "CONFLICT_DETECTED": ("pill-conflict", "CONFLICT DETECTED"),
        "VISUAL_OCCLUDED": ("pill-occluded", "VISUAL OCCLUDED"),
        "NEEDS_VERIFICATION": ("pill-rumor", "RUMOR GUARD"),
        "SINGLE_MODALITY_ONLY": ("pill-single", "SINGLE MODALITY"),
        "LOW_VISIBILITY": ("pill-occluded", "LOW VISIBILITY"),
        "AGREED": ("pill-agreed", "AGREED"),
    }
    css_cls, label = cls_map.get(status, ("pill-single", status))
    return f'<span class="status-pill {css_cls}">{label}</span>'


def _distance_to_zone(feature_or_props: dict[str, Any], user_loc: tuple[float, float]) -> float | None:
    centroid = extract_zone_centroid(feature_or_props)
    if centroid is None:
        return None
    dkm = haversine_km(user_loc[0], user_loc[1], centroid[0], centroid[1])
    return dkm if math.isfinite(dkm) else None


def _read_gps_from_query_params() -> dict[str, Any]:
    qp = st.query_params
    src = str(qp.get("gps_src", "")).lower()
    err = str(qp.get("gps_err", "")).strip()
    try:
        lat_raw = qp.get("gps_lat")
        lng_raw = qp.get("gps_lng")
        if lat_raw is not None and lng_raw is not None:
            lat = float(lat_raw)
            lng = float(lng_raw)
            if math.isfinite(lat) and math.isfinite(lng) and -90 <= lat <= 90 and -180 <= lng <= 180:
                return {
                    "lat": lat,
                    "lng": lng,
                    "acc": float(qp.get("gps_acc", 0) or 0),
                    "ts": str(qp.get("gps_ts", "")),
                    "is_live": src == "live",
                    "error": err or None,
                }
    except (TypeError, ValueError):
        pass
    return {
        "lat": float(DEFAULT_STUDY_CENTER[0]),
        "lng": float(DEFAULT_STUDY_CENTER[1]),
        "acc": 0.0,
        "ts": "",
        "is_live": False,
        "error": err or None,
    }


def _render_geolocation_bridge(trigger_request: bool, sort_key: str) -> None:
    """Client-side HTML/JS geolocation bridge with high->low accuracy retry & explicit error codes."""
    trigger_js = "true" if trigger_request else "false"
    components.html(
        f"""
        <div id="dl-geo-box" style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#8b949e;
             display:flex;align-items:center;gap:8px;padding:2px 0;background:transparent">
            <span id="dl-geo-msg"></span>
        </div>
        <script>
        (function() {{
            var shouldTrigger = {trigger_js};
            var msgEl = document.getElementById("dl-geo-msg");
            function show(txt, col) {{
                if (msgEl) {{
                    msgEl.textContent = txt;
                    msgEl.style.color = col || "#8b949e";
                }}
            }}
            function errText(err) {{
                if (!err) return "Geolocation requires localhost or HTTPS in a full browser tab";
                if (err.code === 1) return "Location blocked — allow Location in browser settings";
                if (err.code === 2) return "Device location unavailable — check OS Location settings";
                if (err.code === 3) return "GPS timed out — retry or use approximate fallback";
                return "Location error — " + (err.message || "unavailable");
            }}
            function pushCoords(lat, lng, acc) {{
                var ts = new Date().toISOString().slice(11, 19) + " UTC";
                show("● LIVE GPS locked (" + lat.toFixed(4) + ", " + lng.toFixed(4) + " ±" + Math.round(acc || 0) + "m)", "#3fb950");
                try {{
                    var url = new URL(window.parent.location.href);
                    url.searchParams.set("gps_lat", lat.toFixed(6));
                    url.searchParams.set("gps_lng", lng.toFixed(6));
                    url.searchParams.set("gps_acc", String(Math.round(acc || 0)));
                    url.searchParams.set("gps_ts", ts);
                    url.searchParams.set("gps_src", "live");
                    url.searchParams.set("sort", "{sort_key}");
                    url.searchParams.delete("gps_err");
                    window.parent.location.replace(url.toString());
                }} catch (_e) {{
                    show("● LIVE GPS: " + lat.toFixed(4) + ", " + lng.toFixed(4) + " (copy to Lat/Lng if iframe blocks reload)", "#3fb950");
                }}
            }}
            function pushErr(msg) {{
                show(msg, "#d29922");
                try {{
                    var url = new URL(window.parent.location.href);
                    url.searchParams.set("gps_err", msg);
                    url.searchParams.set("gps_src", "fallback");
                    window.parent.history.replaceState(null, "", url.toString());
                }} catch (_e) {{}}
            }}
            if (!shouldTrigger) return;
            if (!navigator.geolocation) {{
                pushErr("Geolocation requires localhost or HTTPS in a full browser tab");
                return;
            }}
            show("Locating your current position...", "#58a6ff");
            navigator.geolocation.getCurrentPosition(
                function(pos) {{ pushCoords(pos.coords.latitude, pos.coords.longitude, pos.coords.accuracy); }},
                function(err) {{
                    if (err && (err.code === 2 || err.code === 3)) {{
                        show("Retrying with approximate location...", "#58a6ff");
                        navigator.geolocation.getCurrentPosition(
                            function(pos2) {{ pushCoords(pos2.coords.latitude, pos2.coords.longitude, pos2.coords.accuracy); }},
                            function(err2) {{ pushErr(errText(err2)); }},
                            {{ enableHighAccuracy: false, timeout: 15000, maximumAge: 60000 }}
                        );
                    }} else {{
                        pushErr(errText(err));
                    }}
                }},
                {{ enableHighAccuracy: true, timeout: 8000, maximumAge: 30000 }}
            );
        }})();
        </script>
        """,
        height=30,
        scrolling=False,
    )


# ── Header & KPIs ────────────────────────────────────────────────────────────

def render_header(
    model_status: dict[str, Any],
    scenario_meta: dict[str, Any] | None,
    inference_ms: float | None = None,
    last_run_utc: str | None = None,
) -> None:
    device = str(model_status.get("device", "cpu"))
    ms_val = inference_ms if inference_ms is not None else float(model_status.get("inference_ms", 0.0))
    ts_val = last_run_utc or model_status.get("last_run_utc") or "pending"
    ts_short = ts_val.split(".")[0].replace("T", " ") + " UTC" if "T" in str(ts_val) else str(ts_val)
    badge_text = f"LIVE AI ACTIVE • CLIP + MiniLM • {device} • {ms_val:.0f} ms"
    scen_name = scenario_meta.get("name", "—") if scenario_meta else "—"
    st.markdown(
        f"""
        <div class="cl-header">
            <div>
                <div class="cl-logo">⬡ DisasterLens AI</div>
                <div class="cl-tagline">Multimodal Disaster Intelligence &amp; Geospatial Damage Assessment Engine &nbsp;·&nbsp; {scen_name}</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.64rem;color:#58a6ff;margin-top:4px;letter-spacing:0.05em">
                    DisasterLens AI | Team CodeNove (P. Khadar Khan &amp; N. Satheesh Reddy) | IGNITE 2026 PS-4
                </div>
            </div>
            <div style="text-align:right">
                <div class="ai-badge">{badge_text}</div>
                <div class="cl-tagline" style="margin-top:4px">
                    Last run: {ts_short} &nbsp;·&nbsp; Prepared demo scenarios scored live (not live agency feeds)
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(
    all_features: list[dict[str, Any]],
    filtered_count: int,
    multimodal_f1: float | None = None,
) -> None:
    critical = sum(1 for f in all_features if float(f["properties"]["S_fused"]) >= 75)
    conflicts = sum(1 for f in all_features if f["properties"].get("is_needs_recon"))
    mean_conf = (
        sum(float(f["properties"].get("confidence", 0.0)) for f in all_features) / len(all_features)
        if all_features
        else 0.0
    )
    f1_str = f"{multimodal_f1:.3f}" if multimodal_f1 is not None else "—"
    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi-tile kpi-high">
                <div class="kpi-label">🔴 Critical Zones</div>
                <div class="kpi-value">{critical}</div>
                <div class="kpi-sub">S_fused ≥ 75 · immediate dispatch</div>
            </div>
            <div class="kpi-tile kpi-override">
                <div class="kpi-label">⚡ Active Conflicts</div>
                <div class="kpi-value">{conflicts}</div>
                <div class="kpi-sub">flagged for Needs Recon</div>
            </div>
            <div class="kpi-tile kpi-total">
                <div class="kpi-label">Mean Confidence</div>
                <div class="kpi-value">{mean_conf:.0%}</div>
                <div class="kpi-sub">{filtered_count}/{len(all_features)} zones visible</div>
            </div>
            <div class="kpi-tile kpi-medium">
                <div class="kpi-label">Multimodal F1</div>
                <div class="kpi-value">{f1_str}</div>
                <div class="kpi-sub">synthetic comparison</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Ranked Sidebar List & Needs Recon Queue ──────────────────────────────────

def render_ranked_and_recon_panel(
    scenario_id: str,
    features: list[dict[str, Any]],
    queue: list[dict[str, Any]],
    user_loc: tuple[float, float],
    user_is_live_gps: bool = False,
    user_accuracy_m: float = 0.0,
    gps_error: str | None = None,
) -> tuple[bool, bool]:
    """Render ranked location list + Needs Recon queue. Returns (is_nearest_mode, locate_clicked)."""
    sub_rank, sub_recon = st.tabs([
        f"📍 DISASTER LOCATIONS ({len(features)})",
        f"⚡ NEEDS RECON ({len(queue)})",
    ])
    locate_clicked = False
    is_nearest_mode = False

    with sub_rank:
        default_sort_idx = 1 if st.query_params.get("sort") == "nearest" else 0
        s_col, b_col = st.columns([2.2, 1.1])
        with s_col:
            sort_mode = st.radio(
                "Sort locations by",
                options=["Priority (S_fused)", "Nearest to Me"],
                index=default_sort_idx,
                horizontal=True,
                key="sort_mode_radio",
            )
        with b_col:
            st.write("")
            if st.button("◎ Locate Me", key="sidebar_locate_btn", width="stretch"):
                locate_clicked = True
                st.session_state["gps_manual_trigger"] = True

        is_nearest_mode = sort_mode == "Nearest to Me"
        if user_is_live_gps:
            st.markdown(
                f"<span class='status-pill pill-agreed'>● LIVE GPS</span> "
                f"<span style='font-family:JetBrains Mono,monospace;font-size:0.62rem;color:#8b949e'>"
                f"{user_loc[0]:.4f}, {user_loc[1]:.4f} (±{round(user_accuracy_m)} m)</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<span class='status-pill pill-rumor'>DEMO CENTER (Fallback)</span> "
                f"<span style='font-family:JetBrains Mono,monospace;font-size:0.62rem;color:#8b949e'>"
                f"Visakhapatnam {user_loc[0]:.4f}, {user_loc[1]:.4f}</span>",
                unsafe_allow_html=True,
            )
        if gps_error and not user_is_live_gps:
            st.caption(f"⚠ {gps_error}")

        if is_nearest_mode:
            ordered = sorted(
                features,
                key=lambda f: _distance_to_zone(f, user_loc) if _distance_to_zone(f, user_loc) is not None else 999999.0,
            )
        else:
            ordered = sorted(
                features,
                key=lambda f: float(f["properties"]["S_fused"]),
                reverse=True,
            )

        with st.container(height=330):
            for feat in ordered:
                p = feat["properties"]
                zid = p["zone_id"]
                dkm = _distance_to_zone(feat, user_loc)
                dist_txt = f"{dkm:.1f} km away" if dkm is not None else "Distance N/A"
                border_col = p.get("priority_color", "#58a6ff")
                c_left, c_right = st.columns([3.2, 1.0])
                with c_left:
                    st.markdown(
                        f"""
                        <div style="border-left:3px solid {border_col};padding:4px 8px;background:#0d1117;
                                    border-radius:3px;margin-bottom:4px;font-size:0.74rem">
                            <b style="color:#e6edf3">{zid}</b> · {p['name']}
                            <span style="color:#8b949e">({p.get('hazard_tag','')})</span><br/>
                            <span style="font-family:'JetBrains Mono',monospace;font-size:0.64rem;color:{border_col}">
                                S={p['S_fused']:.1f}
                            </span> &nbsp;·&nbsp;
                            <span style="font-family:'JetBrains Mono',monospace;font-size:0.63rem;color:#58a6ff">
                                {dist_txt}
                            </span> &nbsp;·&nbsp; {_status_pill_html(p['conflict_status'])}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_right:
                    if st.button("Inspect", key=f"rank_ins_{scenario_id}_{zid}", width="stretch"):
                        st.session_state["selected_zone_id"] = zid
                        st.rerun()

    with sub_recon:
        if not queue:
            st.info("No active disagreement or occlusion flags in current filter.")
            return
        with st.container(height=385):
            for item in queue:
                zid = item["zone_id"]
                target_sid = item.get("scenario_id") or scenario_id
                target_base_zid = item.get("base_zone_id") or zid
                status = item["conflict_status"]
                card_cls = (
                    "conflict" if status == "CONFLICT_DETECTED"
                    else "occluded" if status == "VISUAL_OCCLUDED"
                    else "rumor" if status == "NEEDS_VERIFICATION"
                    else "single"
                )
                act_info = item.get("latest_action") or {}
                act_badge = (
                    f"<span class='status-pill pill-agreed' style='margin-left:6px'>✓ {act_info['action']}</span>"
                    if act_info.get("action")
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="recon-card {card_cls}">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap">
                            <span style="font-weight:700;color:#e6edf3">{zid} · {item['name']}</span>
                            <span>{_status_pill_html(status)}{act_badge}</span>
                        </div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:0.66rem;color:#8b949e;margin:3px 0">
                            S_img={item['S_img']:.1f} | S_txt={item['S_txt']:.1f} | <b style="color:#e6edf3">Δ={item['delta']:.1f}</b> | S_fused={item['S_fused']:.1f}
                        </div>
                        <div style="font-size:0.71rem;color:#c9d1d9;line-height:1.38">{item['conflict_reason']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                b1, b2, b3, b4 = st.columns([1.15, 1.35, 1.05, 1.05])
                if b1.button("Verify", key=f"verify_{scenario_id}_{zid}", width="stretch"):
                    if _post_zone_action(target_sid, target_base_zid, "Verified", "Verified via Needs Recon queue"):
                        st.toast(f"{zid} marked Verified in SQLite")
                        st.rerun()
                if b2.button("Escalate", key=f"escalate_{scenario_id}_{zid}", width="stretch"):
                    if _post_zone_action(target_sid, target_base_zid, "Escalated to Recon", "Escalated for drone/field recon"):
                        st.toast(f"{zid} Escalated to Recon in SQLite")
                        st.rerun()
                if b3.button("Confirm", key=f"confirm_{scenario_id}_{zid}", width="stretch"):
                    if _post_zone_action(target_sid, target_base_zid, "Confirmed", "Damage severity confirmed"):
                        st.toast(f"{zid} Confirmed in SQLite")
                        st.rerun()
                if b4.button("Inspect", key=f"inspect_{scenario_id}_{zid}", width="stretch"):
                    st.session_state["selected_zone_id"] = zid
                    st.rerun()
    return is_nearest_mode, locate_clicked


# ── Zone Evidence Inspector ──────────────────────────────────────────────────

def render_zone_inspector(zone_props: dict[str, Any], user_loc: tuple[float, float]) -> None:
    zid = zone_props["zone_id"]
    name = zone_props["name"]
    c_status = zone_props.get("conflict_status", "AGREED")
    unc = zone_props.get("uncertainty_interval", [zone_props["S_fused"], zone_props["S_fused"]])
    tags = zone_props.get("urgency_tags", [])
    act_info = zone_props.get("latest_action") or {}
    dkm = _distance_to_zone(zone_props, user_loc)
    near_you_html = (
        f"&nbsp;<span class='tag-chip' style='color:#3fb950;border-color:#238636'>{dkm:.1f} km away</span>"
        if dkm is not None
        else ""
    )

    st.markdown(
        f"""
        <div class="section-header" style="margin-top:0.8rem">
            Zone Evidence Inspector · {zid} — {name} &nbsp; {_status_pill_html(c_status)}
            <span class='tag-chip'>{zone_props.get('hazard_tag','')}</span>
            {near_you_html}
            {f"&nbsp;<span class='status-pill pill-agreed'>SQLite: {act_info['action']}</span>" if act_info.get("action") else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="kpi-row" style="margin-bottom:0.65rem">
            <div class="kpi-tile kpi-high" style="padding:0.6rem 0.85rem">
                <div class="kpi-label">Fused Priority (S_fused)</div>
                <div class="kpi-value" style="font-size:1.35rem">{zone_props['S_fused']:.1f} <span style="font-size:0.75rem;color:#8b949e">#{zone_props.get('ai_priority_rank','-')}</span></div>
                <div class="kpi-sub">Heuristic range [{unc[0]:.1f}–{unc[1]:.1f}]</div>
            </div>
            <div class="kpi-tile kpi-total" style="padding:0.6rem 0.85rem">
                <div class="kpi-label">Vision AI (CLIP)</div>
                <div class="kpi-value" style="font-size:1.35rem">{zone_props['S_img']:.1f}</div>
                <div class="kpi-sub">{zone_props['damage_class']} · C_img {zone_props['C_img']:.2f} · cloud {zone_props['cloud_occlusion_prob']:.0%}</div>
            </div>
            <div class="kpi-tile kpi-medium" style="padding:0.6rem 0.85rem">
                <div class="kpi-label">NLP AI (MiniLM)</div>
                <div class="kpi-value" style="font-size:1.35rem">{zone_props['S_txt']:.1f}</div>
                <div class="kpi-sub">{zone_props['report_count']} reports · C_txt {zone_props['C_txt']:.2f}</div>
            </div>
            <div class="kpi-tile kpi-override" style="padding:0.6rem 0.85rem">
                <div class="kpi-label">Geo Context (K_geo)</div>
                <div class="kpi-value" style="font-size:1.35rem">{zone_props['K_geo']:.1f}</div>
                <div class="kpi-sub">hosp {zone_props['hospital_proximity_km']} km · pop {int(zone_props['population_density']):,}/km²</div>
            </div>
            <div class="kpi-tile kpi-cloud" style="padding:0.6rem 0.85rem">
                <div class="kpi-label">Synthetic reference</div>
                <div class="kpi-value" style="font-size:1.35rem">{zone_props['gt_severity']:.1f} <span style="font-size:0.75rem;color:#8b949e">#{zone_props['gt_priority_rank']}</span></div>
                <div class="kpi-sub">{zone_props['gt_damage_class']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(
        float(zone_props["confidence"]),
        text=f"Overall Multimodal Confidence Meter: {zone_props['confidence']:.0%}",
    )

    t1, t2, t3 = st.columns(3, gap="small")
    with t1:
        st.caption("PRE-DISASTER AERIAL TILE")
        pre_url = _resolve_media_url(zone_props.get("pre_url"))
        if pre_url:
            st.image(pre_url, width="stretch")
    with t2:
        st.caption(f"POST-DISASTER TILE · {zone_props['damage_class'].upper()}")
        post_url = _resolve_media_url(zone_props.get("post_url"))
        if post_url:
            st.image(post_url, width="stretch")
    with t3:
        st.caption("PIXEL DIFFERENCE / LOCAL CONTRAST")
        hm_url = _resolve_media_url(zone_props.get("heatmap_url"))
        if hm_url:
            st.image(hm_url, width="stretch")

    st.plotly_chart(
        stacked_contribution_chart(zone_props),
        width="stretch",
        config={"displayModeBar": False},
        key=f"stack_{zid}",
    )
    c1, c2, c3 = st.columns([1.3, 1.15, 0.95])
    with c1:
        st.plotly_chart(
            clip_probs_chart(zone_props.get("class_probs", {})),
            width="stretch",
            config={"displayModeBar": False},
            key=f"clip_probs_{zid}",
        )
    with c2:
        st.plotly_chart(
            disagreement_bar_chart(zone_props),
            width="stretch",
            config={"displayModeBar": False},
            key=f"disagree_{zid}",
        )
    with c3:
        st.plotly_chart(
            disagreement_gauge_chart(zone_props),
            width="stretch",
            config={"displayModeBar": False},
            key=f"disagree_gauge_{zid}",
        )

    tags_html = "".join(f'<span class="tag-chip">{t}</span>' for t in tags) or '<span class="tag-chip">General Monitoring</span>'
    st.markdown(
        f"""
        <div class="rationale-box">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;color:#58a6ff;letter-spacing:0.1em;margin-bottom:4px">
                FUSION TACTICAL RATIONALE &nbsp;·&nbsp; w_img={zone_props['weights']['w_img']:.2f} &nbsp;|&nbsp;
                w_txt={zone_props['weights']['w_txt']:.2f} &nbsp;|&nbsp; w_geo={zone_props['weights']['w_geo']:.2f}
            </div>
            <div>{zone_props['ai_rationale']}</div>
            <div style="margin-top:6px">{tags_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-header" style="margin-top:0.85rem">Ranked Incident Evidence Quotes (MiniLM-L6)</div>',
        unsafe_allow_html=True,
    )
    for q in zone_props.get("evidence_quotes", []):
        ver_label = q.get("credibility_tier") or ("Official Responder" if q.get("verified") else "Unverified Social")
        ver_col = "#3fb950" if q.get("verified") else "#d29922"
        card_cls = "" if q.get("verified") else "unverified"
        sim_score = q.get("similarity_score", 0.0)
        st.markdown(
            f"""
            <div class="quote-card {card_cls}">
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;color:#8b949e;margin-bottom:3px">
                    <span style="color:{ver_col};font-weight:700">{ver_label}</span> &nbsp;·&nbsp;
                    {q['source_type']} &nbsp;·&nbsp; cred {q['credibility']:.2f} &nbsp;·&nbsp;
                    sim {sim_score:.2f} &nbsp;·&nbsp; sev {q['quote_severity']:.1f} &nbsp;·&nbsp; {q.get('timestamp','')}
                </div>
                <div style="color:#e6edf3">“{q['text']}”</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ── Synthetic Evaluation Tab ──────────────────────────────────────────────

def render_evaluation_tab(scenario_id: str) -> None:
    eval_data = _fetch_evaluation(scenario_id)
    if not eval_data:
        return

    st.info("Synthetic demo references only. No independent ground truth is available here.")
    metrics = eval_data.get("metrics", {})
    st.plotly_chart(
        evaluation_grouped_bar(metrics),
        width="stretch",
        config={"displayModeBar": False},
        key=f"eval_bar_{scenario_id}",
    )

    cols = st.columns(3)
    for idx, (mname, vals) in enumerate(metrics.items()):
        accent = "kpi-override" if mname == "Multimodal Fusion" else "kpi-total" if "Vision" in mname else "kpi-medium"
        with cols[idx]:
            st.markdown(
                f"""
                <div class="kpi-tile {accent}">
                    <div class="kpi-label">{mname}</div>
                    <div class="kpi-value" style="font-size:1.3rem">F1 {vals['f1_score']:.3f}</div>
                    <div class="kpi-sub">
                        P={vals['precision']:.2f} · R={vals['recall']:.2f} · ρ={vals['spearman_rho']:.2f} · NDCG@10={vals['ndcg_at_10']:.2f} · MAE={vals['mae']:.1f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    for hl in eval_data.get("summary_highlights", []):
        st.markdown(f"- {hl}")

    st.markdown(
        '<div class="section-header" style="margin-top:1rem">Per-Zone Audit Table (Fusion vs. Single-Modality Baselines)</div>',
        unsafe_allow_html=True,
    )
    df = pd.DataFrame(eval_data.get("comparison_table", []))
    if not df.empty:
        display_cols = [
            "gt_priority_rank",
            "zone_id",
            "zone_name",
            "gt_damage_class",
            "gt_severity",
            "vision_score",
            "text_score",
            "fused_score",
            "conflict_status",
            "audit_note",
        ]
        st.dataframe(df[display_cols], width="stretch", hide_index=True)

    limitations = eval_data.get("assumptions_and_limitations", [])
    lim_html = "".join(f"<li style='margin-bottom:4px'>{item}</li>" for item in limitations)
    st.markdown(
        f"""
        <div class="limitations-box" style="margin-top:1rem">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.68rem;color:#d29922;letter-spacing:0.12em;margin-bottom:6px">
                TRANSPARENT ASSUMPTIONS &amp; LIMITATIONS
            </div>
            <ul style="margin:0;padding-left:1.2rem">{lim_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Live AI Sandbox Tab ──────────────────────────────────────────────────────

def render_sandbox_tab(scenario_id: str, features: list[dict[str, Any]]) -> None:
    sb_scenario = "cyclone_landfall" if scenario_id == "all" else scenario_id
    sb_features = [f for f in features if f["properties"].get("scenario_id") == sb_scenario] or features

    st.markdown(
        '<div class="section-header">Live Judge Sandbox · Upload Photo &amp;/or Custom Incident Report</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Test real-time CLIP-ViT-B/32 + MiniLM-L6-v2 + Confidence-Weighted Fusion on any custom disaster photo "
        "or field report and observe immediate score, conflict flag, and priority rank shifts."
    )
    zone_options = {
        f["properties"].get("base_zone_id", f["properties"]["zone_id"]): (
            f"{f['properties'].get('base_zone_id', f['properties']['zone_id'])} · {f['properties']['name']} "
            f"(current S_fused={f['properties']['S_fused']:.1f})"
        )
        for f in sb_features
    }

    c_left, c_right = st.columns([1.2, 1.8], gap="medium")
    with c_left:
        target_zone = st.selectbox(
            "Target Zone",
            options=list(zone_options.keys()),
            format_func=lambda k: zone_options[k],
            key="sb_zone",
        )
        uploaded = st.file_uploader(
            "Optional Disaster Photo (PNG/JPG)",
            type=["png", "jpg", "jpeg", "webp"],
            key="sb_image",
        )
        custom_text = st.text_area(
            "Optional Live Incident Report",
            placeholder="e.g., URGENT SOS: concrete building collapsed on school street, 12 civilians trapped under rubble, need rescue immediately!",
            height=110,
            key="sb_text",
        )
        s1, s2 = st.columns(2)
        credibility = s1.slider("Source Credibility", 0.05, 1.0, 0.85, 0.05, key="sb_cred")
        verified = s2.checkbox("Verified Official Source", value=True, key="sb_ver")
        run_btn = st.button("Run Live AI Inference", type="primary", width="stretch")

    with c_right:
        if run_btn:
            if not uploaded and not custom_text.strip():
                st.warning("Upload a photo or enter a custom incident report to run live inference.")
            else:
                with st.spinner("Running live CLIP-ViT-B/32 + MiniLM-L6-v2 + Fusion..."):
                    files = {}
                    if uploaded is not None:
                        files["image"] = (uploaded.name, uploaded.getvalue(), uploaded.type or "image/png")
                    data = {
                        "scenario_id": sb_scenario,
                        "zone_id": target_zone,
                        "custom_text": custom_text,
                        "credibility": str(credibility),
                        "source_type": "official_live_input" if verified else "unverified_social",
                        "verified": "true" if verified else "false",
                    }
                    try:
                        with httpx.Client(trust_env=False, timeout=120) as client:
                            resp = client.post(
                                f"{API_BASE}/api/sandbox/analyze",
                                data=data,
                                files=files if files else None,
                            )
                            resp.raise_for_status()
                            st.session_state["sandbox_result"] = resp.json()
                    except Exception as exc:
                        st.error(f"Sandbox inference failed: {exc}")

        sb = st.session_state.get("sandbox_result")
        if sb:
            before, after, ch = sb["before"], sb["after"], sb["changes"]
            rank_arrow = (
                f"▲ +{ch['rank_shift']} ranks" if ch["rank_shift"] > 0
                else f"▼ {ch['rank_shift']} ranks" if ch["rank_shift"] < 0
                else "No rank change"
            )
            st.markdown(
                f"""
                <div class="kpi-row">
                    <div class="kpi-tile kpi-high" style="padding:0.65rem 0.9rem">
                        <div class="kpi-label">Fused Priority Shift</div>
                        <div class="kpi-value" style="font-size:1.35rem">{before['S_fused']:.1f} → {after['S_fused']:.1f}</div>
                        <div class="kpi-sub">Δ = {ch['delta_S_fused']:+.1f} pts</div>
                    </div>
                    <div class="kpi-tile kpi-total" style="padding:0.65rem 0.9rem">
                        <div class="kpi-label">Priority Rank Shift</div>
                        <div class="kpi-value" style="font-size:1.35rem">#{before['ai_priority_rank']} → #{after['ai_priority_rank']}</div>
                        <div class="kpi-sub">{rank_arrow}</div>
                    </div>
                    <div class="kpi-tile kpi-override" style="padding:0.65rem 0.9rem">
                        <div class="kpi-label">Conflict Flag</div>
                        <div style="margin-top:4px">{_status_pill_html(before['conflict_status'])} → {_status_pill_html(after['conflict_status'])}</div>
                        <div class="kpi-sub">CLIP: {after['damage_class']}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                sandbox_before_after_chart(before, after),
                width="stretch",
                config={"displayModeBar": False},
                key="sb_chart",
            )
            img_c1, img_c2 = st.columns(2)
            with img_c1:
                st.caption("ANALYZED POST IMAGE")
                pu = _resolve_media_url(after.get("post_url"))
                if pu:
                    st.image(pu, width="stretch")
            with img_c2:
                st.caption("UPDATED CHANGE HEATMAP")
                hu = _resolve_media_url(after.get("heatmap_url"))
                if hu:
                    st.image(hu, width="stretch")
            st.markdown(
                f'<div class="rationale-box"><b>Live Tactical Rationale:</b> {after["ai_rationale"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("Submit an image or text report on the left to inspect live before-vs-after AI inference.")


# ── Main Entrypoint ──────────────────────────────────────────────────────────

def main() -> None:
    scen_resp = _fetch_scenarios()
    if not scen_resp:
        render_header({}, None)
        st.warning(
            f"FastAPI backend not reachable at `{API_BASE}`. "
            "Start it with: `python scripts/start_api.py`"
        )
        return

    scenarios = scen_resp.get("scenarios", [])
    overview_meta = scen_resp.get("overview_mode") or {
        "scenario_id": "all",
        "name": "All Disaster Locations (Live Overview)",
        "hazard_tags": [
            "Structural Collapse",
            "Flash Flood",
            "Bridge Washout",
            "Wind Damage",
            "Cloud Occluded",
            "No clear signal",
        ],
    }
    model_status = scen_resp.get("model_status", {})
    scen_map = {s["scenario_id"]: s for s in scenarios}
    scen_map["all"] = overview_meta
    scenario_choices = [s["scenario_id"] for s in scenarios] + ["all"]

    # Top Control Strip
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5, ctrl6 = st.columns([2.2, 1.4, 0.95, 0.95, 0.95, 1.35])
    with ctrl1:
        scenario_id = st.selectbox(
            "Scenario / View",
            options=scenario_choices,
            format_func=lambda sid: scen_map[sid]["name"],
            key="scenario_sel",
        )
    with ctrl2:
        min_conf_pct = st.slider(
            "Min Confidence (%)",
            min_value=0,
            max_value=100,
            value=0,
            step=5,
            key="conf_slider",
        )
    with ctrl3:
        st.write("")
        show_ai = st.checkbox("AI Predictions", value=True, key="tog_ai")
    with ctrl4:
        st.write("")
        show_gt = st.checkbox("Synthetic reference", value=True, key="tog_gt")
    with ctrl5:
        st.write("")
        pin_conflicts = st.checkbox("Pin Conflicts", value=True, key="tog_conf")
    with ctrl6:
        st.write("")
        ex1, ex2 = st.columns(2)
        min_conf = min_conf_pct / 100.0
        csv_bytes = _fetch_export(scenario_id, min_conf, "csv")
        json_bytes = _fetch_export(scenario_id, min_conf, "json")
        if csv_bytes:
            ex1.download_button(
                "CSV",
                data=csv_bytes,
                file_name=f"disasterlens_{scenario_id}.csv",
                mime="text/csv",
                width="stretch",
            )
        if json_bytes:
            ex2.download_button(
                "JSON",
                data=json_bytes,
                file_name=f"disasterlens_{scenario_id}.json",
                mime="application/json",
                width="stretch",
            )

    gps_state = _read_gps_from_query_params()
    # Secondary Map Toolbar: Re-Run Live AI + Hazard Tag Filter + Distance Reference Coords
    tb1, tb2, tb3, tb4 = st.columns([1.25, 1.65, 1.0, 1.0])
    with tb1:
        st.write("")
        if st.button("↻ Re-Run Live AI", type="primary", width="stretch", key="rerun_ai_btn"):
            with st.spinner("Executing fresh CLIP-ViT-B/32 + MiniLM-L6-v2 pass..."):
                recomp = _recompute_zones(scenario_id, min_conf)
                if recomp:
                    st.session_state["last_recompute_ms"] = recomp.get("inference_ms")
                    st.session_state["last_recompute_utc"] = recomp.get("last_run_utc")
                    st.toast(
                        f"Live AI recomputed in {recomp.get('inference_ms', 0):.0f} ms "
                        f"({recomp.get('last_run_utc', '')})"
                    )
                    st.rerun()
    with tb2:
        hazard_options = ["All"] + list(overview_meta.get("hazard_tags", []))
        selected_hazard = st.selectbox("Hazard Filter", options=hazard_options, key="hazard_filter")
    with tb3:
        user_lat = st.number_input(
            "My Lat (LIVE GPS)" if gps_state["is_live"] else "Ref Lat (Fallback)",
            value=float(gps_state["lat"]),
            format="%.4f",
            key="user_lat_in",
        )
    with tb4:
        user_lng = st.number_input(
            "My Lng (LIVE GPS)" if gps_state["is_live"] else "Ref Lng (Fallback)",
            value=float(gps_state["lng"]),
            format="%.4f",
            key="user_lng_in",
        )
    user_loc = (float(user_lat), float(user_lng))
    manual_override = (
        abs(user_loc[0] - float(gps_state["lat"])) > 1e-4
        or abs(user_loc[1] - float(gps_state["lng"])) > 1e-4
    )
    user_is_live_gps = bool(gps_state["is_live"] or manual_override)
    user_accuracy_m = float(gps_state["acc"]) if gps_state["is_live"] and not manual_override else 0.0
    user_ts = str(gps_state["ts"]) if gps_state["is_live"] and not manual_override else ""
    gps_error = gps_state.get("error")

    zones_payload = _fetch_zones(scenario_id, min_conf, selected_hazard)
    if not zones_payload:
        return

    render_header(
        zones_payload.get("model_status", model_status),
        scen_map.get(scenario_id),
        inference_ms=st.session_state.get("last_recompute_ms") or zones_payload.get("inference_ms"),
        last_run_utc=st.session_state.get("last_recompute_utc") or zones_payload.get("last_run_utc"),
    )
    features = zones_payload.get("features", [])
    total_zones = zones_payload.get("total_zones", len(features))
    all_features = (
        features
        if (len(features) == total_zones and selected_hazard == "All")
        else (_fetch_zones(scenario_id, 0.0, "All") or {}).get("features", features)
    )
    eval_preview = _fetch_evaluation(scenario_id)
    mm_f1 = (
        eval_preview.get("metrics", {}).get("Multimodal Fusion", {}).get("f1_score")
        if eval_preview
        else None
    )
    render_kpis(all_features, len(features), multimodal_f1=mm_f1)

    tab_ops, tab_eval, tab_sandbox = st.tabs([
        "🗺 OPERATIONS & EVIDENCE",
        "📊 SYNTHETIC EVALUATION",
        "🧪 LIVE AI SANDBOX",
    ])

    with tab_ops:
        if not features:
            st.warning("No zones match the current confidence / hazard filter.")
        else:
            zone_ids = [
                f["properties"]["zone_id"]
                for f in sorted(features, key=lambda x: x["properties"]["ai_priority_rank"])
            ]
            if st.session_state.get("selected_zone_id") not in zone_ids:
                recon_ids = [q["zone_id"] for q in zones_payload.get("needs_recon_queue", []) if q["zone_id"] in zone_ids]
                st.session_state["selected_zone_id"] = recon_ids[0] if recon_ids else zone_ids[0]

            map_col, queue_col = st.columns([1.85, 1.15], gap="medium")
            with queue_col:
                is_nearest_mode, locate_clicked = render_ranked_and_recon_panel(
                    scenario_id,
                    features,
                    zones_payload.get("needs_recon_queue", []),
                    user_loc,
                    user_is_live_gps=user_is_live_gps,
                    user_accuracy_m=user_accuracy_m,
                    gps_error=gps_error,
                )
                trigger_geo = bool(
                    locate_clicked
                    or st.session_state.pop("gps_manual_trigger", False)
                    or (is_nearest_mode and not user_is_live_gps and not gps_error)
                )
                _render_geolocation_bridge(
                    trigger_request=trigger_geo,
                    sort_key="nearest" if is_nearest_mode else "priority",
                )

            with map_col:
                view_label = (
                    "All Disaster Locations — Visakhapatnam Corridor (54 Zones)"
                    if scenario_id == "all"
                    else f"{scen_map[scenario_id]['name']} — Visakhapatnam Coast (18 Zones)"
                )
                st.markdown(
                    f'<div class="section-header">{view_label} · Native Leaflet GPS + HUD</div>',
                    unsafe_allow_html=True,
                )
                fmap = build_zones_map(
                    features=features,
                    show_ai_predictions=show_ai,
                    show_ground_truth=show_gt,
                    pin_conflict_zones=pin_conflicts,
                    selected_zone_id=st.session_state["selected_zone_id"],
                    user_location=user_loc,
                    user_is_live_gps=user_is_live_gps,
                    user_accuracy_m=user_accuracy_m,
                    user_timestamp=user_ts,
                    fit_nearest=is_nearest_mode,
                    auto_locate_on_load=trigger_geo,
                )
                components.html(fmap.get_root().render(), height=470, scrolling=False)

                st.markdown(
                    """
                    <div class="legend-strip">
                        <span><i class="legend-dot" style="background:#f85149"></i>Critical (75–100)</span>
                        <span><i class="legend-dot" style="background:#d29922"></i>High (50–74)</span>
                        <span><i class="legend-dot" style="background:#58a6ff"></i>Moderate (25–49)</span>
                        <span><i class="legend-dot" style="background:#64748b"></i>Low (0–24)</span>
                        <span><i class="legend-dot" style="background:#2563eb;border-radius:50%"></i>LIVE GPS</span>
                        <span><i class="legend-dot" style="background:#0ea5e9;border:1px dashed #f59e0b;border-radius:50%"></i>DEMO CENTER</span>
                        <span>━ AI Solid (Demo Scenario)</span>
                        <span>╌ Synthetic reference</span>
                        <span>⚡ Conflict · ☁ Occluded · ! Rumor</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            zone_lookup = {f["properties"]["zone_id"]: f["properties"] for f in features}
            sel_col1, _ = st.columns([2.2, 2.8])
            with sel_col1:
                chosen_zid = st.selectbox(
                    "Inspect Zone",
                    options=zone_ids,
                    index=zone_ids.index(st.session_state["selected_zone_id"]),
                    format_func=lambda z: (
                        f"#{zone_lookup[z]['ai_priority_rank']} · {z} {zone_lookup[z]['name']} "
                        f"(S={zone_lookup[z]['S_fused']:.1f}, {zone_lookup[z].get('hazard_tag','')}, "
                        f"{_distance_to_zone(zone_lookup[z], user_loc) or 0.0:.1f} km)"
                    ),
                    key="inspector_select",
                )
                if chosen_zid != st.session_state["selected_zone_id"]:
                    st.session_state["selected_zone_id"] = chosen_zid
            render_zone_inspector(zone_lookup[st.session_state["selected_zone_id"]], user_loc)

    with tab_eval:
        render_evaluation_tab(scenario_id)

    with tab_sandbox:
        render_sandbox_tab(scenario_id, all_features)

    st.markdown(
        """
        <div class="dl-footer">
            DisasterLens AI &nbsp;•&nbsp; Built by <b>Team CodeNove</b> (P. Khadar Khan &amp; N. Satheesh Reddy) &nbsp;•&nbsp;
            IGNITE 2026 Hard Track (PS-4) &nbsp;•&nbsp;
            <a href="https://github.com/PKhadarkhan/DisasterLens-AI" target="_blank">GitHub</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
