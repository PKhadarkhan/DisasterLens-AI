from __future__ import annotations

import json
import math
from typing import Any

import folium

DEFAULT_STUDY_CENTER: tuple[float, float] = (17.6868, 83.2185)  # Visakhapatnam coast fallback


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 (lat, lng) points."""
    try:
        la1, lo1, la2, lo2 = float(lat1), float(lng1), float(lat2), float(lng2)
    except (TypeError, ValueError):
        return float("nan")
    if not all(math.isfinite(v) for v in (la1, lo1, la2, lo2)):
        return float("nan")
    r = 6371.0
    phi1, phi2 = math.radians(la1), math.radians(la2)
    dphi = math.radians(la2 - la1)
    dlambda = math.radians(lo2 - lo1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return r * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def extract_zone_centroid(feature_or_props: dict[str, Any]) -> tuple[float, float] | None:
    """Safely extract (lat, lng) centroid, converting GeoJSON [lng, lat] Polygon/MultiPolygon if needed."""
    props = feature_or_props.get("properties", feature_or_props)
    centroid = props.get("centroid")
    if isinstance(centroid, (list, tuple)) and len(centroid) == 2:
        try:
            lat, lng = float(centroid[0]), float(centroid[1])
            if math.isfinite(lat) and math.isfinite(lng) and -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0:
                return (lat, lng)
        except (TypeError, ValueError):
            pass

    geom = feature_or_props.get("geometry") or {}
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    pts: list[tuple[float, float]] = []
    if gtype == "Polygon" and coords:
        for pt in coords[0]:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                # GeoJSON order is [lng, lat]
                pts.append((float(pt[1]), float(pt[0])))
    elif gtype == "MultiPolygon" and coords:
        for poly in coords:
            if poly and poly[0]:
                for pt in poly[0]:
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        pts.append((float(pt[1]), float(pt[0])))
    if not pts:
        return None
    # Drop closing duplicate vertex if present
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    mean_lat = sum(p[0] for p in pts) / len(pts)
    mean_lng = sum(p[1] for p in pts) / len(pts)
    if not (math.isfinite(mean_lat) and math.isfinite(mean_lng)):
        return None
    return (round(mean_lat, 6), round(mean_lng, 6))


def priority_color(score: float) -> str:
    """Color band mapping: Red (75-100), Amber (50-74), Blue (25-49), Slate (0-24)."""
    if score >= 75.0:
        return "#f85149"
    if score >= 50.0:
        return "#d29922"
    if score >= 25.0:
        return "#58a6ff"
    return "#64748b"


def _compute_bounds(
    features: list[dict[str, Any]],
    user_location: tuple[float, float] | None = None,
    include_user: bool = False,
) -> list[list[float]]:
    lats: list[float] = []
    lngs: list[float] = []
    for feat in features:
        geom = feat.get("geometry") or {}
        if geom.get("type") == "Polygon":
            for pt in (geom.get("coordinates") or [[]])[0]:
                lngs.append(float(pt[0]))
                lats.append(float(pt[1]))
        elif geom.get("type") == "MultiPolygon":
            for poly in geom.get("coordinates") or []:
                if poly and poly[0]:
                    for pt in poly[0]:
                        lngs.append(float(pt[0]))
                        lats.append(float(pt[1]))
    if include_user and user_location is not None:
        lats.append(float(user_location[0]))
        lngs.append(float(user_location[1]))
    if not lats or not lngs:
        c_lat, c_lng = DEFAULT_STUDY_CENTER
        return [[c_lat - 0.05, c_lng - 0.06], [c_lat + 0.05, c_lng + 0.06]]
    return [[min(lats), min(lngs)], [max(lats), max(lngs)]]


def _nearest_bounds(
    features: list[dict[str, Any]],
    user_location: tuple[float, float],
    k: int = 2,
) -> list[list[float]]:
    pts: list[tuple[float, float]] = [(float(user_location[0]), float(user_location[1]))]
    ranked: list[tuple[float, tuple[float, float]]] = []
    for feat in features:
        c = extract_zone_centroid(feat)
        if c is None:
            continue
        d = haversine_km(user_location[0], user_location[1], c[0], c[1])
        if math.isfinite(d):
            ranked.append((d, c))
    ranked.sort(key=lambda x: x[0])
    for _d, c in ranked[:k]:
        pts.append(c)
    lats = [p[0] for p in pts]
    lngs = [p[1] for p in pts]
    # Ensure non-degenerate bbox
    pad_lat = max(0.012, (max(lats) - min(lats)) * 0.15)
    pad_lng = max(0.015, (max(lngs) - min(lngs)) * 0.15)
    return [
        [min(lats) - pad_lat, min(lngs) - pad_lng],
        [max(lats) + pad_lat, max(lngs) + pad_lng],
    ]


def build_zones_map(
    features: list[dict[str, Any]],
    show_ai_predictions: bool = True,
    show_ground_truth: bool = True,
    pin_conflict_zones: bool = True,
    selected_zone_id: str | None = None,
    user_location: tuple[float, float] | None = None,
    user_is_live_gps: bool = False,
    user_accuracy_m: float | None = None,
    user_timestamp: str | None = None,
    fit_nearest: bool = False,
    auto_locate_on_load: bool = False,
) -> folium.Map:
    """Build self-contained HTML Leaflet map with high-z-index live GPS pane, retry logic, and honesty legend."""
    all_bounds = _compute_bounds(features, user_location, include_user=user_is_live_gps)
    active_bounds = (
        _nearest_bounds(features, user_location, k=2)
        if (fit_nearest and user_is_live_gps and user_location is not None and features)
        else all_bounds
    )
    center_lat = (active_bounds[0][0] + active_bounds[1][0]) / 2.0
    center_lng = (active_bounds[0][1] + active_bounds[1][1]) / 2.0

    m = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    if features or user_is_live_gps:
        m.fit_bounds(active_bounds, padding=(36, 36))

    map_var = m.get_name()
    all_bounds_json = json.dumps(all_bounds)
    zone_centroids_js = json.dumps(
        [
            {"id": f["properties"]["zone_id"], "lat": c[0], "lng": c[1]}
            for f in features
            if (c := extract_zone_centroid(f)) is not None
        ]
    )
    initial_user_js = json.dumps(
        {
            "lat": float(user_location[0]),
            "lng": float(user_location[1]),
            "acc": float(user_accuracy_m or 0.0),
            "ts": str(user_timestamp or ""),
            "is_live": bool(user_is_live_gps),
        }
        if user_location is not None
        else None
    )
    fallback_lat, fallback_lng = DEFAULT_STUDY_CENTER
    auto_locate_js = "true" if auto_locate_on_load else "false"
    fit_nearest_js = "true" if fit_nearest else "false"

    # Dedicated CSS + HUD + resilient JS geolocation controller (runs natively inside components.v1.html)
    style_and_hud = folium.Element(
        f"""
        <style>
        html, body {{ margin: 0; padding: 0; background: #0a0e17; overflow: hidden; }}
        .leaflet-tile-pane {{
            filter: brightness(0.68) invert(1) contrast(1.12) hue-rotate(195deg) saturate(0.38);
        }}
        @keyframes dl-pulse {{
            0% {{ transform: translate(16px,-18px) scale(1); opacity: 1; }}
            50% {{ transform: translate(16px,-18px) scale(1.22); opacity: 0.72; }}
            100% {{ transform: translate(16px,-18px) scale(1); opacity: 1; }}
        }}
        .dl-conflict-pin {{ animation: dl-pulse 1.5s ease-in-out infinite; }}

        @keyframes dl-gps-pulse {{
            0% {{ transform: scale(0.92); box-shadow: 0 0 0 0 rgba(37,99,235,0.9); }}
            70% {{ transform: scale(1.08); box-shadow: 0 0 0 18px rgba(37,99,235,0); }}
            100% {{ transform: scale(0.92); box-shadow: 0 0 0 0 rgba(37,99,235,0); }}
        }}
        .dl-gps-dot {{
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: #2563eb;
            border: 3px solid #ffffff;
            animation: dl-gps-pulse 1.6s infinite;
            box-sizing: border-box;
        }}
        .dl-demo-dot {{
            width: 14px;
            height: 14px;
            border-radius: 50%;
            background: #0ea5e9;
            border: 2.5px dashed #f59e0b;
            box-sizing: border-box;
        }}
        .dl-hud {{
            position: fixed;
            top: 10px;
            right: 10px;
            z-index: 2000;
            display: flex;
            gap: 6px;
            flex-wrap: wrap;
            font-family: 'JetBrains Mono', monospace;
        }}
        .dl-hud-btn {{
            background: rgba(13,17,23,0.94);
            color: #e6edf3;
            border: 1px solid #30363d;
            border-radius: 5px;
            padding: 5px 10px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 2px 8px rgba(0,0,0,0.45);
        }}
        .dl-hud-btn:hover {{ border-color: #58a6ff; color: #58a6ff; }}
        .dl-hud-btn.active {{ background: #1f3a5f; border-color: #58a6ff; color: #58a6ff; }}
        .dl-gps-chip {{
            position: fixed;
            bottom: 24px;
            left: 10px;
            z-index: 2000;
            background: rgba(13,17,23,0.94);
            border: 1px solid #30363d;
            color: #c9d1d9;
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
            padding: 4px 10px;
            border-radius: 999px;
            max-width: 340px;
        }}
        .dl-legend {{
            position: fixed;
            bottom: 24px;
            right: 10px;
            z-index: 2000;
            background: rgba(13,17,23,0.92);
            border: 1px solid #30363d;
            border-radius: 6px;
            padding: 6px 9px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 9.5px;
            color: #c9d1d9;
            line-height: 1.5;
            max-width: 255px;
        }}
        </style>

        <div class="dl-hud">
            <button id="dl-locate-btn" class="dl-hud-btn" type="button">◎ Locate Me</button>
            <button id="dl-watch-btn" class="dl-hud-btn" type="button">◉ Watch GPS</button>
            <button id="dl-fit-btn" class="dl-hud-btn" type="button">⤢ Fit All Locations</button>
        </div>
        <div id="dl-gps-status" class="dl-gps-chip">DEMO CENTER (Fallback) — Click Locate Me</div>
        <div class="dl-legend">
            <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#2563eb;border:1.5px solid #fff;margin-right:4px"></span><b>LIVE GPS</b> (your browser location)</div>
            <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#0ea5e9;border:1.5px dashed #f59e0b;margin-right:4px"></span><b>DEMO CENTER</b> (Visakhapatnam fallback)</div>
            <div><span style="color:#f85149;font-weight:700">━</span> <b>AI-Assessed Zone</b> (demo scenario + live CLIP/MiniLM)</div>
            <div><span style="color:#d29922;font-weight:700">╌</span> <b>Synthetic reference</b> (reference evaluation labels)</div>
        </div>

        <script>
        (function() {{
            var allBounds = {all_bounds_json};
            var zoneCentroids = {zone_centroids_js};
            var initialUser = {initial_user_js};
            var fallbackCenter = [{fallback_lat}, {fallback_lng}];
            var autoLocate = {auto_locate_js};
            var fitNearest = {fit_nearest_js};
            var gpsMarker = null;
            var gpsCircle = null;
            var watchId = null;
            var lastCoords = null;

            function getMap() {{
                return window["{map_var}"] || null;
            }}

            function ensureGpsPane(map) {{
                if (!map.getPane("gpsPane")) {{
                    var pane = map.createPane("gpsPane");
                    pane.style.zIndex = 1000;
                    pane.style.pointerEvents = "auto";
                }}
                if (!map.getPane("gpsCirclePane")) {{
                    var cp = map.createPane("gpsCirclePane");
                    cp.style.zIndex = 650;
                    cp.style.pointerEvents = "none";
                }}
            }}

            function haversineKm(lat1, lng1, lat2, lng2) {{
                var R = 6371.0;
                var toRad = Math.PI / 180.0;
                var dLat = (lat2 - lat1) * toRad;
                var dLng = (lng2 - lng1) * toRad;
                var a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
                        Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) *
                        Math.sin(dLng / 2) * Math.sin(dLng / 2);
                return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(Math.max(0, 1 - a)));
            }}

            function setStatus(txt, color) {{
                var el = document.getElementById("dl-gps-status");
                if (el) {{
                    el.textContent = txt;
                    el.style.borderColor = color || "#30363d";
                    el.style.color = color || "#c9d1d9";
                }}
            }}

            function geoErrorMsg(err) {{
                if (!err) return "Geolocation requires localhost or HTTPS in a full browser tab";
                if (err.code === 1) return "Location blocked — allow Location in browser settings";
                if (err.code === 2) return "Device location unavailable — check OS Location settings";
                if (err.code === 3) return "GPS timed out — retry or use approximate fallback";
                return "Location error — " + (err.message || "unavailable");
            }}

            function fitToNearest(map, lat, lng) {{
                var sorted = zoneCentroids
                    .map(function(z) {{ return {{ z: z, d: haversineKm(lat, lng, z.lat, z.lng) }}; }})
                    .sort(function(a, b) {{ return a.d - b.d; }})
                    .slice(0, 2);
                var pts = [[lat, lng]];
                sorted.forEach(function(item) {{ pts.push([item.z.lat, item.z.lng]); }});
                map.fitBounds(L.latLngBounds(pts), {{ padding: [46, 46], maxZoom: 13 }});
            }}

            function plotMarker(lat, lng, acc, ts, isLive, zoomMode) {{
                var map = getMap();
                if (!map) return;
                ensureGpsPane(map);
                if (gpsMarker) map.removeLayer(gpsMarker);
                if (gpsCircle) map.removeLayer(gpsCircle);
                lastCoords = [lat, lng];

                if (isLive) {{
                    gpsCircle = L.circle([lat, lng], {{
                        pane: "gpsCirclePane",
                        radius: Math.max(acc || 45, 30),
                        color: "#3b82f6",
                        fillColor: "#3b82f6",
                        fillOpacity: 0.16,
                        weight: 1.8
                    }}).addTo(map);
                    gpsMarker = L.marker([lat, lng], {{
                        pane: "gpsPane",
                        zIndexOffset: 1000,
                        icon: L.divIcon({{
                            className: "",
                            html: '<div class="dl-gps-dot"></div>',
                            iconSize: [16, 16],
                            iconAnchor: [8, 8]
                        }})
                    }}).addTo(map).bindPopup(
                        "<div style='font-family:Inter,Arial,sans-serif;font-size:12px;line-height:1.45'>" +
                        "<b style='color:#2563eb'>● My Live Location (LIVE GPS)</b><br/>" +
                        "Coords: " + lat.toFixed(5) + ", " + lng.toFixed(5) + "<br/>" +
                        "Accuracy: ±" + Math.round(acc || 0) + " m<br/>" +
                        "Updated: " + (ts || new Date().toLocaleTimeString()) +
                        "</div>"
                    );
                    setStatus("● LIVE GPS (" + lat.toFixed(4) + ", " + lng.toFixed(4) + " ±" + Math.round(acc || 0) + "m)", "#3fb950");
                    if (zoomMode === "nearest") {{
                        fitToNearest(map, lat, lng);
                    }} else if (zoomMode === "fly") {{
                        map.flyTo([lat, lng], Math.max(map.getZoom(), 12), {{ duration: 0.9 }});
                    }}
                }} else {{
                    gpsMarker = L.marker([lat, lng], {{
                        pane: "gpsPane",
                        zIndexOffset: 900,
                        icon: L.divIcon({{
                            className: "",
                            html: '<div class="dl-demo-dot"></div>',
                            iconSize: [14, 14],
                            iconAnchor: [7, 7]
                        }})
                    }}).addTo(map).bindPopup(
                        "<div style='font-family:Inter,Arial,sans-serif;font-size:12px;line-height:1.45'>" +
                        "<b style='color:#d29922'>DEMO CENTER (Fallback)</b><br/>" +
                        "Visakhapatnam Coast: " + lat.toFixed(4) + ", " + lng.toFixed(4) + "<br/>" +
                        "<span style='color:#666'>Not your real GPS — click Locate Me</span>" +
                        "</div>"
                    );
                    setStatus("DEMO CENTER (Fallback) — Visakhapatnam Coast", "#d29922");
                }}
            }}

            function syncParentCoords(lat, lng, acc, ts) {{
                try {{
                    var pLoc = window.parent.location;
                    var url = new URL(pLoc.href);
                    var curLat = parseFloat(url.searchParams.get("gps_lat") || "NaN");
                    var curLng = parseFloat(url.searchParams.get("gps_lng") || "NaN");
                    if (isNaN(curLat) || isNaN(curLng) || haversineKm(curLat, curLng, lat, lng) > 0.05) {{
                        url.searchParams.set("gps_lat", lat.toFixed(6));
                        url.searchParams.set("gps_lng", lng.toFixed(6));
                        url.searchParams.set("gps_acc", String(Math.round(acc || 0)));
                        url.searchParams.set("gps_ts", ts);
                        url.searchParams.set("gps_src", "live");
                        url.searchParams.delete("gps_err");
                        pLoc.replace(url.toString());
                    }}
                }} catch (_e) {{
                    // Sandboxed cross-origin iframe: keep live marker rendered directly on map
                }}
            }}

            function requestGps(zoomMode, syncToApp) {{
                var isSecure = window.isSecureContext || location.hostname === "localhost" || location.hostname === "127.0.0.1";
                if (!navigator.geolocation) {{
                    setStatus("Geolocation requires localhost or HTTPS in a full browser tab", "#f85149");
                    return;
                }}
                if (!isSecure) {{
                    setStatus("Geolocation requires localhost or HTTPS in a full browser tab", "#f85149");
                }}
                setStatus("Locating your current position...", "#58a6ff");

                function onOk(pos) {{
                    var ts = new Date().toISOString().slice(11, 19) + " UTC";
                    plotMarker(pos.coords.latitude, pos.coords.longitude, pos.coords.accuracy, ts, true, zoomMode);
                    if (gpsMarker) gpsMarker.openPopup();
                    if (syncToApp) {{
                        syncParentCoords(pos.coords.latitude, pos.coords.longitude, pos.coords.accuracy, ts);
                    }}
                }}

                navigator.geolocation.getCurrentPosition(
                    onOk,
                    function(err) {{
                        if (err && (err.code === 2 || err.code === 3)) {{
                            setStatus("Retrying approximate location...", "#58a6ff");
                            navigator.geolocation.getCurrentPosition(
                                onOk,
                                function(err2) {{
                                    setStatus(geoErrorMsg(err2), "#d29922");
                                }},
                                {{ enableHighAccuracy: false, timeout: 15000, maximumAge: 60000 }}
                            );
                        }} else {{
                            setStatus(geoErrorMsg(err), "#d29922");
                        }}
                    }},
                    {{ enableHighAccuracy: true, timeout: 8000, maximumAge: 30000 }}
                );
            }}

            function bindHud() {{
                var map = getMap();
                if (!map) {{ setTimeout(bindHud, 120); return; }}

                // Always render initial marker immediately so user/fallback is visible on top
                if (initialUser) {{
                    plotMarker(
                        initialUser.lat,
                        initialUser.lng,
                        initialUser.acc,
                        initialUser.ts,
                        initialUser.is_live,
                        fitNearest && initialUser.is_live ? "nearest" : "none"
                    );
                }} else {{
                    plotMarker(fallbackCenter[0], fallbackCenter[1], 0, "", false, "none");
                }}

                var locBtn = document.getElementById("dl-locate-btn");
                var watchBtn = document.getElementById("dl-watch-btn");
                var fitBtn = document.getElementById("dl-fit-btn");
                if (locBtn) {{
                    locBtn.onclick = function() {{ requestGps("nearest", true); }};
                }}
                if (watchBtn) {{
                    watchBtn.onclick = function() {{
                        if (!navigator.geolocation) {{
                            setStatus("Geolocation requires localhost or HTTPS in a full browser tab", "#f85149");
                            return;
                        }}
                        if (watchId !== null) {{
                            navigator.geolocation.clearWatch(watchId);
                            watchId = null;
                            watchBtn.classList.remove("active");
                            setStatus("Live GPS Watch Paused", "#8b949e");
                        }} else {{
                            setStatus("Watching live GPS...", "#58a6ff");
                            watchId = navigator.geolocation.watchPosition(
                                function(pos) {{
                                    var ts = new Date().toISOString().slice(11, 19) + " UTC";
                                    plotMarker(pos.coords.latitude, pos.coords.longitude, pos.coords.accuracy, ts, true, "none");
                                }},
                                function(err) {{
                                    setStatus(geoErrorMsg(err), "#d29922");
                                }},
                                {{ enableHighAccuracy: false, timeout: 15000, maximumAge: 30000 }}
                            );
                            watchBtn.classList.add("active");
                        }}
                    }};
                }}
                if (fitBtn) {{
                    fitBtn.onclick = function() {{
                        var b = L.latLngBounds(allBounds);
                        if (lastCoords) b.extend(lastCoords);
                        map.fitBounds(b, {{ padding: [34, 34] }});
                    }};
                }}
                if (autoLocate) {{
                    requestGps("nearest", true);
                }}
            }}

            if (document.readyState === "complete") {{
                setTimeout(bindHud, 120);
            }} else {{
                window.addEventListener("load", function() {{ setTimeout(bindHud, 120); }});
            }}
        }})();
        </script>
        """
    )
    m.get_root().html.add_child(style_and_hud)

    if not features:
        return m

    for feat in features:
        props = feat["properties"]
        zid = props["zone_id"]
        name = props["name"]
        sector = props.get("sector_label", "")
        hazard_tag = props.get("hazard_tag", "")
        s_fused = float(props.get("S_fused", 0.0))
        gt_sev = float(props.get("gt_severity", 0.0))
        s_img = float(props.get("S_img", 0.0))
        s_txt = float(props.get("S_txt", 0.0))
        k_geo = float(props.get("K_geo", 0.0))
        conf = float(props.get("confidence", 0.0))
        delta = float(props.get("delta", 0.0))
        c_status = str(props.get("conflict_status", "AGREED"))
        dmg_cls = str(props.get("damage_class", "Unknown"))
        gt_cls = str(props.get("gt_damage_class", "Unknown"))
        ai_rank = props.get("ai_priority_rank", "-")
        gt_rank = props.get("gt_priority_rank", "-")
        latest_act = props.get("latest_action") or {}
        act_label = latest_act.get("action", "")
        centroid = extract_zone_centroid(feat)
        dist_str = ""
        if centroid is not None and user_location is not None:
            dkm = haversine_km(user_location[0], user_location[1], centroid[0], centroid[1])
            if math.isfinite(dkm):
                dist_str = f"<div><b>Distance:</b> {dkm:.1f} km away</div>"

        fill_col = priority_color(s_fused if show_ai_predictions else gt_sev)
        is_selected = zid == selected_zone_id

        popup_html = f"""
        <div style="font-family:Inter,Arial,sans-serif;font-size:12px;color:#e6edf3;
                    background:#0d1117;padding:10px 12px;border-radius:6px;
                    border:1px solid {fill_col};min-width:240px;line-height:1.45">
            <div style="font-weight:700;font-size:13px;color:{fill_col};margin-bottom:2px">
                {zid} · {name}
            </div>
            {f'<div style="color:#8b949e;font-size:10px;margin-bottom:4px">{sector} · {hazard_tag}</div>' if sector or hazard_tag else ''}
            <div><b>AI Fused:</b> {s_fused:.1f}/100 (Rank #{ai_rank}, conf {conf:.0%})</div>
            {dist_str}
            <div><b>Vision (CLIP):</b> {s_img:.1f} · {dmg_cls}</div>
            <div><b>Text (MiniLM):</b> {s_txt:.1f} · <b>K_geo:</b> {k_geo:.1f}</div>
            <div><b>Delta:</b> {delta:.1f} · <b>Status:</b> {c_status}</div>
            <div style="margin-top:4px;padding-top:4px;border-top:1px solid #30363d;color:#8b949e">
                <b>Synthetic reference:</b> {gt_sev:.1f}/100 ({gt_cls}, Rank #{gt_rank})
            </div>
            {f'<div style="margin-top:4px;color:#3fb950"><b>Decision:</b> {act_label}</div>' if act_label else ''}
        </div>
        """

        tooltip_text = (
            f"{zid} {name} | {hazard_tag} | AI: {s_fused:.1f} (#{ai_rank}) | "
            f"Demo: {gt_sev:.1f} (#{gt_rank}) | {c_status}"
        )

        if show_ai_predictions:
            folium.GeoJson(
                {"type": "Feature", "geometry": feat["geometry"], "properties": {"zone_id": zid}},
                name=f"AI_{zid}",
                style_function=lambda _x, fc=fill_col, sel=is_selected: {
                    "fillColor": fc,
                    "color": "#ffffff" if sel else fc,
                    "weight": 4 if sel else 2,
                    "fillOpacity": 0.50 if sel else 0.34,
                },
                tooltip=folium.Tooltip(tooltip_text, sticky=False),
                popup=folium.Popup(popup_html, max_width=300),
            ).add_to(m)

        if show_ground_truth:
            gt_col = priority_color(gt_sev)
            folium.GeoJson(
                {"type": "Feature", "geometry": feat["geometry"], "properties": {"zone_id": zid}},
                name=f"GT_{zid}",
                style_function=lambda _x, gc=gt_col, show_ai=show_ai_predictions: {
                    "fillColor": gc if not show_ai else "transparent",
                    "color": gc,
                    "weight": 2.2,
                    "dashArray": "6 6",
                    "fillOpacity": 0.30 if not show_ai else 0.0,
                },
                tooltip=folium.Tooltip(tooltip_text, sticky=False),
                popup=folium.Popup(popup_html, max_width=300),
            ).add_to(m)

        if centroid is not None:
            lat, lng = centroid
            gt_badge = (
                f"<span style='background:#0d1117;border:1px dashed {priority_color(gt_sev)};"
                f"color:{priority_color(gt_sev)};padding:0 3px;border-radius:2px;font-size:9px;margin-left:2px'>Demo</span>"
                if show_ground_truth
                else ""
            )
            short_id = zid.replace("CYC_", "C·").replace("FF_", "F·").replace("CLD_", "S·")
            label_html = (
                f"<div style='font-family:JetBrains Mono,monospace;font-size:9.5px;font-weight:700;"
                f"color:#e6edf3;text-shadow:0 1px 3px #000;white-space:nowrap;text-align:center;"
                f"transform:translate(-50%,-50%)'>"
                f"{short_id} {s_fused:.0f}{gt_badge}</div>"
            )
            folium.Marker(
                location=[lat, lng],
                icon=folium.DivIcon(html=label_html, icon_size=(76, 20), icon_anchor=(38, 10)),
                popup=folium.Popup(popup_html, max_width=300),
            ).add_to(m)

            if pin_conflict_zones and props.get("is_needs_recon"):
                icon_col = (
                    "#f85149"
                    if c_status == "CONFLICT_DETECTED"
                    else "#c297ff"
                    if c_status == "VISUAL_OCCLUDED"
                    else "#d29922"
                )
                badge_sym = (
                    "⚡"
                    if c_status == "CONFLICT_DETECTED"
                    else "☁"
                    if c_status == "VISUAL_OCCLUDED"
                    else "!"
                )
                warn_html = (
                    f"<div class='dl-conflict-pin' style='background:{icon_col};color:#0d1117;font-weight:900;"
                    f"font-size:11px;width:19px;height:19px;border-radius:50%;text-align:center;"
                    f"line-height:19px;border:2px solid #0d1117;box-shadow:0 0 10px {icon_col};"
                    f"transform:translate(16px,-18px)'>{badge_sym}</div>"
                )
                folium.Marker(
                    location=[lat, lng],
                    icon=folium.DivIcon(html=warn_html, icon_size=(20, 20), icon_anchor=(10, 10)),
                    tooltip=f"{zid} {c_status} (Δ={delta:.1f})",
                    popup=folium.Popup(popup_html, max_width=300),
                ).add_to(m)

    return m
