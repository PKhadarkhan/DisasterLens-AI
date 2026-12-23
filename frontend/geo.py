"""Offline, labelled Visakhapatnam map. No browser tile or CDN requests."""
from base64 import b64encode
from functools import lru_cache
from html import escape

import folium
from streamlit_folium import st_folium

from frontend.records import COLORS, ROOT, IMPORTED

BOUNDS = [[17.49, 82.82], [18.09, 83.84]]
CENTER = (17.787, 83.326)


@lru_cache(maxsize=3)
def uri(name, content_type):
    data = (ROOT / "assets" / name).read_bytes()
    return f"data:{content_type};base64," + b64encode(data).decode("ascii")


def build_map(rows):
    grid = bool(rows and rows[0]["scenario_id"] in IMPORTED)
    local = all(BOUNDS[0][0] <= r["latitude"] <= BOUNDS[1][0] and
                BOUNDS[0][1] <= r["longitude"] <= BOUNDS[1][1] for r in rows)
    coords = [[r["latitude"], r["longitude"]] for r in rows]
    center = [sum(c)/len(c) for c in zip(*coords)] if coords else CENTER
    chart = folium.Map(location=center, tiles=None, zoom_start=12 if grid else 11,
                       min_zoom=3, max_zoom=16, zoom_snap=.25, zoom_delta=.5,
                       scroll_wheel_zoom=False, control_scale=False)
    if len(coords) > 1:
        chart.fit_bounds(coords, padding=(84, 45), max_zoom=14)
    chart.default_js = [("leaflet", uri("leaflet/leaflet.js", "application/javascript"))]
    chart.default_css = [("leaflet_css", uri("leaflet/leaflet.css", "text/css"))]
    chart.get_root().header.add_child(folium.Element("""
    <style>
      .leaflet-container{background:#0c2339;font-family:'Segoe UI',sans-serif}
      .leaflet-bar a,.leaflet-bar a:hover{background:#142134;color:#eaf4ff;border-color:#34445a}
      .leaflet-bar{border-radius:8px!important;overflow:hidden}
      .leaflet-control-attribution,.leaflet-control-scale-line{background:#101d2ee6!important;
       color:#c5d3e5!important;font-size:10px;border-color:#c5d3e5!important}
      .leaflet-control-attribution a{color:#aed6df}
      .dl-dot {background:var(--color);border:2px solid #fff;box-sizing:border-box;
        width:17px;height:17px;border-radius:50%;position:relative;
        box-shadow:0 0 0 7px color-mix(in srgb,var(--color) 32%,transparent),0 0 0 14px color-mix(in srgb,var(--color) 14%,transparent)}
      .dl-dot span{font-size:12px;position:absolute;white-space:nowrap;top:-6px;
        color:#f7faff;background:#0e182bea;padding:3px 8px 4px;border-radius:5px;
        box-shadow:0 1px 5px #060c1966;border:1px solid #40546d;font-weight:600}
      .dl-pin:hover,.dl-pin:focus{z-index:1000!important}
      .dl-pin.zone .dl-dot span{left:-11px!important;top:18px!important;font-size:10px;display:block;padding:1px 6px}
      .dl-pin:hover span,.dl-pin:focus span{background:#050e1f;border-color:var(--color)}
      @media(max-width:540px){.dl-dot span{font-size:11px}.dl-pin.bheemili span{right:21px!important;left:auto!important}}
      @media(max-width:520px){
        .dl-pin.gajuwaka span{left:21px;right:auto!important;top:-20px}
        .dl-pin.rushikonda span{left:auto!important;right:21px}
        .dl-pin.simha span{left:19px;right:auto!important;top:-27px}
        .dl-dot span{font-size:10px;padding:2px 4px}
      }
      @media(max-width:380px){.dl-pin.mvp span{top:13px;left:-18px!important}}
    </style>"""))
    if local:
        folium.raster_layers.ImageOverlay(
            uri("vizag.webp", "image/webp"), bounds=BOUNDS, name="Visakhapatnam",
            attr='&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap contributors · ODbL</a>',
            interactive=False, pixelated=False,
        ).add_to(chart)
    for r in rows:
        name = escape(r["location"])
        side = "right" if r["location"] in {"Dwaraka Nagar", "Madhurawada", "Simhachalam", "Gajuwaka"} else "left"
        css = "dl-pin " + {"Bheemili":"bheemili", "Gajuwaka":"gajuwaka",
                            "Rushikonda":"rushikonda", "Simhachalam":"simha",
                            "MVP Colony":"mvp"}.get(r["location"], "")
        if grid:
            css = "dl-pin zone"
        label = name.split(" · ")[0] if grid else name
        html = (f'<div class="dl-dot" style="--color:{COLORS[r["priority"]]}">'
                f'<span style="{side}:21px">{label}</span></div>')
        score = "Unassessed" if r["priority_score"] is None else f'{r["priority_score"]:.1f} pts'
        note = " · Check disagreement" if r["conflict"] else ""
        title = f'{name} · {r["priority"]} · {score} · {r["confidence"]:.1f}% confidence{note}' 
        folium.Marker([r["latitude"], r["longitude"]], title=title, alt=title,
                      icon=folium.DivIcon(html=html, icon_size=(17, 17), icon_anchor=(8, 8),
                                         class_name=css)).add_to(chart)
    return chart


def marker_location(event, rows):
    if not event or not (point := event.get("last_object_clicked")):
        return None
    for r in rows:
        if (abs(point["lat"] - r["latitude"]) < 1e-5
                and abs(point["lng"] - r["longitude"]) < 1e-5):
            return r["location"]
    return None


def show_map(rows, key, height):
    event = st_folium(build_map(rows), height=height, key=key, use_container_width=True,
                      returned_objects=["last_object_clicked"])
    return marker_location(event, rows)
