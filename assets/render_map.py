"""Rebuild the offline Web Mercator illustration from an Overpass JSON extract.

Run with the raw OSM JSON path as the only argument. See docs/frontend.md for bounds
and tags. Only the rendered illustration is required at runtime.
"""
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WEST, SOUTH, EAST, NORTH = 82.82, 17.49, 83.84, 18.09
SCALE = 4096


def mercator(lat):
    return math.degrees(math.asinh(math.tan(math.radians(lat))))


def xy(lon, lat):
    return round((lon - WEST) * SCALE), round((mercator(NORTH) - mercator(lat)) * SCALE)


def build(raw):
    shapes = json.loads(Path(raw).read_text(encoding="utf8"))["elements"]
    width, height = xy(EAST, SOUTH)
    base = Image.new("RGB", (width, height), "#0c2339")
    draw = ImageDraw.Draw(base)
    paths = {}
    for way in shapes:
        tags = way["tags"]
        style = tags.get("natural") or tags.get("highway") or tags.get("landuse") or "rail"
        points = [xy(v["lon"], v["lat"]) for v in way["geometry"]]
        paths.setdefault(style, []).append(points)
    segments = {p[0]: p for p in paths["coastline"] if p[0] != p[-1]}
    start = min(segments, key=lambda p: p[0])
    coast = segments.pop(start)
    while coast[-1] in segments:
        coast.extend(segments.pop(coast[-1])[1:])
    coast = [xy(83.03, 17.46), xy(83.13, 17.53)] + coast + [xy(83.7, 18.11)]
    for w, color in [(640, "#0e283f"), (420, "#102d47"), (233, "#12324d"),
                     (90, "#153954"), (18, "#20516a"), (5, "#35718a")]:
        draw.line(coast, color, w, joint="curve")
    draw.polygon([(0, height)] + coast + [(0, 0)], "#213449")
    for kind, fill in [("industrial", "#2c3c50"), ("wood", "#193e41"),
                       ("forest", "#193e41"), ("water", "#10304b")]:
        for points in paths.get(kind, []):
            if len(points) >= 3 and points[0] == points[-1]:
                draw.polygon(points, fill)
    for kind, w, color in [("rail", 2, "#3c5365"), ("tertiary", 3, "#455972"),
                           ("secondary_link", 3, "#54667b"), ("secondary", 4, "#54667b"),
                           ("primary_link", 4, "#5c7189"), ("primary", 5, "#63788c"),
                           ("trunk_link", 5, "#62768a"), ("trunk", 7, "#8191a3")]:
        for pts in paths.get(kind, []):
            draw.line(pts, color, w, joint="curve")
    for lon, lat, name, size in [
        (83.164, 17.782, "PENDURTHI", 24), (83.318, 17.684, "VISAKHAPATNAM", 29),
        (83.455, 17.731, "B a y   o f   B e n g a l", 30), (83.231, 17.879, "ANANDAPURAM", 23),
        (83.395, 17.854, "KAPULUPPADA", 21), (83.135, 17.655, "KURMANNAPALEM", 20),
        (83.12, 17.832, "SABBAVARAM", 21), (83.094, 17.726, "ANAKAPALLE RD", 21),
        (83.285, 17.802, "KAMBALAKONDA", 20)
    ]:
        try:
            font = ImageFont.truetype("segoeuisl.ttf" if name.startswith("B a") else "segoeuib.ttf", size)
        except OSError:
            font = ImageFont.load_default(size)
        draw.text(xy(lon, lat), name, font=font, anchor="mm",
                  fill="#6191ac" if name.startswith("B a") else "#8299af",
                  stroke_width=3, stroke_fill="#192f42")
    base.save(Path(__file__).with_name("vizag.webp"), quality=93, method=6)


if __name__ == "__main__":
    build(sys.argv[1])
