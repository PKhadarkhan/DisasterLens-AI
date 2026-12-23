"""
Satellite image fetcher using NASA GIBS (WMTS) and fallback options.
All fetched images are clearly labelled with source, date and type.
Never presents generated images as real satellite data.
"""
import io
import json
import math
import time
import urllib.request
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from PIL import Image
import numpy as np

CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "satellite_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# NASA GIBS WMTS endpoint (no key required, public)
GIBS_BASE = "https://gibs.earthdata.nasa.gov/wmts/epsg4326/best"

# Layer presets: (layer_name, format, matrix_set, resolution_degrees)
GIBS_LAYERS = {
    "MODIS Terra True Color": ("MODIS_Terra_CorrectedReflectance_TrueColor", "jpg", "250m", 0.00223),
    "MODIS Aqua True Color":  ("MODIS_Aqua_CorrectedReflectance_TrueColor",  "jpg", "250m", 0.00223),
    "VIIRS SNPP True Color":  ("VIIRS_SNPP_CorrectedReflectance_TrueColor",   "jpg", "250m", 0.00223),
}

DEFAULT_LAYER = "MODIS Terra True Color"


def _lon_lat_to_tile(lon, lat, zoom):
    """Convert geographic coords to WMTS EPSG:4326 tile row/col."""
    if not (-180 <= lon <= 180 and -90 <= lat <= 90 and type(zoom) is int and 2 <= zoom <= 8):
        raise ValueError("Invalid geographic coordinates or zoom (2–8).")
    # GIBS geographic 250m matrix, top-left origin (-180,90), 512 pixels/tile.
    span = 288.0 / 2**zoom
    return (min(int((lon + 180) / span), round(360 / span) - 1),
            min(int((90 - lat) / span), round(180 / span) - 1))


def _gibs_tile_url(layer_id, fmt, matrix_set, date_str, zoom, col, row):
    return (f"{GIBS_BASE}/{layer_id}/default/{date_str}/{matrix_set}"
            f"/{zoom}/{row}/{col}.{fmt}")


def _fetch_url(url: str, timeout: int = 15) -> Optional[bytes]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DisasterLensAI/1.0 (hackathon demo)"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


def fetch_gibs_image(lat, lon, date_str, layer_name=DEFAULT_LAYER, zoom=6, tiles_wide=3, tiles_tall=3):
    def response(img=None, error=None, cached=False):
        return dict(image=img, source="NASA GIBS (cached)" if cached else "NASA GIBS (WMTS)",
                    date=date_str, layer=layer_name, cached=cached, error=error)

    try:
        col, row = _lon_lat_to_tile(lon, lat, zoom)
        if datetime.strptime(date_str, "%Y-%m-%d").date().isoformat() != date_str:
            raise ValueError
        layer_id, fmt, matrix_set, _ = GIBS_LAYERS[layer_name]
        max_col, max_row = _lon_lat_to_tile(180, -90, zoom)
        if any(type(x) is not int or not 1 <= x <= 5 for x in (tiles_wide, tiles_tall)):
            raise ValueError
        if tiles_wide > max_col + 1 or tiles_tall > max_row + 1:
            raise ValueError
    except (ValueError, TypeError, KeyError):
        return response(error="Check coordinates, date, layer, tile count and zoom.")
    left = col - tiles_wide // 2
    top = min(max(0, row - tiles_tall // 2), max_row + 1 - tiles_tall)
    path = CACHE_DIR / f"geo2_{layer_id}_{date_str}_{zoom}_{left}_{top}_{tiles_wide}x{tiles_tall}.png"
    size = (512 * tiles_wide, 512 * tiles_tall)
    if path.is_file():
        try:
            with Image.open(path) as cached:
                if cached.size == size:
                    return response(cached.convert("RGB"), cached=True)
        except OSError:
            pass
    mosaic = Image.new("RGB", size)
    for y in range(tiles_tall):
        for x in range(tiles_wide):
            url = _gibs_tile_url(layer_id, fmt, matrix_set, date_str, zoom,
                                 (left + x) % (max_col + 1), top + y)
            data = _fetch_url(url, timeout=12)
            try:
                with Image.open(io.BytesIO(data or b"")) as tile:
                    if tile.size != (512, 512):
                        raise ValueError
                    mosaic.paste(tile.convert("RGB"), (512 * x, 512 * y))
            except (OSError, ValueError, Image.DecompressionBombError):
                return response(error=f"Incomplete imagery for {date_str}. Check provider coverage and connectivity.")
    try:
        mosaic.save(path, "PNG")
    except OSError:
        pass  # Cache is optional.
    return response(mosaic)


def fetch_before_after(lat: float, lon: float,
                       before_date: str, after_date: str,
                       layer_name: str = DEFAULT_LAYER) -> dict:
    """Fetch a before+after pair. Returns dict with before, after, source info."""
    before = fetch_gibs_image(lat, lon, before_date, layer_name)
    after  = fetch_gibs_image(lat, lon, after_date,  layer_name)
    return dict(before=before, after=after, layer=layer_name,
                before_date=before_date, after_date=after_date)


def image_change_stats(before_img: Image.Image, after_img: Image.Image) -> dict:
    """
    Compute change statistics between two PIL images.
    Returns change_pct, image_score, heatmap (PIL), reliability.
    """
    # Resize to common size (smaller of the two)
    w = min(before_img.width, after_img.width)
    h = min(before_img.height, after_img.height)
    b = np.asarray(before_img.resize((w, h)).convert("RGB"), dtype=np.int16)
    a = np.asarray(after_img.resize((w, h)).convert("RGB"), dtype=np.int16)

    diff = np.abs(b - a).mean(axis=2).astype(np.float32)

    from engine.analysis import array_evidence
    image_score, reliability, note = array_evidence(b, a, True)
    if image_score is None:
        return dict(change_pct=None, image_score=None, heatmap=None, reliability=0., warning=note)

    # Changed-pixel threshold: 35 intensity units
    changed_mask = (diff > 35)
    change_pct = float(changed_mask.mean()) * 100.0

    # Heatmap
    norm = np.clip(diff / 80.0, 0, 1)
    s, v = 0.85, 0.9
    hue = (1.0 - norm) * 0.33
    h6 = hue * 6.0
    hi = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = np.full_like(norm, v * (1.0 - s))
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    vv = np.full_like(norm, v)
    Rs = [vv, q, p, p, t, vv]; Gs = [t, vv, vv, q, p, p]; Bs = [p, p, t, vv, vv, q]
    R = np.zeros_like(norm); G = np.zeros_like(norm); B = np.zeros_like(norm)
    for idx in range(6):
        m = (hi == idx)
        R[m] = Rs[idx][m]; G[m] = Gs[idx][m]; B[m] = Bs[idx][m]
    heatmap = Image.fromarray((np.stack([R, G, B], axis=2) * 255).clip(0, 255).astype(np.uint8), "RGB")

    return dict(change_pct=round(change_pct, 2), image_score=image_score, image_evidence=note,
                heatmap=heatmap, reliability=reliability, warning=None)
