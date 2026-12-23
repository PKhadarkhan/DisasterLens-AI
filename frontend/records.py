"""Contract checks and display projections. All scores come from the input rows."""
import csv
import io
import math
from datetime import datetime, timedelta
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("cyclone", "flood", "landslide")
IMPORTED = {"port_cyclone":"Port cyclone", "flash_flood":"Flash flood", "cloud_cover":"Cloud cover"}
from engine.nasa_cases import HISTORICAL
DEMO = {"vijayawada_floods": "Vijayawada Floods 2024 \u2013 Demo"}
COLORS = {"Critical": "#FF6578", "High": "#FF995A", "Moderate": "#F6CD61",
          "Low": "#34D6B6", "Unassessed": "#A0B1CA"}
FIELDS = (
    "scenario_id", "location", "latitude", "longitude", "image_path", "before_image_path",
    "report", "image_source", "report_source", "data_kind", "image_score", "text_score",
    "image_contribution", "text_contribution", "priority_score", "priority", "confidence",
    "conflict", "review_required", "explanation", "assessment_timestamp"
)
METHODS = {"image_only": "Image only", "text_only": "Text only", "fused": "Fused"}
METRICS = ("precision", "recall", "f1")


def number(value, low=0, high=100):
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def local_path(value):
    """Reject remote, absolute and traversal paths, including Windows shares."""
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        return None
    path = PureWindowsPath(value)
    if path.anchor or ":" in value or ".." in path.parts:
        return None
    try:
        resolved = ROOT.joinpath(*path.parts).resolve()
        return resolved if resolved.is_relative_to(ROOT) else None
    except (ValueError, OSError, RuntimeError):
        return None


def urgent(row):
    return row["text_score"] is not None and row["text_score"] >= 80


def validate(rows, scenario):
    if scenario not in (*SCENARIOS, *IMPORTED, *HISTORICAL, *DEMO) or not isinstance(rows, list):
        raise ValueError("Expected a list of records for a supported scenario.")
    seen = set()
    for i, r in enumerate(rows, 1):
        prefix = f"Record {i}"
        if not isinstance(r, dict) or not set(FIELDS).issubset(r):
            raise ValueError(f"{prefix} is missing required fields.")
        for field in ("location", "explanation", "assessment_timestamp"):
            if not isinstance(r[field], str) or not r[field].strip():
                raise ValueError(f"{prefix} needs a valid {field}.")
        name = r["location"].strip().casefold()
        if name in seen or r["scenario_id"] != scenario:
            raise ValueError(f"{prefix} has a duplicate location or mismatched scenario.")
        seen.add(name)
        if not number(r["latitude"], -90, 90) or not number(r["longitude"], -180, 180):
            raise ValueError(f"{prefix} has invalid coordinates.")
        if r["priority"] not in COLORS or r["data_kind"] not in ("simulated", "mixed", "public"):
            raise ValueError(f"{prefix} has an unknown priority or data kind.")
        if not number(r["confidence"]) or any(type(r[f]) is not bool for f in ("review_required", "conflict")):
            raise ValueError(f"{prefix} has invalid confidence or flags.")
        for field in ("image_path", "before_image_path"):
            if r[field] is not None and local_path(r[field]) is None:
                raise ValueError(f"{prefix} has an unsafe image path.")
        for field in ("report", "image_source", "report_source"):
            if r[field] is not None and (not isinstance(r[field], str) or not r[field].strip()):
                raise ValueError(f"{prefix} has invalid {field}. Use null for missing data.")
        for modality, evidence, source in (("image", "image_path", "image_source"),
                                           ("text", "report", "report_source")):
            score, points = r[modality + "_score"], r[modality + "_contribution"]
            if r[evidence] and not r[source]:
                raise ValueError(f"{prefix} needs {source}.")
            if score is None and points is None:
                continue
            if not r[evidence] or not number(score) or not number(points):
                raise ValueError(f"{prefix} has invalid {modality} scores or contributions.")
        available = sum(r[f] is not None for f in ("image_score", "text_score"))
        if available == 0:
            if r["priority"] != "Unassessed" or r["priority_score"] is not None or r["confidence"] != 0:
                raise ValueError(f"{prefix} must be unassessed with zero confidence.")
        elif not number(r["priority_score"]) or r["priority"] == "Unassessed":
            raise ValueError(f"{prefix} needs an assessed priority and score.")
        if r["conflict"] and available < 2:
            raise ValueError(f"{prefix} cannot compare missing evidence.")
        if (available == 1 or r["conflict"] or urgent(r)) and not r["review_required"]:
            raise ValueError(f"{prefix} needs a review flag.")
        try:
            if datetime.fromisoformat(r["assessment_timestamp"]).utcoffset() != timedelta(0):
                raise ValueError
        except ValueError:
            raise ValueError(f"{prefix} needs a UTC timestamp.") from None
    return rows


def valid_metrics(data):
    if not isinstance(data, dict) or type(data.get("n")) is not int or data["n"] <= 0:
        return False
    for field in ("reference_type", "positive_class"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            return False
    return all(isinstance(data.get(method), dict)
               and all(k in data[method] and (data[method][k] is None or number(data[method][k], 0, 1))
                       for k in METRICS) for method in METHODS)


def ranked(rows, minimum=0, priorities=(), locations=()):
    visible = (r for r in rows if r["confidence"] >= minimum
               and (not priorities or r["priority"] in priorities)
               and (not locations or r["location"] in locations))
    return sorted(visible, key=lambda r: (r["priority_score"] is None,
                                          -(r["priority_score"] or 0), r["location"].casefold()))


def exports(all_rows, visible):
    full = ranked(all_rows)
    return {"Filtered": visible, "Full": full,
            "Critical": [r for r in full if r["priority"] == "Critical"],
            "Conflict": [r for r in full if r["conflict"]]}


def csv_bytes(rows):
    def safe(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(FIELDS)
    writer.writerows([safe(r[f]) for f in FIELDS] for r in rows)
    return output.getvalue().encode("utf-8-sig")


def modality_ranks(rows):
    """Competition ranks among visible nonmissing scores. Ties share rank."""
    def position(r, key):
        score = r[key]
        if score is None:
            return None
        return 1 + sum(other[key] is not None and other[key] > score for other in rows)
    return {r["location"]: tuple(position(r, k) for k in ("image_score", "text_score", "priority_score"))
            for r in rows}
