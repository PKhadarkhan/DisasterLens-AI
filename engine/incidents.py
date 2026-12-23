"""
Incident report collector: NASA EONET, ReliefWeb, manual upload and built-in demo data.
All sources clearly labelled. No invented casualty or population numbers.
"""
import json
import os
import re
import urllib.error
import http.client
import sqlite3
import urllib.request
import urllib.parse
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "incidents.sqlite3"


def _incidents_db(path=None):
    p = path or DB_PATH
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "ab"):
            pass
        return p
    except OSError:
        import tempfile
        return Path(tempfile.gettempdir()) / "disasterlens_incidents.sqlite3"


# ── Database ──────────────────────────────────────────────────────────────────

def _init_db(path=None):
    path = _incidents_db(path)
    with closing(sqlite3.connect(str(path))) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS reports(
            id        INTEGER PRIMARY KEY,
            source    TEXT NOT NULL,
            title     TEXT NOT NULL,
            location  TEXT,
            latitude  REAL,
            longitude REAL,
            date      TEXT,
            disaster  TEXT,
            summary   TEXT,
            url       TEXT,
            raw_json  TEXT,
            added_at  TEXT NOT NULL,
            UNIQUE(source, title, date)
        );
        """)
    return path


def save_reports(reports: list, path=None):
    """Insert new reports; silently skip duplicates."""
    path = _init_db(path)
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(str(path))) as db, db:
        for r in reports:
            db.execute(
                    "INSERT OR IGNORE INTO reports(source,title,location,latitude,longitude,"
                    "date,disaster,summary,url,raw_json,added_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (r.get("source",""), r.get("title",""), r.get("location",""),
                     r.get("latitude"), r.get("longitude"),
                     r.get("date",""), r.get("disaster",""),
                     r.get("summary",""), r.get("url",""),
                     json.dumps(r), now)
                )
        return db.total_changes


def load_reports(location: str = None, disaster: str = None, limit: int = 50, path=None) -> list:
    _init_db(path)
    path = _incidents_db(path)
    with closing(sqlite3.connect(str(path))) as db:
        db.row_factory = sqlite3.Row
        q = "SELECT * FROM reports WHERE 1=1"
        args = []
        if location:
            q += " AND (location LIKE ? OR title LIKE ?)"
            args += [f"%{location}%", f"%{location}%"]
        if disaster:
            q += " AND disaster = ?"
            args.append(disaster)
        q += " ORDER BY date DESC, id DESC LIMIT ?"
        args.append(limit)
        rows = db.execute(q, args).fetchall()
        return [dict(r) for r in rows]


# ── NASA EONET ─────────────────────────────────────────────────────────────────

class ReportError(Exception):
    """A provider failure is different from a successful search with no matches."""


def _items(request, field, provider):
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = {400: "query rejected", 401: "access denied", 403: "access denied",
                  410: "endpoint retired", 429: "rate limit reached"}.get(exc.code, "provider error")
        if provider == "ReliefWeb" and exc.code in (400, 401, 403):
            detail += ". Check your approved RELIEFWEB_APPNAME"
        raise ReportError(f"{provider} HTTP {exc.code} · {detail}.") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise ReportError(f"{provider} connection failed or timed out.") from exc
    except ValueError as exc:
        raise ReportError(f"{provider} returned invalid JSON.") from exc
    if not isinstance(body, dict) or not isinstance(body.get(field), list) or body.get("error"):
        raise ReportError(f"{provider} returned an unexpected response.")
    return body[field]


def safe_link(value):
    try:
        url = urllib.parse.urlsplit(value)
        return bool(url.scheme in ("http", "https") and url.hostname and not url.username
                    and not re.search(r"[\s<>\\]", value))
    except (TypeError, ValueError, AttributeError):
        return False


def _location(value):
    if not value.strip():
        raise ReportError("Enter a country or region.")
    return value.strip()


def fetch_eonet(disaster_type="Floods", days=90, limit=20, *, location="India"):
    """Bounded event-title search. EONET has no reliable event country field."""
    location = _location(location)
    category = {"Floods": "floods", "Cyclone": "severeStorms", "Earthquake": "earthquakes",
                "Wildfire": "wildfires", "Landslide": "landslides"}[disaster_type]
    query = urllib.parse.urlencode(dict(category=category, days=days, limit=100, status="all"))
    req = urllib.request.Request("https://eonet.gsfc.nasa.gov/api/v3/events?" + query,
                                 headers={"User-Agent": "DisasterLensAI/1.0"})
    pattern = re.compile(r"(?<!\w)" + re.escape(location) + r"(?!\w)", re.I)
    reports = []
    for event in _items(req, "events", "NASA EONET"):
        if not isinstance(event, dict) or not isinstance(event.get("title"), str):
            raise ReportError("NASA EONET returned malformed event data.")
        title = event["title"]
        if not pattern.search(title):
            continue
        if disaster_type == "Cyclone" and not re.search(r"\b(cyclone|hurricane|typhoon)\b", title, re.I):
            continue
        geometry = event.get("geometry") or []
        last = geometry[-1] if isinstance(geometry, list) and geometry and isinstance(geometry[-1], dict) else {}
        point = last.get("coordinates")
        lon = lat = None
        if last.get("type") == "Point" and isinstance(point, list) and len(point) >= 2:
            if all(type(x) in (int, float) for x in point[:2]) and abs(point[0]) <= 180 and abs(point[1]) <= 90:
                lon, lat = point[:2]
        sources = event.get("sources") or []
        link = next((x["url"] for x in sources if isinstance(x, dict) and safe_link(x.get("url"))),
                    "https://eonet.gsfc.nasa.gov/")
        reports.append(dict(source="NASA EONET", title=title, location="Event title match only",
                            latitude=lat, longitude=lon, date=str(last.get("date") or "")[:10],
                            disaster=disaster_type, summary=f"EONET category · {category}", url=link))
    return reports[:limit]


def fetch_reliefweb(location="India", disaster="flood", limit=10):
    location = _location(location)
    hazard = {"floods": "Flood", "flood": "Flood", "cyclone": "Tropical Cyclone",
              "wildfire": "Wild Fire", "earthquake": "Earthquake", "landslide": "Landslide"}[disaster.lower()]
    payload = {"limit": limit, "filter": {"operator": "AND", "conditions": [
        {"field": "primary_country.name", "value": location},
        {"field": "disaster_type.name", "value": hazard}]},
        "fields": {"include": ["title", "date", "body", "url", "primary_country"]},
        "sort": ["date.created:desc"]}
    appname = os.getenv("RELIEFWEB_APPNAME", "disasterlens-ai").strip()
    url = "https://api.reliefweb.int/v2/reports?" + urllib.parse.urlencode({"appname": appname})
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "DisasterLensAI/1.0"})
    reports = []
    for item in _items(req, "data", "ReliefWeb"):
        fields = item.get("fields") if isinstance(item, dict) else None
        if not isinstance(fields, dict) or not isinstance(fields.get("title"), str):
            raise ReportError("ReliefWeb returned malformed report data.")
        country = fields.get("primary_country") or {}
        name = country.get("name") if isinstance(country, dict) else None
        if not isinstance(name, str) or name.casefold() != location.casefold():
            continue
        date = fields.get("date") or {}
        reports.append(dict(source="ReliefWeb", title=fields["title"], location=name,
            latitude=None, longitude=None, disaster=hazard, url=str(fields.get("url") or ""),
            summary=str(fields.get("body") or "")[:1000],
            date=str(date.get("created") or "")[:10] if isinstance(date, dict) else ""))
    return reports[:limit]


# ── Demo / Built-in data ───────────────────────────────────────────────────────

VIJAYAWADA_FLOOD_2024 = [
    dict(
        source="NDMA India (Demo)",
        title="Vijayawada 2024 Flood – Budameru River Overflow",
        location="Vijayawada, Andhra Pradesh",
        latitude=16.5062, longitude=80.6480,
        date="2024-09-01",
        disaster="Floods",
        summary=(
            "Severe flooding struck Vijayawada in early September 2024 after the Budameru rivulet "
            "overflowed its banks following heavy monsoon rains. Low-lying areas including "
            "Jakkampudi, Nunna and surrounding localities were inundated. Over 50,000 people "
            "displaced. Army and NDRF teams conducted rescue operations. Major roads blocked."
        ),
        url="https://ndma.gov.in/",
    ),
    dict(
        source="AP Government Disaster Cell (Demo)",
        title="Vijayawada Flood – Residential Areas Submerged",
        location="Jakkampudi, Vijayawada",
        latitude=16.5300, longitude=80.6200,
        date="2024-09-02",
        disaster="Floods",
        summary=(
            "Jakkampudi colony flooded. Residents evacuated to relief camps. "
            "Water level reached 4-5 feet in ground-floor homes. "
            "Essential services disrupted. Medical teams deployed."
        ),
        url="https://apsdma.ap.gov.in/",
    ),
    dict(
        source="AP SDMA (Demo)",
        title="Vijayawada Flood – Road Connectivity Severed",
        location="Nunna, Vijayawada",
        latitude=16.5500, longitude=80.6700,
        date="2024-09-03",
        disaster="Floods",
        summary=(
            "National Highway 16 blocked near Nunna due to flooding. "
            "Villages cut off. Supply chain disrupted. "
            "Food and water airlifted to stranded communities."
        ),
        url="https://apsdma.ap.gov.in/",
    ),
    dict(
        source="ISRO NRSC Flood Mapping (Demo)",
        title="Vijayawada 2024 – ISRO SAR Flood Extent",
        location="Vijayawada District",
        latitude=16.5062, longitude=80.6480,
        date="2024-09-04",
        disaster="Floods",
        summary=(
            "ISRO NRSC preliminary flood extent map derived from SAR data indicates "
            "approximately 85 sq km inundated across Krishna district. "
            "Urban areas, agricultural land and road network affected. "
            "Reference: NRSC Flood Monitoring Cell."
        ),
        url="https://ndem.nrsc.gov.in/",
    ),
]

PAKISTAN_FLOOD_2022 = [
    dict(
        source="NDMA Pakistan (Demo)",
        title="Pakistan Floods 2022 – Sindh Province",
        location="Sindh Province, Pakistan",
        latitude=26.5, longitude=68.5,
        date="2022-08-28",
        disaster="Floods",
        summary=(
            "One-third of Pakistan submerged. Over 33 million people affected. "
            "1,700+ deaths reported. Widespread destruction of homes, crops and infrastructure. "
            "Sindh and Balochistan worst affected. UN launched $160M emergency appeal."
        ),
        url="https://www.ndma.gov.pk/",
    ),
]


def get_demo_reports(scenario: str) -> list:
    """Return built-in demo reports for a known scenario."""
    from engine.nasa_cases import CASES, source
    from engine.service import SAMPLES, SCENARIOS
    if scenario in CASES:
        case = CASES[scenario]
        return [dict(title=case[0], location=r["location"], summary=r["report"], source="Prepared case summary",
                     date=case[5], disaster=case[6], url=source(scenario), latitude=r["latitude"], longitude=r["longitude"])
                for r in json.loads((SAMPLES / (scenario + ".json")).read_text(encoding="utf8"))]
    if scenario not in SCENARIOS:
        return []
    cases = json.loads((SAMPLES / f"{scenario}.json").read_text(encoding="utf8"))
    return [dict(title=r["location"], location=r["location"], summary=r["report"],
                 source=r["report_source"], date="Simulated", url=None,
                 latitude=r["latitude"], longitude=r["longitude"])
            for r in cases if r["report"]]

