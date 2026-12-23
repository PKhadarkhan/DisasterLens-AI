"""Compute and persist one complete, timestamped scenario snapshot per run."""
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from engine.analysis import ROOT, analyze
from engine.references import classification, THRESHOLD

SAMPLES = ROOT / "samples"
ARCHIVE = {"port_cyclone": "Port cyclone", "flash_flood": "Flash flood", "cloud_cover": "Cloud cover"}
from engine.nasa_cases import HISTORICAL
DEMO = {"vijayawada_floods": "Vijayawada Floods 2024 \u2013 Demo"}
SCENARIOS = ("cyclone", "flood", "landslide", *ARCHIVE, *HISTORICAL, *DEMO)
DATABASE = ROOT / "runs.sqlite3"


def _db_path(database=None):
    """Return writable DB path; fall back to temp on read-only filesystems (e.g. Streamlit Cloud)."""
    if database:
        return database
    path = database or DATABASE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Quick write test
        with open(path, "ab"):
            pass
        return path
    except OSError:
        return Path(tempfile.gettempdir()) / "disasterlens_runs.sqlite3"


def rank_agreement(matched, ratings):
    """Fraction of consistently ordered zone pairs, omitting ties in either list."""
    from itertools import combinations
    agreed = compared = 0
    for (left, _), (right, _) in combinations(matched, 2):
        reference = ratings[left["location"]] - ratings[right["location"]]
        prediction = left["priority_score"] - right["priority_score"]
        if reference == 0 or prediction == 0:
            continue
        compared += 1
        agreed += int((reference > 0) == (prediction > 0))
    return {"agreed": agreed, "compared": compared, "fraction": agreed/compared if compared else None}


def evaluate(rows, sid):
    """Evaluate only after scoring. Never use a reference to fill missing evidence."""
    if sid in HISTORICAL:
        return None
    ratings = None
    if sid in DEMO:
        from engine.isro import DEMO_REFERENCE
        ref = DEMO_REFERENCE[sid]
        refs, source = ref["labels"], ref["source"]
    else:
        imported = sid in ARCHIVE
        path = SAMPLES / ("references.json" if imported else "local_references.json")
        if not path.is_file():
            return None
        refs = json.loads(path.read_text(encoding="utf8")).get(sid, {})
        if imported:
            ratings = refs
            refs = {key: value >= 60 for key, value in refs.items()}
        source = "Synthetic archive labels" if imported else "Illustrative scenario labels"
    matched = [(r, bool(refs[r["location"]])) for r in rows
               if r["location"] in refs and r["image_score"] is not None and r["text_score"] is not None]
    if not matched:
        return None
    exclusions = {}
    for r in rows:
        reasons = []
        if r["location"] not in refs:
            reasons.append("No demo label")
        for field in ("image_score", "text_score"):
            if r[field] is None:
                reasons.append("Missing " + field.replace("_", " "))
        if reasons:
            exclusions[r["location"]] = " · ".join(reasons)

    return dict(n=len(matched), reference_type=source, positive_class="High or Critical",
                rank_agreement=rank_agreement(matched, ratings) if ratings else None,
                threshold=THRESHOLD, evaluation_kind="demo", is_verified_gt=False,
                exclusions=exclusions, **classification(matched),
                matched_labels={r["location"]: label for r, label in matched})


def save(sid, stamp, rows, metrics, database):
    with closing(sqlite3.connect(database, timeout=10)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS scenarios(id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS locations(name TEXT PRIMARY KEY, latitude REAL, longitude REAL);
        CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, scenario TEXT REFERENCES scenarios,
                                        created TEXT NOT NULL, evaluation TEXT);
        CREATE TABLE IF NOT EXISTS assessments(run_id INTEGER REFERENCES runs,
                         location TEXT REFERENCES locations, evidence_and_results TEXT NOT NULL,
                         PRIMARY KEY(run_id,location));
        """)
        db.execute("INSERT OR IGNORE INTO scenarios VALUES(?)", (sid,))
        run_id = db.execute("INSERT INTO runs(scenario,created,evaluation) VALUES(?,?,?)",
                            (sid,stamp,json.dumps(metrics))).lastrowid
        for r in rows:
            db.execute("INSERT OR IGNORE INTO locations VALUES(?,?,?)",
                       (r["location"], r["latitude"], r["longitude"]))
            db.execute("INSERT INTO assessments VALUES(?,?,?)",
                       (run_id,r["location"],json.dumps(r,allow_nan=False)))


def run_scenario(sid, database=None):
    if sid not in SCENARIOS:
        raise ValueError("Unknown scenario")
    stamp = datetime.now(timezone.utc).isoformat()
    cases = json.loads((SAMPLES / f"{sid}.json").read_text(encoding="utf8"))
    is_historical = sid in HISTORICAL
    aligned = sid not in ARCHIVE
    data_kind = "mixed" if is_historical else "simulated"
    rows = [dict(**case, scenario_id=sid, data_kind=data_kind,
                 assessment_timestamp=stamp, **analyze(dict(case, shared_region=is_historical), aligned)) for case in cases]
    metrics = evaluate(rows, sid)
    save(sid, stamp, rows, metrics, _db_path(database))
    return rows, metrics
