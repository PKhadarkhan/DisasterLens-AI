"""Post-inference reference validation. No model access, file writes or URL fetching."""
import csv
import hashlib
import io
import math
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from urllib.parse import urlsplit

from engine.nasa_cases import CASES

# No boundaries are supplied for the two ambiguous area names. Never silently
# promote them to a province or district, or spatially join a point to a polygon.
UNITS = {
    "pakistan_floods": {"Sindh Province": "province", "Balochistan Region": None,
                        "Sukkur District": "district", "Jacobabad Area": None},
    "india_fani": {"Bhubaneswar, India": "city"},
    "japan_hokkaido": {"Abira, Japan": "town"},
}
TARGET = "response_priority"
POSITIVE = {"High", "Critical"}
LABELS = POSITIVE | {"Low", "Moderate"}
COLUMNS = ("scenario_id", "location", "spatial_unit", "as_of_date", "target", "priority",
           "publisher", "dataset", "release_date", "source_url", "record_id", "definition")
SCORES = {"image_only": "image_score", "text_only": "text_score", "fused": "priority_score"}
THRESHOLD = 60
LIMIT = 1024 * 1024
RESERVED_DOMAINS = ("example.com", "example.org", "example.net", "invalid", "test", "localhost",
                    "example", "internal", "local")

LIMITATIONS = [
    "Source authenticity, independence, boundaries, date and class equivalence require human review.",
    "Shared imagery and prepared reports do not establish local damage. Named units lack boundary files.",
    "Complete labelled cases only. Missing labels are never negative examples.",
    "Tiny samples cannot establish general accuracy. Overlapping levels and different releases are not pooled.",
]


def template(sid):
    if sid not in UNITS:
        raise ValueError("Only historical scenarios accept external priority labels.")
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=COLUMNS)
    writer.writeheader()
    for location, unit in UNITS[sid].items():
        if unit:
            writer.writerow(dict(scenario_id=sid, location=location, spatial_unit=unit,
                                 as_of_date=CASES[sid][5], target=TARGET))
    return out.getvalue().encode("utf-8-sig")


def classification(matched):
    """Three comparisons on an identical cohort. Undefined ratios stay null."""
    def method(field):
        pred = [r[field] >= THRESHOLD for r, _ in matched]
        actual = sum(label for _, label in matched)
        count = sum(pred)
        tp = sum(p and label for p, (_, label) in zip(pred, matched))
        return dict(precision=tp/count if count else None,
                    recall=tp/actual if actual else None,
                    f1=2*tp/(count+actual) if count+actual else None,
                    tp=tp, fp=count-tp, fn=actual-tp, tn=len(matched)-count-actual+tp)

    return {name: method(field) for name, field in SCORES.items()}


def _parse(data):
    if not isinstance(data, bytes) or not 0 < len(data) <= LIMIT:
        raise ValueError("Supply a nonempty CSV no larger than 1 MiB.")
    try:
        raw = data.decode("utf-8-sig")
        if "\x00" in raw:
            raise ValueError("NUL characters are not allowed.")
        reader = csv.reader(io.StringIO(raw, newline=""), strict=True)
        header = next(reader, [])
        if len(header) != len(COLUMNS) or set(header) != set(COLUMNS):
            raise ValueError("Use the exact template headers once each, with no extra columns.")
        records = []
        for cells in reader:
            if not cells:
                continue
            if len(records) >= 1000:
                raise ValueError("The 1,000-record limit was exceeded.")
            if len(cells) != len(header) or any(len(c) > 1000 for c in cells):
                raise ValueError(f"Invalid column count or field over 1,000 characters at line {reader.line_num}.")
            records.append((reader.line_num, dict(zip(header, (cell.strip() for cell in cells)))))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Malformed CSV. Use UTF-8 and quote fields containing commas.") from exc
    if not records:
        raise ValueError("No data rows found.")
    return records


def _source_errors(r):
    errors = []
    for field in ("publisher", "dataset", "record_id", "definition"):
        value = r[field]
        if (not value or value.casefold() in {"unknown", "none", "n/a", "na", "tbd", "null", "-"}
                or not any(c.isalnum() for c in value)):
            errors.append(f"Missing {field}")
    if len(r["definition"]) < 20:
        errors.append("Document the priority definitions and their equivalence")
    try:
        released = date.fromisoformat(r["release_date"])
        if (released.isoformat() != r["release_date"] or released > datetime.now(timezone.utc).date()
                or released < date.fromisoformat(r["as_of_date"])):
            raise ValueError
    except ValueError:
        errors.append("Invalid release date or release outside the allowed period")
    try:
        url = urlsplit(r["source_url"])
        host = (url.hostname or "").lower().rstrip(".")
        if (url.scheme != "https" or url.username is not None or url.password is not None
                or url.port not in (None, 443) or not re.fullmatch(r"(?:[a-z0-9][a-z0-9-]*\.)+[a-z]{2,}", host)
                or re.search(r"[\s\\]", r["source_url"])
                or any(host == domain or host.endswith("." + domain) for domain in RESERVED_DOMAINS)):
            raise ValueError
        if host in {"science.nasa.gov", "earthobservatory.nasa.gov"}:
            errors.append("NASA imagery or case narrative is an input, not an independent label")
    except ValueError:
        errors.append("Provide a public HTTPS source URL without credentials")
    if any(re.search(r"\b(demo|synthetic|simulated|illustrative|disasterlens)\b", r[k], re.I)
           for k in ("dataset", "publisher", "source_url")):
        errors.append("Demo or model-derived source is ineligible")
    return errors


def _score_ok(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 100


def compare(rows, sid, data, *, reviewed=False):
    """Validate a single scenario against a saved run. A review declaration is not verification."""
    if sid not in UNITS:
        raise ValueError("Demo and preview data cannot be compared with historical references.")
    units = UNITS[sid]
    predictions = {row["location"]: row for row in rows}
    if (len(predictions) != len(rows) or not predictions or not predictions.keys() <= units.keys()
            or any(row["scenario_id"] != sid or row["data_kind"] not in {"mixed", "public"} for row in rows)
            or len({row["assessment_timestamp"] for row in rows}) != 1):
        raise ValueError("The predictions must be one historical run with unique known locations.")
    records = _parse(data)
    by_site = Counter(r["location"] for _, r in records if r["scenario_id"] == sid)

    def source_key(r):
        return tuple(r[k] for k in ("publisher", "dataset", "release_date", "source_url"))

    repeated = Counter((source_key(r), r["record_id"]) for _, r in records
                       if r["scenario_id"] == sid and r["record_id"])
    audit, matches, reasons = [], {}, defaultdict(list)
    for line, r in records:
        name = r["location"]
        unit = units.get(name)
        errors = []
        if r["scenario_id"] != sid:
            errors.append("Wrong scenario")
        else:
            if name not in predictions:
                errors.append("Unknown or absent location")
            elif unit is None:
                errors.append("Ambiguous area without a defined spatial unit")
            elif r["spatial_unit"] != unit:
                errors.append("Spatial unit mismatch")
            if by_site[name] > 1:
                errors.append("Duplicate location, all copies excluded")
            if repeated[(source_key(r), r["record_id"])] > 1:
                errors.append("Duplicate source record, all copies excluded")
        if r["as_of_date"] != CASES[sid][5]:
            errors.append("Observation date mismatch")
        if r["target"] != TARGET:
            errors.append("Target must be response priority")
        if r["priority"] not in LABELS:
            errors.append("Missing or invalid priority")
        errors.extend(_source_errors(r))
        if name in predictions and r["scenario_id"] == sid:
            for field in SCORES.values():
                if not _score_ok(predictions[name].get(field)):
                    errors.append(f"Missing or invalid {field}")
            if errors:
                reasons[name].extend(errors)
            else:
                matches[name] = r
        audit.append(dict(line=line, record=r, errors=errors))
    coverage, groups = [], defaultdict(list)
    for name, row in predictions.items():
        r = matches.get(name)
        why = sorted(set(reasons[name]))
        if units[name] is None:
            why = ["Ambiguous area without a defined spatial unit"]
        elif not r and not why:
            why = ["No matching reference row"]
        entry = dict(location=name, spatial_unit=units[name], exclusions=why)
        if r:
            entry.update(reference=r["priority"], record_id=r["record_id"])
            if reviewed is True:
                label = r["priority"] in POSITIVE
                entry["scores"] = {key: row[field] for key, field in SCORES.items()}
                entry["fused_result"] = ("TP" if label else "FP") if row["priority_score"] >= THRESHOLD else (
                    "FN" if label else "TN")
                groups[(*source_key(r), r["definition"], units[name])].append((row, label))
        coverage.append(entry)
    cohorts = []
    for (publisher, dataset, release, url, definition, unit), matched in groups.items():
        cohorts.append(dict(publisher=publisher, dataset=dataset, release_date=release, source_url=url,
                            definition=definition, spatial_unit=unit, n=len(matched),
                            locations=[r["location"] for r,_ in matched],
                            positives=sum(label for _,label in matched), methods=classification(matched)))
    return dict(scenario_id=sid, event=CASES[sid][0], as_of_date=CASES[sid][5],
                assessment_timestamp=rows[0]["assessment_timestamp"], sha256=hashlib.sha256(data).hexdigest(),
                reference_type="User-supplied response priorities", independently_verified_by_app=False,
                reviewer_confirmed=reviewed is True, target=TARGET, threshold=THRESHOLD,
                positive_class="High or Critical",
                model_methods={k: sorted({r.get(k, "unknown") for r in rows}) for k in ("image_method", "text_method")},
                imported=len(records), rejected_rows=len(records)-len(matches), eligible=len(matches),
                locations=len(rows), excluded_locations=len(rows)-len(matches),
                evaluated=sum(g["n"] for g in cohorts), available=bool(cohorts), cohorts=cohorts,
                coverage=coverage, row_audit=audit, limitations=LIMITATIONS)

