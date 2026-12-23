"""
ISRO / NRSC reference data integration.
Attempts to fetch or load flood inundation maps.
Never uses reference labels as model inputs — evaluation only.
"""
from __future__ import annotations
import json
import urllib.request
from pathlib import Path

REF_DIR = Path(__file__).resolve().parents[1] / "data" / "isro_reference"
REF_DIR.mkdir(parents=True, exist_ok=True)

# Known ISRO Bhuvan/NRSC document URLs for Vijayawada 2024
ISRO_DOCS = {
    "vijayawada_floods": [
        {
            "label":  "AP Flood Map – 01 Sep 2024",
            "url":    "https://ndem.nrsc.gov.in/documents/Disaster_Document/2024/AP/"
                      "apflood50dsc01092024_0600hrs/apflood50dsc01092024_0600hrs_map.pdf",
            "date":   "2024-09-01",
            "type":   "pdf_map",
        },
        {
            "label":  "AP Flood Map – 06 Sep 2024",
            "url":    "https://ndem.nrsc.gov.in/documents/Disaster_Document/2024/AP/"
                      "apflood50dsc06092024_0600hrs/apflood50dsc06092024_0600hrs_map.pdf",
            "date":   "2024-09-06",
            "type":   "pdf_map",
        },
    ],
    "pakistan_floods": [],
}

# Synthetic reference labels for demo evaluation
# (Illustrative — clearly labelled as demonstration data)
DEMO_REFERENCE = {
    "vijayawada_floods": {
        "source":      "Demo reference — illustrative only, not real ISRO labels",
        "positive_class": "High or Critical",
        "labels": {
            "Jakkampudi":        1,   # critical
            "Krishnalanka":      1,   # critical
            "Nunna Village":     1,   # high
            "Vijayawada Central":0,
            "Ibrahimpatnam":     0,
        },
    },
}


def _try_download(url: str, dest: Path, timeout: int = 10) -> bool:
    """Try to download a file. Returns True on success."""
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "DisasterLensAI/1.0 (hackathon)"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            dest.write_bytes(r.read())
        return True
    except Exception:
        return False


def load_reference(scenario: str, *, fetch=False) -> dict:
    """
    Attempt to load ISRO reference data for a scenario.
    Returns dict with: available, documents, evaluation, source_note.
    """
    docs_meta = ISRO_DOCS.get(scenario, [])
    fetched = []
    for doc in docs_meta:
        fname = Path(doc["url"]).name
        dest  = REF_DIR / fname
        status = "cached" if dest.is_file() else "not_fetched"
        if fetch and not dest.is_file():
            ok = _try_download(doc["url"], dest, timeout=8)
            status = "downloaded" if ok else "unavailable"
        fetched.append({**doc, "local_path": str(dest) if dest.is_file() else None,
                        "status": status})

    # Build evaluation from demo reference labels
    demo_ref = DEMO_REFERENCE.get(scenario)
    evaluation: dict = {"available": False}
    if demo_ref:
        evaluation = {
            "available":      True,
            "source":         demo_ref["source"],
            "positive_class": demo_ref["positive_class"],
            "labels":         demo_ref["labels"],
            "note":           "Illustrative demo labels only. Not real ISRO classification data.",
        }

    return {
        "available":   bool(fetched or demo_ref),
        "documents":   fetched,
        "evaluation":  evaluation,
        "source_note": (
            "ISRO NRSC flood inundation maps — https://ndem.nrsc.gov.in/  \n"
            "Fetched documents are for visual reference only. "
            "Demo evaluation uses illustrative labels — not real ISRO classification."
        ),
    }


def evaluate_against_reference(rows: list, scenario: str) -> dict:
    """
    Compare predicted priorities against illustrative reference labels.
    Returns precision/recall/F1 for image-only, text-only and fused — or unavailable message.
    """
    ref_data = load_reference(scenario)
    if not ref_data["evaluation"].get("available"):
        return {"available": False,
                "message": "No reference labels available. Evaluation unavailable."}

    labels = ref_data["evaluation"]["labels"]
    matched = [(r, labels[r["location"]])
               for r in rows
               if r["location"] in labels
               and r.get("image_score") is not None
               and r.get("text_score") is not None]

    if not matched:
        return {"available": False,
                "message": "No locations with both image and text scores matched reference labels."}

    def _metrics(field: str, threshold: float = 60.0):
        preds  = [r[field] >= threshold for r, _ in matched]
        labels_ = [lbl for _, lbl in matched]
        tp = sum(p and l for p, l in zip(preds, labels_))
        fp = sum(p and not l for p, l in zip(preds, labels_))
        fn = sum(not p and l for p, l in zip(preds, labels_))
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec  = tp / (tp + fn) if (tp + fn) > 0 else None
        f1   = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        return {"precision": prec, "recall": rec, "f1": f1}

    return {
        "available":      True,
        "n":              len(matched),
        "reference_type": ref_data["evaluation"]["source"],
        "positive_class": ref_data["evaluation"]["positive_class"],
        "image_only":     _metrics("image_score"),
        "text_only":      _metrics("text_score"),
        "fused":          _metrics("priority_score"),
        "note":           ref_data["evaluation"]["note"],
    }
