"""
Complete disaster analysis pipeline runner.
Executes all 11 modules in sequence, reporting progress per stage.
No results are hardcoded; every score comes from the analysis engines.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

STAGES = [
    ("satellite",   "NASA Satellite Images",        "Fetching satellite imagery"),
    ("reports",     "Government Disaster Reports",  "Retrieving incident reports"),
    ("image_anal",  "Image Analysis",               "Analysing before/after images"),
    ("text_anal",   "AI Text Analysis",             "Scoring incident reports"),
    ("fusion",      "Combine Location Evidence",    "Fusing image + text evidence"),
    ("damage",      "Damage Score & Confidence",    "Computing damage scores"),
    ("isro",        "ISRO Reference Maps",          "Loading reference data"),
    ("evaluate",    "Evaluate Results",             "Comparing with reference labels"),
    ("priority",    "Rescue Priority Ranking",      "Ranking by rescue urgency"),
    ("map",         "Interactive Map",              "Building priority map"),
    ("export",      "Download Reports",             "Preparing export files"),
]

STATUS_PENDING    = "pending"
STATUS_RUNNING    = "running"
STATUS_DONE       = "done"
STATUS_FAILED     = "failed"
STATUS_SKIPPED    = "skipped"


@dataclass
class StageResult:
    stage_id:   str
    label:      str
    status:     str = STATUS_PENDING
    message:    str = ""
    data:       Any = None
    elapsed_s:  float = 0.0
    error:      str = ""


@dataclass
class PipelineRun:
    scenario:   str
    lat:        float
    lon:        float
    before_date: str
    after_date:  str
    disaster_type: str
    stages:     list[StageResult] = field(default_factory=list)
    rows:       list = field(default_factory=list)
    metrics:    dict | None = None
    started_at: str = ""

    def stage(self, sid: str) -> StageResult | None:
        return next((s for s in self.stages if s.stage_id == sid), None)

    def result(self, sid: str) -> Any:
        s = self.stage(sid)
        return s.data if s else None


def _run_stage(run: PipelineRun, sid: str, label: str, fn: Callable,
               callback: Callable | None = None) -> StageResult:
    sr = next((s for s in run.stages if s.stage_id == sid), None)
    if sr is None:
        sr = StageResult(sid, label)
        run.stages.append(sr)
    sr.status = STATUS_RUNNING
    sr.message = f"Running {label}…"
    if callback:
        callback(run)
    t0 = time.time()
    try:
        sr.data = fn(run)
        sr.status = STATUS_DONE
        sr.message = "Complete"
        if sid in ("isro", "evaluate") and not (sr.data or {}).get("available"):
            sr.status = STATUS_SKIPPED
            sr.message = "Independent reference unavailable for regional comparison."
        if sid == "image_anal" and sr.data.get("image_score") is None:
            sr.status = STATUS_SKIPPED
            sr.message = sr.data.get("warning") or "No usable image pair."
    except Exception as e:
        sr.status = STATUS_FAILED
        sr.error = str(e)
        sr.message = f"Failed: {e}"
    sr.elapsed_s = round(time.time() - t0, 2)
    if callback:
        callback(run)
    return sr


# ── Stage implementations ──────────────────────────────────────────────────────

def _stage_satellite(run: PipelineRun):
    """Fetch NASA GIBS before+after imagery."""
    from engine.satellite import fetch_gibs_image
    before = fetch_gibs_image(run.lat, run.lon, run.before_date)
    after  = fetch_gibs_image(run.lat, run.lon, run.after_date)
    if not before.get("image") or not after.get("image"):
        raise ValueError(before.get("error") or after.get("error") or "Missing satellite image.")
    return {"before": before, "after": after}


def _stage_reports(run: PipelineRun):
    """Load demo reports for the scenario; try live fetch if possible."""
    from engine.incidents import get_demo_reports, fetch_reliefweb, fetch_eonet
    reports = get_demo_reports(run.scenario)
    if not reports:
        # Try live fetch (may fail on no-internet)
        try:
            reports = fetch_reliefweb("India", run.disaster_type.lower(), limit=5)
        except Exception:
            pass
    return reports or []


def _stage_image_analysis(run: PipelineRun):
    """Run change detection on the fetched image pair."""
    sat = run.result("satellite") or {}
    before_data = sat.get("before", {})
    after_data  = sat.get("after",  {})
    b_img = before_data.get("image") if before_data else None
    a_img = after_data.get("image")  if after_data  else None
    if b_img is None or a_img is None:
        return {"warning": "No satellite image pair available. Using scenario scores.",
                "image_score": None, "change_pct": None, "heatmap": None}
    from engine.satellite import image_change_stats
    stats = image_change_stats(b_img, a_img)
    return stats


def _stage_text_analysis(run: PipelineRun):
    """Score every incident report with the NLP model."""
    from engine.analysis import report_evidence
    reports = run.result("reports") or []
    scored = []
    for r in reports:
        text = r.get("summary", "") or r.get("title", "")
        score, quality, evidence = report_evidence(text)
        scored.append({**r, "text_score": score, "quality": quality, "evidence": evidence})
    # Aggregate: max score across all reports
    scores = [s["text_score"] for s in scored if s.get("text_score") is not None]
    aggregate = max(scores) if scores else None
    return {"scored_reports": scored, "aggregate_text_score": aggregate}


def _stage_fusion(run: PipelineRun):
    """Combine image analysis + text analysis per location."""
    from engine.analysis import fuse
    img_data  = run.result("image_anal") or {}
    text_data = run.result("text_anal")  or {}
    img_score  = img_data.get("image_score")
    text_score = text_data.get("aggregate_text_score")
    selected = next((r for r in text_data.get("scored_reports", []) if r["text_score"] == text_score), {})
    result = fuse(img_score, text_score, img_data.get("reliability", 0.), selected.get("quality", 0.))
    result.update(image_evidence=img_data.get("image_evidence"), text_evidence=selected.get("evidence"))
    result["explanation"] += " Regional maximum. Report and image co-location is unverified."
    result["review_required"] = True
    return result


def _stage_damage(run: PipelineRun):
    """Return the fused damage record (already computed in fusion)."""
    return run.result("fusion")


def _stage_isro(run: PipelineRun):
    """Attempt to load ISRO reference data; return metadata."""
    from engine.isro import load_reference
    return load_reference(run.scenario)


def _stage_evaluate(run: PipelineRun):
    """Compare predictions against reference data where available."""
    isro = run.result("isro") or {}
    fusion = run.result("fusion") or {}
    if not isro.get("available"):
        return {"available": False,
                "message": "ISRO reference data not available for this scenario. "
                           "Evaluation unavailable — no fabricated metrics will be shown."}
    # Compute against reference if labels exist
    return isro.get("evaluation", {"available": False, "message": "No labelled reference."})


def _stage_priority(run: PipelineRun):
    """Rank assessed rows by rescue priority."""
    if run.rows:
        return {"rows": run.rows, "metrics": run.metrics}
    from engine.service import run_scenario
    rows, metrics = run_scenario(run.scenario)
    run.rows    = rows
    run.metrics = metrics
    return {"rows": rows, "metrics": metrics}


def _stage_map(run: PipelineRun):
    """Build the folium map (lazy — just signal done)."""
    return {"ready": True, "row_count": len(run.rows)}


def _stage_export(run: PipelineRun):
    """Prepare export bytes."""
    from engine.export import export_csv, export_geojson, export_json
    rows = run.rows
    return {
        "csv":     export_csv(rows),
        "geojson": export_geojson(rows),
        "json":    export_json(rows, run.scenario, run.metrics),
    }


STAGE_FNS = {
    "satellite":  _stage_satellite,
    "reports":    _stage_reports,
    "image_anal": _stage_image_analysis,
    "text_anal":  _stage_text_analysis,
    "fusion":     _stage_fusion,
    "damage":     _stage_damage,
    "isro":       _stage_isro,
    "evaluate":   _stage_evaluate,
    "priority":   _stage_priority,
    "map":        _stage_map,
    "export":     _stage_export,
}


def run_pipeline(scenario: str, lat: float, lon: float,
                 before_date: str, after_date: str,
                 disaster_type: str = "Floods",
                 callback: Callable | None = None, *, assessment=None) -> PipelineRun:
    """
    Execute the complete 11-stage pipeline.
    callback(run) is called after each stage update so callers can re-render progress.
    """
    run = PipelineRun(
        scenario=scenario, lat=lat, lon=lon,
        before_date=before_date, after_date=after_date,
        disaster_type=disaster_type,
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    if assessment is not None:
        run.rows, run.metrics = assessment.rows, assessment.metrics
    # Initialise all stages as pending
    run.stages = [StageResult(sid, lbl) for sid, lbl, _ in STAGES]

    for sid, lbl, _ in STAGES:
        fn = STAGE_FNS.get(sid)
        if fn is None:
            sr = run.stage(sid)
            sr.status = STATUS_SKIPPED
            sr.message = "No implementation for this stage."
            continue
        _run_stage(run, sid, lbl, fn, callback)
        # Stop pipeline on critical failure (satellite fetch failure is non-critical)
        sr = run.stage(sid)
        if sr.status == STATUS_FAILED and sid in ("priority",):
            break

    return run
