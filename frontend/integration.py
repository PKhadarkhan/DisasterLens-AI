"""The only boundary between Streamlit and the optional Team CodeNova backend."""
import json
from dataclasses import dataclass

from frontend.records import ROOT, SCENARIOS, IMPORTED, HISTORICAL, DEMO, validate, valid_metrics

PREVIEW = "Development Preview"
LOCAL = "Local Analysis"
BACKEND = "Backend Analysis"


@dataclass
class Assessment:
    rows: list
    metrics: dict | None = None
    evaluation_error: str | None = None


def experiment(case, report, before=None, after=None):
    from engine.analysis import analyze
    edited = dict(case, report=report, shared_region=before is None and case["scenario_id"] in HISTORICAL)
    if before is not None and after is not None:
        edited.update(before_image_path=before, image_path=after, scenario_id="trial")
    return analyze(edited, case["scenario_id"] not in IMPORTED or before is not None)


def assess(mode, scenario):
    if mode == LOCAL and scenario in (*SCENARIOS, *IMPORTED, *HISTORICAL, *DEMO):
        from engine.service import run_scenario
        rows, metrics = run_scenario(scenario)
        return Assessment(validate(rows, scenario), metrics if valid_metrics(metrics) else None)
    if scenario not in SCENARIOS:
        raise ValueError("Unsupported scenario.")
    if mode == PREVIEW:
        fixture = ROOT / "fixtures" / f"{scenario}.json"
        rows = validate(json.loads(fixture.read_text(encoding="utf-8")), scenario)
        if any(r["data_kind"] != "simulated" for r in rows):
            raise ValueError("Preview requires simulated records.")
        return Assessment(rows)
    if mode != BACKEND:
        raise ValueError("Unknown analysis mode.")
    try:
        from backend.service import analyze_scenario, get_evaluation
    except ImportError as exc:
        raise RuntimeError(
            "Backend unavailable. Add Person 2’s backend/service.py and install its dependencies. "
            f"Import failed ({exc})."
        ) from exc
    result = Assessment(validate(analyze_scenario(scenario), scenario))
    try:
        metrics = get_evaluation(scenario)
        if valid_metrics(metrics):
            result.metrics = metrics
        elif metrics is not None:
            result.evaluation_error = "The evaluation result failed format validation."
    except Exception as exc:
        result.evaluation_error = f"Could not load evaluation ({exc})."
    return result
