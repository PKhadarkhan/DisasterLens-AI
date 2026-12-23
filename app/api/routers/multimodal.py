from __future__ import annotations

import csv
import io
import json
from typing import Any
from typing import Literal

from fastapi import APIRouter
from fastapi import File
from fastapi import Form
from fastapi import HTTPException
from fastapi import Query
from fastapi import UploadFile
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pydantic import Field

from app.data.scenarios_builder import ALL_HAZARD_TAGS
from app.data.scenarios_builder import SCENARIO_CATALOG
from app.data.scenarios_builder import STUDY_AREA_CENTER
from app.data.scenarios_builder import list_scenarios
from app.pipeline.multimodal_engine import get_multimodal_engine
from app.repository.zone_actions import fetch_latest_zone_actions
from app.repository.zone_actions import fetch_zone_action_history
from app.repository.zone_actions import record_zone_action

router = APIRouter(prefix="/api", tags=["multimodal"])

ALLOWED_ACTIONS = {"Verified", "Escalated to Recon", "Confirmed"}


class ZoneActionRequest(BaseModel):
    scenario_id: str = Field(default="cyclone_landfall")
    action: Literal["Verified", "Escalated to Recon", "Confirmed"]
    notes: str = Field(default="")
    actor: str = Field(default="judge_responder")


@router.get("/scenarios")
async def api_list_scenarios() -> dict[str, Any]:
    engine = get_multimodal_engine(preload_models=False)
    return {
        "scenarios": list_scenarios(),
        "overview_mode": {
            "scenario_id": "all",
            "name": "All Disaster Locations (Live Overview)",
            "zone_count": len(SCENARIO_CATALOG) * 18,
            "hazard_tags": list(ALL_HAZARD_TAGS),
            "study_area_center": STUDY_AREA_CENTER,
        },
        "model_status": engine.get_status(),
    }


def _build_zones_response(
    fc: dict[str, Any],
    latest_actions_by_scenario: dict[str, dict[str, dict[str, Any]]],
    min_confidence: float,
    hazard_tag: str | None = None,
) -> dict[str, Any]:
    features = []
    for feat in fc["features"]:
        props = feat["properties"]
        sid = props.get("scenario_id", "cyclone_landfall")
        base_zid = props.get("base_zone_id", props["zone_id"])
        act_map = latest_actions_by_scenario.get(sid, {})
        if props["zone_id"] in act_map:
            props["latest_action"] = act_map[props["zone_id"]]
        elif base_zid in act_map:
            props["latest_action"] = act_map[base_zid]
        if props["confidence"] < min_confidence:
            continue
        if hazard_tag and hazard_tag != "All" and props.get("hazard_tag") != hazard_tag:
            continue
        features.append(feat)

    needs_recon = [f["properties"] for f in features if f["properties"].get("is_needs_recon")]
    needs_recon.sort(key=lambda p: (p["conflict_status"] != "CONFLICT_DETECTED", -p["delta"]))
    ms = fc["model_status"]

    return {
        "type": "FeatureCollection",
        "scenario": fc["scenario"],
        "features": features,
        "total_zones": len(fc["features"]),
        "filtered_zones": len(features),
        "hazard_tags": fc.get("hazard_tags", list(ALL_HAZARD_TAGS)),
        "study_area_center": STUDY_AREA_CENTER,
        "models_loaded": ms["models_loaded"],
        "device": fc.get("device", ms["device"]),
        "inference_ms": fc.get("inference_ms", ms["inference_ms"]),
        "last_run_utc": fc.get("last_run_utc", ms["last_run_utc"]),
        "needs_recon_queue": [
            {
                "zone_id": p["zone_id"],
                "base_zone_id": p.get("base_zone_id", p["zone_id"]),
                "scenario_id": p.get("scenario_id"),
                "name": p["name"],
                "sector_label": p.get("sector_label", ""),
                "hazard_tag": p.get("hazard_tag", ""),
                "conflict_status": p["conflict_status"],
                "conflict_reason": p["conflict_reason"],
                "delta": p["delta"],
                "S_img": p["S_img"],
                "S_txt": p["S_txt"],
                "S_fused": p["S_fused"],
                "confidence": p["confidence"],
                "latest_action": p.get("latest_action"),
            }
            for p in needs_recon
        ],
        "model_status": ms,
        "inference_seconds": fc["inference_seconds"],
    }


@router.get("/zones")
async def api_get_zones(
    scenario: str = Query(default="cyclone_landfall"),
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
    hazard_tag: str | None = Query(default=None),
) -> dict[str, Any]:
    if scenario != "all" and scenario not in SCENARIO_CATALOG:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario}' not found")
    engine = get_multimodal_engine(preload_models=True)
    if scenario == "all":
        fc = engine.analyze_all_scenarios()
        actions_map = {sid: await fetch_latest_zone_actions(sid) for sid in SCENARIO_CATALOG}
    else:
        fc = engine.analyze_scenario(scenario)
        actions_map = {scenario: await fetch_latest_zone_actions(scenario)}
    return _build_zones_response(fc, actions_map, min_confidence, hazard_tag)


@router.post("/zones/recompute")
async def api_recompute_zones(
    scenario: str = Query(default="cyclone_landfall"),
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
) -> dict[str, Any]:
    """Force a fresh real CLIP-ViT-B/32 + MiniLM-L6-v2 inference pass and return measured timing."""
    if scenario != "all" and scenario not in SCENARIO_CATALOG:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario}' not found")
    engine = get_multimodal_engine(preload_models=True)
    if scenario == "all":
        fc = engine.analyze_all_scenarios(force_refresh=True)
        actions_map = {sid: await fetch_latest_zone_actions(sid) for sid in SCENARIO_CATALOG}
    else:
        fc = engine.analyze_scenario(scenario, force_refresh=True)
        actions_map = {scenario: await fetch_latest_zone_actions(scenario)}
    resp = _build_zones_response(fc, actions_map, min_confidence)
    resp["recomputed"] = True
    return resp


@router.post("/zones/{zone_id}/action")
async def api_zone_action(zone_id: str, payload: ZoneActionRequest) -> dict[str, Any]:
    if payload.scenario_id not in SCENARIO_CATALOG:
        raise HTTPException(status_code=404, detail=f"Scenario '{payload.scenario_id}' not found")
    if payload.action not in ALLOWED_ACTIONS:
        raise HTTPException(status_code=400, detail=f"Invalid action: {payload.action}")
    saved = await record_zone_action(
        scenario_id=payload.scenario_id,
        zone_id=zone_id,
        action=payload.action,
        notes=payload.notes,
        actor=payload.actor,
    )
    history = await fetch_zone_action_history(payload.scenario_id, zone_id, limit=10)
    return {"status": "ok", "action": saved, "history": history}


@router.get("/zones/{zone_id}/actions")
async def api_get_zone_actions(
    zone_id: str,
    scenario: str = Query(default="cyclone_landfall"),
) -> dict[str, Any]:
    history = await fetch_zone_action_history(scenario, zone_id, limit=25)
    return {"scenario_id": scenario, "zone_id": zone_id, "history": history}


@router.get("/evaluation")
async def api_get_evaluation(
    scenario: str = Query(default="cyclone_landfall"),
) -> dict[str, Any]:
    if scenario != "all" and scenario not in SCENARIO_CATALOG:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario}' not found")
    engine = get_multimodal_engine(preload_models=True)
    return engine.evaluate(scenario)


@router.post("/sandbox/analyze")
async def api_sandbox_analyze(
    scenario_id: str = Form(default="cyclone_landfall"),
    zone_id: str = Form(default="Z07"),
    custom_text: str | None = Form(default=None),
    credibility: float = Form(default=0.85, ge=0.05, le=1.0),
    source_type: str = Form(default="judge_live_input"),
    verified: bool = Form(default=False),
    image: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    if scenario_id not in SCENARIO_CATALOG:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found")
    image_bytes: bytes | None = None
    if image is not None and image.filename:
        image_bytes = await image.read()
        if not image_bytes:
            image_bytes = None
    if not image_bytes and not (custom_text and custom_text.strip()):
        raise HTTPException(
            status_code=400,
            detail="Provide at least an uploaded disaster image or a custom text report.",
        )

    engine = get_multimodal_engine(preload_models=True)
    try:
        return engine.analyze_sandbox(
            scenario_id=scenario_id,
            zone_id=zone_id,
            image_bytes=image_bytes,
            custom_text=custom_text,
            credibility=credibility,
            source_type=source_type,
            verified=verified,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Sandbox inference failed: {exc}") from exc


@router.get("/export")
async def api_export_zones(
    scenario: str = Query(default="cyclone_landfall"),
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
    format: Literal["csv", "json"] = Query(default="csv"),
):
    if scenario != "all" and scenario not in SCENARIO_CATALOG:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario}' not found")
    engine = get_multimodal_engine(preload_models=True)
    if scenario == "all":
        fc = engine.analyze_all_scenarios()
        actions_by_scen = {sid: await fetch_latest_zone_actions(sid) for sid in SCENARIO_CATALOG}
    else:
        fc = engine.analyze_scenario(scenario)
        actions_by_scen = {scenario: await fetch_latest_zone_actions(scenario)}

    rows: list[dict[str, Any]] = []
    for feat in fc["features"]:
        p = feat["properties"]
        if p["confidence"] < min_confidence:
            continue
        act_map = actions_by_scen.get(p.get("scenario_id", scenario), {})
        act = act_map.get(p["zone_id"]) or act_map.get(p.get("base_zone_id", p["zone_id"])) or {}
        rows.append(
            {
                "ai_priority_rank": p["ai_priority_rank"],
                "zone_id": p["zone_id"],
                "zone_name": p["name"],
                "priority_band": p["priority_band"],
                "S_fused": p["S_fused"],
                "confidence": p["confidence"],
                "uncertainty_low": p["uncertainty_interval"][0],
                "uncertainty_high": p["uncertainty_interval"][1],
                "S_img": p["S_img"],
                "C_img": p["C_img"],
                "cloud_occlusion_prob": p["cloud_occlusion_prob"],
                "damage_class": p["damage_class"],
                "S_txt": p["S_txt"],
                "C_txt": p["C_txt"],
                "K_geo": p["K_geo"],
                "img_contribution": p["img_contribution"],
                "txt_contribution": p["txt_contribution"],
                "geo_contribution": p["geo_contribution"],
                "delta": p["delta"],
                "conflict_status": p["conflict_status"],
                "urgency_tags": "|".join(p["urgency_tags"]),
                "gt_damage_class": p["gt_damage_class"],
                "gt_priority_rank": p["gt_priority_rank"],
                "reference_type": p["reference_type"],
                "is_verified_gt": False,
                "responder_action": act.get("action", ""),
            }
        )

    rows.sort(key=lambda r: r["ai_priority_rank"])

    if format == "json":
        return JSONResponse(
            content={
                "scenario_id": scenario,
                "min_confidence": min_confidence,
                "row_count": len(rows),
                "zones": rows,
            },
            headers={
                "Content-Disposition": f'attachment; filename="disasterlens_{scenario}.json"'
            },
        )

    buf = io.StringIO()
    fieldnames = [
        "ai_priority_rank",
        "zone_id",
        "zone_name",
        "priority_band",
        "S_fused",
        "confidence",
        "uncertainty_low",
        "uncertainty_high",
        "S_img",
        "C_img",
        "cloud_occlusion_prob",
        "damage_class",
        "S_txt",
        "C_txt",
        "K_geo",
        "img_contribution",
        "txt_contribution",
        "geo_contribution",
        "delta",
        "conflict_status",
        "urgency_tags",
        "gt_damage_class",
        "gt_priority_rank",
        "reference_type",
        "is_verified_gt",
        "responder_action",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="disasterlens_{scenario}.csv"'
        },
    )
