from __future__ import annotations

from datetime import datetime
from datetime import timezone
from typing import Any

from fastapi import APIRouter

from app.core.config import settings

router = APIRouter(tags=["health"])


def _build_health_payload() -> dict[str, Any]:
    from app.pipeline.multimodal_engine import get_multimodal_engine

    status = get_multimodal_engine(preload_models=False).get_status()
    return {
        "status": "ok",
        "service": settings.APP_NAME,
        "project": settings.APP_NAME,
        "subtitle": settings.APP_SUBTITLE,
        "slug": settings.PROJECT_SLUG,
        "team": settings.TEAM_NAME,
        "members": list(settings.TEAM_MEMBERS),
        "event": settings.EVENT_NAME,
        "repository": settings.REPO_URL,
        "models_loaded": status["models_loaded"],
        "clip_loaded": status["clip_loaded"],
        "nlp_loaded": status["nlp_loaded"],
        "device": status["device"],
        "inference_ms": status["inference_ms"],
        "last_run_utc": status["last_run_utc"],
        "study_area_center": status["study_area_center"],
        "reasoning_mode": status["reasoning_mode"],
        "version": "1.0.0",
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
    }


@router.get("/")
async def root() -> dict[str, Any]:
    return {
        "status": "running",
        "project": settings.APP_NAME,
        "subtitle": settings.APP_SUBTITLE,
        "team": settings.TEAM_NAME,
        "members": list(settings.TEAM_MEMBERS),
        "docs": "/docs",
        "health": "/api/health",
        "scenarios": "/api/scenarios",
        "zones": "/api/zones?scenario=cyclone_landfall",
        "evaluation": "/api/evaluation?scenario=cyclone_landfall",
        "dashboard": "http://127.0.0.1:8501",
    }


@router.get("/health")
async def health_check() -> dict[str, Any]:
    return _build_health_payload()


@router.get("/api/health")
async def api_health_check() -> dict[str, Any]:
    return _build_health_payload()
