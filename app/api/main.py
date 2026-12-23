from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.logging import configure_logging
from app.data.scenarios_builder import SCENARIO_CATALOG
from app.data.scenarios_builder import ensure_scenario_tiles

_logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    configure_logging()
    from app.repository.database import initialise_database

    await initialise_database()

    Path(settings.TILES_DIR).mkdir(parents=True, exist_ok=True)
    Path(settings.HEATMAPS_DIR).mkdir(parents=True, exist_ok=True)
    for sid in SCENARIO_CATALOG:
        ensure_scenario_tiles(sid)

    try:
        from app.pipeline.multimodal_engine import get_multimodal_engine

        engine = get_multimodal_engine(preload_models=True)
        _logger.info("%s AI models loaded at startup: %s", settings.APP_NAME, engine.get_status())
    except Exception as exc:
        _logger.warning("Startup model preload deferred (%s)", exc)

    yield


app = FastAPI(
    title="DisasterLens AI API",
    description="DisasterLens AI — Multimodal Geospatial Damage Assessment Engine (IGNITE 2026 PS-4)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

Path(settings.TILES_DIR).mkdir(parents=True, exist_ok=True)
Path(settings.HEATMAPS_DIR).mkdir(parents=True, exist_ok=True)
app.mount("/static/tiles", StaticFiles(directory=settings.TILES_DIR), name="tiles")
app.mount("/static/heatmaps", StaticFiles(directory=settings.HEATMAPS_DIR), name="heatmaps")

from app.api.routers import health
from app.api.routers import multimodal

app.include_router(health.router)
app.include_router(multimodal.router)
