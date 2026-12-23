from __future__ import annotations

import logging
from pathlib import Path

import aiosqlite

from app.core.config import settings

_logger = logging.getLogger(__name__)

CREATE_ZONE_ACTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS zone_actions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    zone_id     TEXT NOT NULL,
    action      TEXT NOT NULL,
    notes       TEXT DEFAULT '',
    actor       TEXT DEFAULT 'responder',
    created_at  TEXT NOT NULL
)
"""

CREATE_ZONE_ACTIONS_INDEX = """
CREATE INDEX IF NOT EXISTS idx_zone_actions_lookup
ON zone_actions (scenario_id, zone_id, created_at DESC)
"""


async def get_connection() -> aiosqlite.Connection:
    db_path = Path(settings.DATABASE_URL)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(db_path))
    conn.row_factory = aiosqlite.Row
    return conn


async def initialise_database() -> None:
    db_path = Path(settings.DATABASE_URL)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(db_path))
    try:
        conn.row_factory = aiosqlite.Row
        await conn.execute(CREATE_ZONE_ACTIONS_TABLE)
        await conn.execute(CREATE_ZONE_ACTIONS_INDEX)
        await conn.commit()
        _logger.info("Database initialised at %s", settings.DATABASE_URL)
    finally:
        await conn.close()
