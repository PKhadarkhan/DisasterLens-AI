from __future__ import annotations

import logging
from datetime import datetime
from datetime import timezone
from typing import Any

from app.core.exceptions import StorageError
from app.repository.database import get_connection

_logger = logging.getLogger(__name__)


async def record_zone_action(
    scenario_id: str,
    zone_id: str,
    action: str,
    notes: str = "",
    actor: str = "responder",
) -> dict[str, Any]:
    created_at = datetime.now(tz=timezone.utc).isoformat()
    sql = """
    INSERT INTO zone_actions (scenario_id, zone_id, action, notes, actor, created_at)
    VALUES (?, ?, ?, ?, ?, ?)
    """
    try:
        conn = await get_connection()
        try:
            cursor = await conn.execute(
                sql, (scenario_id, zone_id, action, notes, actor, created_at)
            )
            await conn.commit()
            row_id = cursor.lastrowid or 0
        finally:
            await conn.close()
        _logger.info(
            "Recorded action=%s for scenario=%s zone=%s", action, scenario_id, zone_id
        )
        return {
            "id": row_id,
            "scenario_id": scenario_id,
            "zone_id": zone_id,
            "action": action,
            "notes": notes,
            "actor": actor,
            "created_at": created_at,
        }
    except Exception as exc:
        raise StorageError(f"Failed to record action for zone {zone_id}") from exc


async def fetch_latest_zone_actions(scenario_id: str) -> dict[str, dict[str, Any]]:
    sql = """
    SELECT id, scenario_id, zone_id, action, notes, actor, created_at
    FROM zone_actions
    WHERE scenario_id = ?
    ORDER BY id DESC
    """
    try:
        conn = await get_connection()
        try:
            cursor = await conn.execute(sql, (scenario_id,))
            rows = await cursor.fetchall()
        finally:
            await conn.close()
    except Exception as exc:
        raise StorageError(f"Failed to fetch zone actions for {scenario_id}") from exc

    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        d = dict(row)
        zid = d["zone_id"]
        if zid not in latest:
            latest[zid] = d
    return latest


async def fetch_zone_action_history(
    scenario_id: str, zone_id: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    if zone_id:
        sql = """
        SELECT id, scenario_id, zone_id, action, notes, actor, created_at
        FROM zone_actions
        WHERE scenario_id = ? AND zone_id = ?
        ORDER BY id DESC
        LIMIT ?
        """
        params: tuple[object, ...] = (scenario_id, zone_id, limit)
    else:
        sql = """
        SELECT id, scenario_id, zone_id, action, notes, actor, created_at
        FROM zone_actions
        WHERE scenario_id = ?
        ORDER BY id DESC
        LIMIT ?
        """
        params = (scenario_id, limit)
    try:
        conn = await get_connection()
        try:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            await conn.close()
    except Exception as exc:
        raise StorageError("Failed to fetch zone action history") from exc
