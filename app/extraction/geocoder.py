from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from app.core.config import settings

try:
    from geopy.exc import GeocoderServiceError
    from geopy.exc import GeocoderTimedOut
    from geopy.geocoders import Nominatim
except ImportError:  # pragma: no cover
    GeocoderServiceError = Exception  # type: ignore[assignment,misc]
    GeocoderTimedOut = Exception  # type: ignore[assignment,misc]
    Nominatim = None  # type: ignore[assignment]

_logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=2)


class Geocoder:
    def __init__(self) -> None:
        self._geolocator = (
            Nominatim(user_agent=settings.GEOCODER_USER_AGENT)
            if Nominatim is not None
            else None
        )
        _logger.info(
            "Geocoder initialised (geopy=%s user_agent=%s)",
            self._geolocator is not None,
            settings.GEOCODER_USER_AGENT,
        )

    def _geocode_sync(self, location: str) -> tuple[float, float] | None:
        if self._geolocator is None:
            return None
        try:
            cleaned = location.strip().strip("[]()\"' ")
            VAGUE_TOKENS = {
                "india", "city", "district", "area", "region", "village", "state",
                "north", "south", "east", "west", "central", "nearby", "here",
                "there", "near", "town", "suburb", "market",
            }
            tokens = cleaned.split()
            if len(tokens) == 1 and tokens[0].lower() in VAGUE_TOKENS:
                return None
            query = f"{cleaned}, India"
            time.sleep(1.1)
            result = self._geolocator.geocode(query, timeout=10)
            if result is not None:
                return (result.latitude, result.longitude)
            return None
        except (GeocoderServiceError, GeocoderTimedOut):
            _logger.debug("Geocoding failed for: %s", location)
            return None

    async def resolve(self, locations: list[str]) -> tuple[float, float] | None:
        if self._geolocator is None:
            return None
        loop = asyncio.get_running_loop()
        for location in locations:
            coords = await loop.run_in_executor(_executor, self._geocode_sync, location)
            if coords is not None:
                return coords
        return None
