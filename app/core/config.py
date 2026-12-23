from __future__ import annotations

from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    APP_NAME: str = "DisasterLens AI"
    APP_SUBTITLE: str = "Multimodal Disaster Intelligence & Geospatial Damage Assessment Engine"
    PROJECT_SLUG: str = "disasterlens-ai"
    TEAM_NAME: str = "Team CodeNove"
    TEAM_MEMBERS: tuple[str, ...] = ("P. Khadar Khan", "N. Satheesh Reddy")
    EVENT_NAME: str = "IGNITE 2026 — 25-Hour Hackathon (Hard Track, Problem Statement 4) | Raghu Artificial Intelligence Club (RAIC)"
    REPO_URL: str = "https://github.com/PKhadarkhan/DisasterLens-AI"
    MINILM_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    CLIP_MODEL_NAME: str = "openai/clip-vit-base-patch32"
    TILES_DIR: str = "data/tiles"
    HEATMAPS_DIR: str = "data/heatmaps"
    DATABASE_URL: str = "data/disasterlens.db"
    LOG_LEVEL: str = "INFO"


settings = Settings()
