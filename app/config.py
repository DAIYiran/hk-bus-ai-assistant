"""Read application settings from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Settings:
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    cache_ttl_seconds: int = 300


def get_settings() -> Settings:
    """Load fresh settings from the current process environment."""
    raw_ttl = os.getenv("CACHE_TTL_SECONDS", "").strip()
    try:
        ttl = int(raw_ttl) if raw_ttl else Settings.cache_ttl_seconds
    except ValueError as exc:
        raise ValueError("CACHE_TTL_SECONDS must be a non-negative integer") from exc
    if ttl < 0:
        raise ValueError("CACHE_TTL_SECONDS must be a non-negative integer")

    return Settings(
        llm_api_key=os.getenv("LLM_API_KEY", "").strip() or None,
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip() or None,
        llm_model=os.getenv("LLM_MODEL", "").strip() or None,
        cache_ttl_seconds=ttl,
    )
