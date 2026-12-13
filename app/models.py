"""Shared bus data and chat models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from math import ceil
from typing import List, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class Operator(str, Enum):
    KMB = "KMB"
    CTB = "CTB"


class Direction(str, Enum):
    OUTBOUND = "outbound"
    INBOUND = "inbound"

    @classmethod
    def _missing_(cls, value: object) -> Optional[Direction]:
        if not isinstance(value, str):
            return None
        return {
            "o": cls.OUTBOUND,
            "outbound": cls.OUTBOUND,
            "i": cls.INBOUND,
            "inbound": cls.INBOUND,
        }.get(value.strip().casefold())


class RouteSummary(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    operator: Operator
    route: str = Field(min_length=1)
    direction: Direction
    service_type: Optional[str] = Field(default=None, min_length=1)
    origin_tc: str
    origin_sc: str = ""
    origin_en: str
    destination_tc: str
    destination_sc: str = ""
    destination_en: str


class StopInfo(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    operator: Operator
    stop_id: str = Field(min_length=1)
    name_tc: str
    name_sc: str = ""
    name_en: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class RouteStopDetail(BaseModel):
    route: RouteSummary
    stop: StopInfo
    sequence: int = Field(ge=1)


class EtaEntry(BaseModel):
    eta: Optional[AwareDatetime] = None
    remark_tc: str = ""
    remark_sc: str = ""
    remark_en: str = ""

    def remaining_minutes(self, now: Optional[datetime] = None) -> Optional[int]:
        """Round up to whole minutes, clamp past ETAs to zero, and preserve missing ETAs."""
        if self.eta is None:
            return None
        reference = datetime.now(timezone.utc) if now is None else now
        if reference.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        seconds = (
            self.eta.astimezone(timezone.utc) - reference.astimezone(timezone.utc)
        ).total_seconds()
        return max(0, ceil(seconds / 60))


class EtaQueryResult(BaseModel):
    route_stop: RouteStopDetail
    entries: List[EtaEntry] = Field(default_factory=list)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1)
    latitude: Optional[float] = Field(default=None, ge=-90, le=90)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180)


class ChatResponse(BaseModel):
    answer: str
    eta_results: List[EtaQueryResult] = Field(default_factory=list)
