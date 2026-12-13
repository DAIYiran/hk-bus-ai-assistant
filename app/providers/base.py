"""Contract for bus operator adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from app.models import EtaQueryResult, Operator, RouteStopDetail, RouteSummary, StopInfo


class BusProviderError(Exception):
    """An operator lookup failed or returned unusable data."""


class BusProvider(ABC):
    """An asynchronous data source for one bus operator."""

    operator: Operator

    @abstractmethod
    async def list_routes(self) -> List[RouteSummary]:
        """Return available routes, including distinct directions and service variants."""
        raise NotImplementedError

    @abstractmethod
    async def get_route_stops(self, route: RouteSummary) -> List[RouteStopDetail]:
        """Return stops for the given route variant in travel order."""
        raise NotImplementedError

    @abstractmethod
    async def get_stop(self, stop_id: str) -> StopInfo:
        """Look up an operator-specific stop ID, raising BusProviderError on failure."""
        raise NotImplementedError

    @abstractmethod
    async def search_stops(self, query: str) -> List[StopInfo]:
        """Return matching stops, or an empty list if no stops match."""
        raise NotImplementedError

    @abstractmethod
    async def get_eta(self, route_stop: RouteStopDetail) -> EtaQueryResult:
        """Return arrival information for the given stop on a specific route variant."""
        raise NotImplementedError
