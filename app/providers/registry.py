"""Aggregate bus operator results while retaining operator-specific failures."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from math import asin, cos, radians, sin, sqrt
from typing import Awaitable, Generic, TypedDict, TypeVar

from app.models import EtaQueryResult, Operator, RouteStopDetail, RouteSummary, StopInfo
from app.providers.base import BusProviderError
from app.providers.cache import JsonTTLCache
from app.providers.ctb import CtbProvider
from app.providers.kmb import KmbProvider

T = TypeVar("T")


class NearbyStop(TypedDict):
    stop: StopInfo
    distance_m: int


def distance_m(latitude: float, longitude: float, stop: StopInfo) -> float:
    """Great-circle distance in metres using the Haversine formula."""
    start, end = radians(latitude), radians(stop.latitude)
    delta_lon = radians(stop.longitude - longitude)
    haversine = sin((end - start) / 2) ** 2 + cos(start) * cos(end) * sin(delta_lon / 2) ** 2
    return 2 * 6_371_000 * asin(sqrt(min(1.0, haversine)))


@dataclass
class RegistryResult(Generic[T]):
    data: T
    warnings: dict[Operator, str] = field(default_factory=dict)


class BusRegistry:
    """Route lookups use the shared KMB (including LWB) and CTB operator IDs."""

    def __init__(
        self,
        kmb: KmbProvider | None = None,
        ctb: CtbProvider | None = None,
        *,
        cache: JsonTTLCache | None = None,
    ):
        if cache is None and (kmb is None or ctb is None):
            cache = JsonTTLCache()
        self.kmb = KmbProvider(cache=cache) if kmb is None else kmb
        self.ctb = CtbProvider(cache=cache) if ctb is None else ctb
        self._providers = {Operator.KMB: self.kmb, Operator.CTB: self.ctb}

    async def aclose(self) -> None:
        await asyncio.gather(self.kmb.aclose(), self.ctb.aclose())

    def _selected(self, operator: Operator | str | None) -> list[Operator]:
        if operator is None:
            return list(self._providers)
        code = operator.strip().upper()
        return [Operator.KMB if code == "LWB" else Operator(code)]

    async def _collect(self, calls: dict[Operator, Awaitable[T]]) -> RegistryResult[dict[Operator, T]]:
        async def attempt(call: Awaitable[T]) -> tuple[T | None, BusProviderError | None]:
            try:
                return await call, None
            except BusProviderError as exc:
                return None, exc

        outcomes = await asyncio.gather(*(attempt(call) for call in calls.values()))
        data = {}
        warnings = {}
        for operator, (value, error) in zip(calls, outcomes):
            if error is None:
                data[operator] = value
            else:
                warnings[operator] = str(error)
        return RegistryResult(data, warnings)

    async def find_routes(
        self, route_no: str, operator: Operator | str | None = None
    ) -> RegistryResult[list[RouteSummary]]:
        route_no = route_no.strip().casefold()
        if not route_no:
            return RegistryResult([])
        result = await self._collect({
            key: self._providers[key].list_routes() for key in self._selected(operator)
        })
        routes = [
            route for available in result.data.values() for route in available
            if route.route.casefold() == route_no
        ]
        return RegistryResult(routes, result.warnings)

    async def is_joint_route(self, route_no: str) -> RegistryResult[bool | None]:
        """Detect service in both feeds. A failed lookup with one match is inconclusive."""
        result = await self.find_routes(route_no)
        operators = {route.operator for route in result.data}
        joint = len(operators) == 2
        if result.warnings and len(operators) + len(result.warnings) == len(self._providers):
            return RegistryResult(None, result.warnings)
        return RegistryResult(joint, result.warnings)

    async def get_route_stops(self, route: RouteSummary) -> RegistryResult[list[RouteStopDetail]]:
        result = await self._collect({route.operator: self._providers[route.operator].get_route_stops(route)})
        return RegistryResult(result.data.get(route.operator, []), result.warnings)

    async def get_eta(self, route_stop: RouteStopDetail) -> RegistryResult[EtaQueryResult | None]:
        operator = route_stop.route.operator
        result = await self._collect({operator: self._providers[operator].get_eta(route_stop)})
        return RegistryResult(result.data.get(operator), result.warnings)

    async def search_stops(
        self, query: str, operator: Operator | str | None = None
    ) -> RegistryResult[list[StopInfo]]:
        result = await self._collect({
            key: self._providers[key].search_stops(query) for key in self._selected(operator)
        })
        return RegistryResult(
            [stop for stops in result.data.values() for stop in stops], result.warnings
        )

    async def nearby_stops(
        self, latitude: float, longitude: float, radius_m: float = 800,
        limit: int = 8, operator: Operator | str | None = None,
    ) -> RegistryResult[list[NearbyStop]]:
        result = await self._collect({
            key: self._providers[key].location_stops() for key in self._selected(operator)
        })
        ranked = []
        for stops in result.data.values():
            for stop in stops:
                distance = distance_m(latitude, longitude, stop)
                if distance <= radius_m:
                    ranked.append((distance, stop))
        ranked.sort(key=lambda item: item[0])
        return RegistryResult(
            [{"stop": stop, "distance_m": round(distance)} for distance, stop in ranked[:limit]],
            result.warnings,
        )

    async def get_stop_etas(
        self, stop_id: str, operator: Operator | str | None = None
    ) -> RegistryResult[dict[Operator, list[dict]]]:
        """Return upstream rows grouped by operator. Stop IDs are operator-specific."""
        return await self._collect({
            key: self._providers[key].get_stop_etas(stop_id) for key in self._selected(operator)
        })
