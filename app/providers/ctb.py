"""Citybus adapter for the DATA.GOV.HK open bus API."""

from __future__ import annotations

import asyncio

import httpx

from app.models import Direction, EtaQueryResult, Operator, RouteStopDetail, RouteSummary, StopInfo
from app.providers.cache import JsonTTLCache
from app.providers.kmb import _OpenBusProvider, _matches_stop, _segment


class CtbProvider(_OpenBusProvider):
    operator = Operator.CTB
    api_url = "https://rt.data.gov.hk/v2/transport/citybus"
    timeout = 25.0
    stop_eta_url = "https://rt.data.gov.hk/v1/transport/batch/stop-eta/CTB"

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        cache: JsonTTLCache | None = None,
        *,
        stop_concurrency: int = 8,
    ):
        if stop_concurrency < 1:
            raise ValueError("stop_concurrency must be positive")
        super().__init__(client, cache)
        self._stop_slots = asyncio.Semaphore(stop_concurrency)

    async def list_routes(self) -> list[RouteSummary]:
        path = "/route/CTB"
        rows = await self._fetch(path, list, cache_key="ctb:routes")
        with self._parse(path):
            return [self._route(row, direction) for row in rows for direction in Direction]

    async def get_stop(self, stop_id: str) -> StopInfo:
        path = f"/stop/{_segment(stop_id)}"
        async with self._stop_slots:
            row = await self._fetch(path, dict, cache_key=f"ctb-stop:{stop_id}")
        with self._parse(path):
            return self._stop(row)

    async def get_route_stops(self, route: RouteSummary) -> list[RouteStopDetail]:
        self._check_operator(route)
        path = f"/route-stop/CTB/{_segment(route.route)}/{route.direction.value}"
        rows = await self._fetch(path, list, cache_key=f"ctb:{path}")
        with self._parse(path):
            ordered = sorted((int(row["seq"]), row["stop"]) for row in rows)
            stops = await asyncio.gather(*(self.get_stop(stop_id) for _, stop_id in ordered))
            return [
                RouteStopDetail(route=route, stop=stop, sequence=sequence)
                for (sequence, _), stop in zip(ordered, stops)
            ]

    async def location_stops(self) -> list[StopInfo]:
        stops = []
        for _, row in self.cache.items("ctb-stop"):
            with self._parse("cached stop"):
                stops.append(self._stop(row))
        return stops

    async def search_stops(self, query: str) -> list[StopInfo]:
        query = query.strip().casefold()
        if not query:
            return []
        return [stop for stop in await self.location_stops() if _matches_stop(stop, query)]

    async def get_eta(self, route_stop: RouteStopDetail) -> EtaQueryResult:
        route = route_stop.route
        self._check_operator(route)
        stop_id = _segment(route_stop.stop.stop_id)
        path = f"/eta/CTB/{stop_id}/{_segment(route.route)}"
        return self._eta_result(route_stop, await self._fetch(path, list))

    async def get_stop_etas(self, stop_id: str) -> list[dict]:
        """Return the government's Citybus batch stop ETA rows."""
        return await self._fetch(f"{self.stop_eta_url}/{_segment(stop_id)}", list)
