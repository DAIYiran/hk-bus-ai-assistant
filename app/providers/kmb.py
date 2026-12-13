"""KMB/LWB adapter for the Transport Department's open bus API."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any, Iterator
from urllib.parse import quote

import httpx

from app.models import Direction, EtaEntry, EtaQueryResult, Operator, RouteStopDetail, RouteSummary, StopInfo
from app.providers.base import BusProvider, BusProviderError
from app.providers.cache import JsonTTLCache


def _segment(value: str) -> str:
    return quote(value, safe="")


def _matches_stop(stop: StopInfo, query: str) -> bool:
    # The NLP package also exports the assistant, which imports the providers.
    from app.nlp.normalize import normalize_text

    if query and query in stop.stop_id.casefold():
        return True
    query = normalize_text(query)
    stem = query.removesuffix("站")
    if not query:
        return False
    for value in (stop.name_tc, stop.name_sc, stop.name_en):
        name = normalize_text(value)
        if query in name or (stem and stem != query and stem in name.removesuffix("站")):
            return True
    return False


class _OpenBusProvider(BusProvider):
    """Shared HTTP envelope handling and model conversion for the two APIs."""

    api_url: str
    timeout: float

    def __init__(
        self, client: httpx.AsyncClient | None = None, cache: JsonTTLCache | None = None,
        *, max_retries: int = 2, retry_delay: float = 0.1,
    ):
        if max_retries not in range(3) or retry_delay < 0:
            raise ValueError("max_retries must be 0 to 2 and retry_delay must be non-negative")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.cache = JsonTTLCache() if cache is None else cache
        self._owns_client = client is None
        self._client = httpx.AsyncClient(timeout=self.timeout) if client is None else client

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @contextmanager
    def _parse(self, resource: str) -> Iterator[None]:
        try:
            yield
        except (ValueError, KeyError, TypeError) as exc:
            raise BusProviderError(f"{self.operator.value} {resource}: unusable data ({exc})") from exc

    async def _fetch(self, path: str, expected: type, *, cache_key: str | None = None) -> Any:
        if cache_key is not None:
            cached = self.cache.get(cache_key)
            if isinstance(cached, expected):
                return cached
        url = path if path.startswith("https://") else self.api_url + path
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.get(url)
                response.raise_for_status()
                break
            except httpx.HTTPError as exc:
                retryable = isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)) or (
                    isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {502, 503, 504}
                )
                if not retryable or attempt == self.max_retries:
                    raise BusProviderError(f"{self.operator.value} {path}: {exc}") from exc
                await asyncio.sleep(self.retry_delay)
        with self._parse(path):
            data = response.json()["data"]
            if not isinstance(data, expected):
                raise ValueError(f"expected data of type {expected.__name__}")
            if isinstance(data, list) and any(not isinstance(row, dict) for row in data):
                raise ValueError("expected a list of objects")
        if cache_key is not None:
            self.cache.set(cache_key, data)
        return data

    def _stop(self, row: dict) -> StopInfo:
        return StopInfo(
            operator=self.operator, stop_id=row["stop"],
            name_tc=row["name_tc"], name_sc=row.get("name_sc") or "",
            name_en=row["name_en"], latitude=row["lat"], longitude=row["long"],
        )

    def _route(self, row: dict, direction: Direction, service_type: str | None = None) -> RouteSummary:
        origin, destination = ("orig", "dest")
        if self.operator == Operator.CTB and direction == Direction.INBOUND:
            origin, destination = destination, origin
        return RouteSummary(
            operator=self.operator, route=row["route"], direction=direction,
            service_type=service_type,
            origin_tc=row[f"{origin}_tc"], origin_sc=row.get(f"{origin}_sc") or "",
            origin_en=row[f"{origin}_en"], destination_tc=row[f"{destination}_tc"],
            destination_sc=row.get(f"{destination}_sc") or "", destination_en=row[f"{destination}_en"],
        )

    def _check_operator(self, route: RouteSummary) -> None:
        if route.operator != self.operator:
            raise BusProviderError(f"{self.operator.value} cannot serve a {route.operator.value} route")

    def _eta_result(self, route_stop: RouteStopDetail, rows: list) -> EtaQueryResult:
        with self._parse("ETA"):
            matching = [
                row for row in rows
                if Direction(row["dir"]) == route_stop.route.direction
            ]
            matching.sort(key=lambda row: int(row.get("eta_seq") or 0))
            return EtaQueryResult(
                route_stop=route_stop,
                entries=[
                    EtaEntry(
                        eta=row.get("eta") or None,
                        remark_tc=row.get("rmk_tc") or "",
                        remark_sc=row.get("rmk_sc") or "",
                        remark_en=row.get("rmk_en") or "",
                    )
                    for row in matching
                ],
            )


class KmbProvider(_OpenBusProvider):
    """Use KMB as the shared model's operator for the KMB/LWB feed."""

    operator = Operator.KMB
    api_url = "https://data.etabus.gov.hk/v1/transport/kmb"
    timeout = 10.0

    def __init__(
        self, client: httpx.AsyncClient | None = None, cache: JsonTTLCache | None = None,
        *, max_retries: int = 2, retry_delay: float = 0.1,
    ):
        super().__init__(client, cache, max_retries=max_retries, retry_delay=retry_delay)
        self._stop_lock = asyncio.Lock()
        self._stop_rows = None
        self._stop_index: dict[str, StopInfo] = {}

    async def list_routes(self) -> list[RouteSummary]:
        path = "/route/"
        rows = await self._fetch(path, list, cache_key="kmb:routes")
        with self._parse(path):
            return [self._route(row, Direction(row["bound"]), str(row["service_type"])) for row in rows]

    async def _all_stops(self) -> dict[str, StopInfo]:
        async with self._stop_lock:
            rows = await self._fetch("/stop", list, cache_key="kmb:stops")
            if rows is not self._stop_rows:
                with self._parse("/stop"):
                    self._stop_index = {row["stop"]: self._stop(row) for row in rows}
                self._stop_rows = rows
            return self._stop_index

    async def get_stop(self, stop_id: str) -> StopInfo:
        key = f"kmb:stop:{stop_id}"
        cached = self.cache.get(key)
        if isinstance(cached, dict):
            with self._parse("cached stop"):
                return self._stop(cached)
        try:
            stop = (await self._all_stops()).get(stop_id)
        except BusProviderError:
            stop = None
        if stop is not None:
            return stop
        return await self._get_single_stop(stop_id)

    async def _get_single_stop(self, stop_id: str) -> StopInfo:
        path = f"/stop/{_segment(stop_id)}"
        row = await self._fetch(path, dict, cache_key=f"kmb:stop:{stop_id}")
        with self._parse(path):
            return self._stop(row)

    async def get_route_stops(self, route: RouteSummary) -> list[RouteStopDetail]:
        self._check_operator(route)
        service = _segment(route.service_type or "1")
        path = f"/route-stop/{_segment(route.route)}/{route.direction.value}/{service}"
        rows = await self._fetch(path, list, cache_key=f"kmb:{path}")
        if not rows:
            return []
        try:
            index = await self._all_stops()
        except BusProviderError:
            index = {}
        with self._parse(path):
            ordered = sorted((int(row["seq"]), row["stop"]) for row in rows)
            missing_ids = dict.fromkeys(stop_id for _, stop_id in ordered if stop_id not in index)
            missing = await asyncio.gather(*(self._get_single_stop(stop_id) for stop_id in missing_ids))
            fallback = dict(zip(missing_ids, missing))
            stops = [index[stop_id] if stop_id in index else fallback[stop_id] for _, stop_id in ordered]
            return [
                RouteStopDetail(route=route, stop=stop, sequence=sequence)
                for (sequence, _), stop in zip(ordered, stops)
            ]

    async def location_stops(self) -> list[StopInfo]:
        return list((await self._all_stops()).values())

    async def search_stops(self, query: str) -> list[StopInfo]:
        query = query.strip().casefold()
        if not query:
            return []
        return [stop for stop in (await self._all_stops()).values() if _matches_stop(stop, query)]

    async def get_eta(self, route_stop: RouteStopDetail) -> EtaQueryResult:
        route = route_stop.route
        self._check_operator(route)
        stop_id = _segment(route_stop.stop.stop_id)
        path = f"/eta/{stop_id}/{_segment(route.route)}/{_segment(route.service_type or '1')}"
        return self._eta_result(route_stop, await self._fetch(path, list))

    async def get_stop_etas(self, stop_id: str) -> list[dict]:
        """Return upstream rows with route, direction, and sequence intact."""
        return await self._fetch(f"/stop-eta/{_segment(stop_id)}", list)
