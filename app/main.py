"""FastAPI entry point for the bus assistant."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Path as PathParam, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.config import get_settings
from app.models import ChatRequest, Direction, EtaEntry, Operator
from app.nlp.assistant import BusAssistant
from app.nlp.normalize import rank_stops
from app.providers.cache import JsonTTLCache
from app.providers.registry import BusRegistry

STATIC = Path(__file__).resolve().parents[1] / "static"


def _warnings(*results):
    return list(dict.fromkeys(
        f"{operator.value}：{message}"
        for result in results
        for operator, message in result.warnings.items()
    ))


def _eta_payload(result, now):
    payload = result.model_dump(mode="json")
    for entry, row in zip(result.entries, payload["entries"]):
        row["remaining_minutes"] = entry.remaining_minutes(now)
    return payload


def _stop_eta_payload(row, now):
    try:
        minutes = EtaEntry(eta=row.get("eta") or None).remaining_minutes(now)
    except ValidationError:
        minutes = None
    return {**row, "remaining_minutes": minutes}


def create_app(registry=None, assistant=None, settings=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application):
        config = settings if settings is not None else get_settings()
        active_registry = registry
        if active_registry is None and isinstance(assistant, BusAssistant):
            active_registry = assistant.registry
            if settings is None:
                config = assistant.settings
        owns_registry = active_registry is None
        if owns_registry:
            active_registry = BusRegistry(cache=JsonTTLCache(ttl=config.cache_ttl_seconds))
        try:
            application.state.registry = active_registry
            application.state.assistant = (
                assistant if assistant is not None else BusAssistant(active_registry, config)
            )
            application.state.settings = config
            yield
        finally:
            if owns_registry:
                await active_registry.aclose()

    application = FastAPI(title="香港巴士 AI 助手", lifespan=lifespan)
    application.mount("/static", StaticFiles(directory=STATIC), name="static")

    @application.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @application.get("/api/health")
    async def health():
        key = application.state.settings.llm_api_key
        return {"status": "ok", "mode": "llm" if (key or "").strip() else "local",
                "operators": list(Operator)}

    @application.post("/api/chat")
    async def chat(request: ChatRequest):
        buses = application.state.assistant
        if request.latitude is None and request.longitude is None:
            reply = await buses.reply(request.message)
        else:
            reply = await buses.reply(request.message, latitude=request.latitude, longitude=request.longitude)
        now = datetime.now(timezone.utc)
        payload = reply.model_dump(mode="json")
        payload["eta_results"] = [_eta_payload(result, now) for result in reply.eta_results]
        payload["stop_etas"] = [_stop_eta_payload(row, now) for row in reply.stop_etas]
        return payload

    @application.get("/api/routes/{route_no}")
    async def routes(
        route_no: str = PathParam(pattern=r"\S"),
        operator: Optional[Operator] = None,
        direction: Optional[Direction] = None,
        service_type: Optional[str] = Query(None, pattern=r"\S"),
    ):
        buses = application.state.registry
        result = await buses.find_routes(route_no)
        selected = [
            route for route in result.data
            if (operator is None or route.operator == operator)
            and (direction is None or route.direction == direction)
            and (service_type is None or route.service_type == service_type.strip())
        ]
        operators = {route.operator for route in result.data}
        joint = len(operators) > 1
        if result.warnings and len(operators) + len(result.warnings) == len(Operator):
            joint = None
        stops = await asyncio.gather(*(buses.get_route_stops(route) for route in selected))
        return {
            "routes": selected,
            "is_joint_route": joint,
            "route_stops": [stop for batch in stops for stop in batch.data],
            "warnings": _warnings(result, *stops),
        }

    @application.get("/api/stops/search")
    async def stops(q: str = Query(pattern=r"\S"), operator: Optional[Operator] = None):
        result = await application.state.registry.search_stops(q.strip(), operator)
        return {"matched_stops": rank_stops(q, result.data), "warnings": _warnings(result)}

    @application.get("/api/stops/nearby")
    async def nearby(
        lat: float = Query(ge=-90, le=90),
        lng: float = Query(ge=-180, le=180),
        radius_m: float = Query(default=800, gt=0, allow_inf_nan=False),
        limit: int = Query(default=8, ge=1),
        operator: Optional[Operator] = None,
    ):
        result = await application.state.registry.nearby_stops(lat, lng, radius_m, limit, operator)
        return {"nearby_stops": result.data, "warnings": _warnings(result)}

    @application.get("/api/eta")
    async def eta(
        operator: Operator,
        direction: Direction,
        route: str = Query(pattern=r"\S"),
        stop_id: str = Query(pattern=r"\S"),
        service_type: Optional[str] = Query(None, pattern=r"\S"),
    ):
        buses = application.state.registry
        routes = await buses.find_routes(route, operator)
        batches = await asyncio.gather(*(
            buses.get_route_stops(candidate) for candidate in routes.data
            if candidate.direction == direction
            and (service_type is None or candidate.service_type == service_type.strip())
        ))
        matches = []
        for batch in batches:
            match = next((stop for stop in batch.data if stop.stop.stop_id == stop_id.strip()), None)
            if match is not None:
                matches.append(match)
        results = await asyncio.gather(*(buses.get_eta(match) for match in matches))
        now = datetime.now(timezone.utc)
        return {
            "eta_results": [_eta_payload(result.data, now) for result in results if result.data is not None],
            "warnings": _warnings(routes, *batches, *results),
        }

    @application.get("/api/stop-eta/{operator}/{stop_id}")
    async def stop_eta(operator: Operator, stop_id: str = PathParam(pattern=r"\S")):
        stop_id = stop_id.strip()
        result = await application.state.registry.get_stop_etas(stop_id, operator)
        now = datetime.now(timezone.utc)
        return {
            "stop_etas": [
                _stop_eta_payload({**row, "operator": operator.value, "stop_id": stop_id}, now)
                for row in result.data.get(operator, [])
            ],
            "warnings": _warnings(result),
        }

    return application


app = create_app()
