"""Verify location queries against offline operator data."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models import Direction, EtaEntry, EtaQueryResult, Operator, RouteStopDetail, RouteSummary
from app.nlp.assistant import BusAssistant
from app.providers.cache import JsonTTLCache
from app.providers.ctb import CtbProvider
from app.providers.kmb import KmbProvider
from app.providers.registry import BusRegistry

LAT, LNG = 22.2946, 114.1695
QUESTION = "附近有什麼車快到"


def stop_row(stop_id, name, latitude):
    return {"stop": stop_id, "name_tc": name, "name_en": name, "lat": latitude, "long": LNG}


class NearbyTests(unittest.TestCase):
    def setUp(self):
        directory = self.enter_context_compat(tempfile.TemporaryDirectory())
        cache = JsonTTLCache(directory, ttl=60)
        cache.set("kmb:stops", [
            stop_row("FAR", "遠站", LAT + 0.006),
            stop_row("NEAR", "近站", LAT + 0.001),
            stop_row("OUT", "範圍外", LAT + 0.01),
        ])
        cache.set("ctb-stop:CITY", stop_row("CITY", "城巴站", LAT + 0.0005))
        transport = httpx.MockTransport(lambda request: self.fail(f"Unexpected request: {request.url}"))
        upstream = httpx.AsyncClient(transport=transport)
        self.kmb = KmbProvider(client=upstream, cache=cache)
        self.ctb = CtbProvider(client=upstream, cache=cache)
        eta = datetime.now(timezone.utc) + timedelta(minutes=4, seconds=30)
        for operator in (self.kmb, self.ctb):
            operator.get_stop_etas = AsyncMock(return_value=[{"route": "1A", "eta": eta.isoformat()}])
        route = RouteSummary(
            operator=Operator.KMB, route="1A", direction=Direction.OUTBOUND, destination_tc="尖沙咀",
            origin_tc="觀塘", origin_en="Kwun Tong", destination_en="Tsim Sha Tsui",
        )
        self.kmb.list_routes = AsyncMock(return_value=[route])
        self.ctb.list_routes = AsyncMock(return_value=[])
        self.kmb.get_route_stops = AsyncMock(return_value=[
            RouteStopDetail(route=route, stop=self.kmb._stop(row), sequence=index)
            for index, row in enumerate(cache.get("kmb:stops"), 1)
        ])
        self.kmb.get_eta = AsyncMock(side_effect=lambda detail: EtaQueryResult(
            route_stop=detail, entries=[EtaEntry(eta=eta)],
        ))
        self.registry = BusRegistry(self.kmb, self.ctb)
        self.client = self.enter_context_compat(TestClient(create_app(self.registry, settings=Settings())))
        self.addCleanup(self.client.portal.call, upstream.aclose)

    def enter_context_compat(self, context):
        value = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        return value

    def test_haversine_sorting_and_radius(self):
        result = self.client.portal.call(self.registry.nearby_stops, LAT, LNG)
        self.assertEqual([(row["stop"].stop_id, row["distance_m"]) for row in result.data],
                         [("CITY", 56), ("NEAR", 111), ("FAR", 667)])
        result = self.client.portal.call(self.registry.nearby_stops, LAT, LNG, 120, 1, Operator.KMB)
        self.assertEqual([row["stop"].stop_id for row in result.data], ["NEAR"])

    def test_nearby_api(self):
        response = self.client.get("/api/stops/nearby", params={"lat": LAT, "lng": LNG, "limit": 1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["nearby_stops"][0]["stop"]["stop_id"], "CITY")
        outside = self.client.get("/api/stops/nearby", params={"lat": 51.5, "lng": -0.12})
        self.assertEqual(outside.json(), {"nearby_stops": [], "warnings": []})
        for query in ("lat=91&lng=0", "lat=0&lng=-181", "lat=0&lng=0&radius_m=-1"):
            with self.subTest(query=query):
                self.assertEqual(self.client.get(f"/api/stops/nearby?{query}").status_code, 422)

    def test_chat_without_coordinates(self):
        for coordinates in ({}, {"latitude": LAT}):
            response = self.client.post("/api/chat", json={"message": QUESTION, **coordinates})
            self.assertEqual(response.status_code, 200)
            self.assertIn("定位附近車站", response.json()["answer"])
        self.kmb.get_stop_etas.assert_not_awaited()

    def test_chat_nearby_arrivals_and_outside_hong_kong(self):
        response = self.client.post("/api/chat", json={"message": QUESTION, "latitude": LAT, "longitude": LNG})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("近站（111 米）", data["answer"])
        self.assertIn("分钟", data["answer"])
        self.assertEqual(data["stop_etas"][0]["distance_m"], 56)
        self.ctb.get_stop_etas.assert_awaited_once_with("CITY")
        outside = self.client.post("/api/chat", json={"message": QUESTION, "latitude": 51.5, "longitude": -0.12})
        self.assertIn("可能不在香港境内", outside.json()["answer"])
        self.assertEqual(self.client.post("/api/chat", json={"message": QUESTION, "latitude": 91}).status_code, 422)

    def test_chat_nearest_route_stop(self):
        response = self.client.post("/api/chat", json={
            "message": "1A 離我最近的站還有幾分鐘", "latitude": LAT, "longitude": LNG,
        })
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("近站（111 米）", data["answer"])
        self.assertEqual(data["eta_results"][0]["route_stop"]["stop"]["stop_id"], "NEAR")
        self.assertEqual(data["eta_results"][0]["entries"][0]["remaining_minutes"], 5)
        self.kmb.get_eta.assert_awaited_once()
        self.kmb.get_stop_etas.assert_not_awaited()

    def test_llm_tool_uses_request_location(self):
        async def completion(request):
            body = json.loads(request.content)
            if body["messages"][-1]["role"] == "tool":
                result = json.loads(body["messages"][-1]["content"])
                self.assertIn("城巴站（56 米）", result["answer"])
                message = {"content": result["answer"]}
            else:
                self.assertIn("get_nearby_arrivals", {tool["function"]["name"] for tool in body["tools"]})
                message = {"tool_calls": [{
                    "id": "nearby", "type": "function",
                    "function": {"name": "get_nearby_arrivals", "arguments": "{}"},
                }]}
            return httpx.Response(200, json={"choices": [{"message": message}]})

        llm = httpx.AsyncClient(transport=httpx.MockTransport(completion))
        self.addCleanup(self.client.portal.call, llm.aclose)
        assistant = BusAssistant(self.registry, Settings(llm_api_key="test"), llm)
        result = self.client.portal.call(assistant.reply, QUESTION, LAT, LNG)
        self.assertEqual(result.mode, "llm")
        self.assertIn("近站（111 米）", result.answer)
