"""Offline provider and registry tests using the public APIs' JSON envelopes."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import httpx

from app.models import Direction, Operator
from app.providers.cache import JsonTTLCache
from app.providers.ctb import CtbProvider
from app.providers.kmb import KmbProvider
from app.providers.registry import BusRegistry


ENDPOINTS = {
    "KMB": "/v1/transport/kmb",
    "CTB": "/v2/transport/citybus",
}


def route_row(number):
    return {
        "route": number, "orig_tc": "堅尼地城", "orig_sc": "坚尼地城",
        "orig_en": "Kennedy Town", "dest_tc": "觀塘", "dest_sc": "观塘",
        "dest_en": "Kwun Tong",
    }


def stop_row(stop_id):
    return {
        "stop": stop_id, "name_tc": "觀塘站", "name_sc": "观塘站",
        "name_en": "Kwun Tong Station", "lat": "22.312", "long": "114.226",
    }


ETA_ROWS = [
    {"dir": "I", "eta_seq": 1, "eta": "2026-12-13T13:01:00+08:00"},
    {"dir": "O", "eta_seq": 2, "eta": "", "rmk_tc": "未有班次", "rmk_en": "No departure"},
    {"dir": "O", "eta_seq": 1, "eta": "2026-12-13T13:07:00+08:00"},
]


class CacheTests(unittest.TestCase):
    def test_persistence_per_entry_ttl_and_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory, patch("app.providers.cache.time.time") as now:
            now.return_value = 100
            cache = JsonTTLCache(directory, ttl=10)
            cache.set("test:default", {"text": "九巴"})
            default_path = next(Path(directory).glob("*.json"))
            cache.set("test:short", [], ttl=2)
            now.return_value = 101
            reopened = JsonTTLCache(directory)
            self.assertEqual(dict(reopened.items("test")), {"test:default": {"text": "九巴"}, "test:short": []})
            self.assertEqual(reopened.get("test:default"), {"text": "九巴"})
            now.return_value = 102
            self.assertIsNone(reopened.get("test:short"))
            default_path.write_text("{invalid", encoding="utf-8")
            self.assertIsNone(JsonTTLCache(directory).get("test:default"))
            self.assertEqual(reopened.get("test:default"), {"text": "九巴"})
            now.return_value = 110
            self.assertIsNone(reopened.get("test:default"))
            cache.set("test:disabled", [1], ttl=0)
            self.assertIsNone(cache.get("test:disabled"))


class ProvidersTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = JsonTTLCache(directory.name)
        self.requests = Counter()
        self.active_stops = 0
        self.peak_stops = 0
        self.responses = {
            ENDPOINTS["KMB"] + "/route/": [
                dict(route_row("101"), bound="O", service_type="1"),
                dict(route_row("101"), bound="I", service_type="1"),
                dict(route_row("101"), bound="O", service_type=2),
                dict(route_row("A43"), bound="O", service_type="1"),
            ],
            ENDPOINTS["KMB"] + "/stop": [stop_row("K1")],
            ENDPOINTS["KMB"] + "/stop/K2": stop_row("K2"),
            ENDPOINTS["KMB"] + "/route-stop/101/outbound/1": [
                {"seq": 2, "stop": "K2"}, {"seq": 1, "stop": "K1"},
            ],
            ENDPOINTS["KMB"] + "/eta/K1/101/1": ETA_ROWS,
            ENDPOINTS["KMB"] + "/stop-eta/K1": [dict(ETA_ROWS[0], route="101", co="KMB")],
            ENDPOINTS["CTB"] + "/route/CTB": [dict(route_row("101"), co="CTB")],
            ENDPOINTS["CTB"] + "/route-stop/CTB/101/outbound": [
                {"dir": "O", "seq": 3, "stop": "003"},
                {"dir": "O", "seq": 1, "stop": "001"},
                {"dir": "O", "seq": 2, "stop": "002"},
            ],
            ENDPOINTS["CTB"] + "/eta/CTB/001/101": ETA_ROWS,
            "/v1/transport/batch/stop-eta/CTB/001": [dict(ETA_ROWS[0], route="101", co="CTB")],
        }
        for stop_id in ("001", "002", "003"):
            self.responses[ENDPOINTS["CTB"] + f"/stop/{stop_id}"] = stop_row(stop_id)

        async def handler(request):
            path = request.url.path
            self.requests[path] += 1
            if path.startswith(ENDPOINTS["CTB"] + "/stop/"):
                self.active_stops += 1
                self.peak_stops = max(self.peak_stops, self.active_stops)
                await asyncio.sleep(0)
                self.active_stops -= 1
            value = self.responses.get(path, 404)
            if isinstance(value, int):
                return httpx.Response(value)
            return httpx.Response(200, json={"data": value})

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(self.client.aclose)
        self.kmb = KmbProvider(self.client, self.cache)
        self.ctb = CtbProvider(self.client, self.cache, stop_concurrency=2)
        self.registry = BusRegistry(self.kmb, self.ctb)

    async def test_kmb_routes_stop_fallback_search_and_eta(self):
        routes = await self.kmb.list_routes()
        self.assertEqual([route.service_type for route in routes[:3]], ["1", "1", "2"])
        self.assertEqual(routes[1].direction, Direction.INBOUND)
        stops = await self.kmb.get_route_stops(routes[0])
        self.assertEqual([(item.sequence, item.stop.stop_id) for item in stops], [(1, "K1"), (2, "K2")])
        self.assertEqual((await self.kmb.get_stop("K2")).stop_id, "K2")
        self.assertEqual([item.stop_id for item in await self.kmb.search_stops(" 观塘 ")], ["K1"])
        self.assertEqual(self.requests[ENDPOINTS["KMB"] + "/stop"], 1)
        self.assertEqual(self.requests[ENDPOINTS["KMB"] + "/stop/K2"], 1)
        eta = await self.kmb.get_eta(stops[0])
        self.assertEqual([entry.eta.minute if entry.eta else None for entry in eta.entries], [7, None])
        self.assertEqual(eta.entries[1].remark_tc, "未有班次")
        inbound = stops[0].model_copy(update={"route": routes[1]})
        self.assertEqual([entry.eta.minute for entry in (await self.kmb.get_eta(inbound)).entries], [1])
        self.assertEqual((await self.kmb.get_stop_etas("K1"))[0]["route"], "101")
        self.assertEqual(self.requests[ENDPOINTS["KMB"] + "/eta/K1/101/1"], 2)

    async def test_kmb_stop_fallback_when_bulk_fails(self):
        self.responses[ENDPOINTS["KMB"] + "/stop"] = 503
        self.assertEqual((await self.kmb.get_stop("K2")).stop_id, "K2")

    async def test_ctb_reverses_endpoints_limits_concurrency_and_reuses_disk(self):
        outbound, inbound = await self.ctb.list_routes()
        self.assertEqual(outbound.direction, Direction.OUTBOUND)
        self.assertEqual(inbound.direction, Direction.INBOUND)
        for language in ("tc", "sc", "en"):
            self.assertEqual(getattr(inbound, f"origin_{language}"), getattr(outbound, f"destination_{language}"))
            self.assertEqual(getattr(inbound, f"destination_{language}"), getattr(outbound, f"origin_{language}"))
        self.assertEqual(await self.ctb.search_stops("Kwun"), [])
        stops = await self.ctb.get_route_stops(outbound)
        self.assertEqual([item.stop.stop_id for item in stops], ["001", "002", "003"])
        self.assertEqual(self.peak_stops, 2)
        reopened = CtbProvider(self.client, JsonTTLCache(self.cache.directory))
        results = await reopened.search_stops(" KWUN ")
        self.assertEqual({stop.stop_id for stop in results}, {"001", "002", "003"})
        self.assertEqual((await reopened.get_stop("001")).stop_id, "001")
        self.assertEqual(self.requests[ENDPOINTS["CTB"] + "/stop/001"], 1)
        eta = await self.ctb.get_eta(stops[0])
        self.assertEqual([entry.eta.minute if entry.eta else None for entry in eta.entries], [7, None])

    async def test_registry_joint_and_operator_dispatch(self):
        result = await self.registry.find_routes(" 101 ")
        self.assertEqual(len(result.data), 5)
        self.assertEqual(result.warnings, {})
        self.assertTrue((await self.registry.is_joint_route("101")).data)
        self.assertFalse((await self.registry.is_joint_route("A43")).data)
        self.assertEqual(len((await self.registry.find_routes("101", "ctb")).data), 2)
        self.assertEqual(len((await self.registry.find_routes(" a43 ", "lwb")).data), 1)
        route = result.data[0]
        stops = (await self.registry.get_route_stops(route)).data
        self.assertEqual(len((await self.registry.get_eta(stops[0])).data.entries), 2)
        await self.ctb.get_stop("001")
        matches = await self.registry.search_stops("觀塘")
        self.assertEqual({stop.operator for stop in matches.data}, {Operator.CTB, Operator.KMB})
        etas = await self.registry.get_stop_etas("001", Operator.CTB)
        self.assertEqual(etas.data[Operator.CTB][0]["route"], "101")
        self.assertEqual(etas.warnings, {})

    async def test_registry_preserves_successes_with_operator_warnings(self):
        self.responses[ENDPOINTS["CTB"] + "/route/CTB"] = 503
        result = await self.registry.find_routes("101")
        self.assertEqual({route.operator for route in result.data}, {Operator.KMB})
        self.assertIn("503", result.warnings[Operator.CTB])
        joint = await self.registry.is_joint_route("101")
        self.assertIsNone(joint.data)
        self.assertIn(Operator.CTB, joint.warnings)
        etas = await self.registry.get_stop_etas("K1")
        self.assertEqual(etas.data[Operator.KMB][0]["route"], "101")
        self.assertIn(Operator.CTB, etas.warnings)
        self.responses[ENDPOINTS["KMB"] + "/stop"] = 503
        await self.ctb.get_stop("001")
        matches = await self.registry.search_stops("觀塘")
        self.assertEqual([stop.operator for stop in matches.data], [Operator.CTB])
        self.assertIn(Operator.KMB, matches.warnings)
