"""Offline stop matching, local replies, and tool-calling integration."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone

import httpx

from app.config import Settings
from app.models import Direction, EtaEntry, EtaQueryResult, Operator, RouteStopDetail, RouteSummary, StopInfo
from app.nlp import BusAssistant, extract_query_hints, rank_stops, score_stop_match
from app.providers.base import BusProviderError
from app.providers.registry import BusRegistry


class MockProvider:
    def __init__(self, operator, number="101", *, no_eta=False):
        self.operator = operator
        self.no_eta = no_eta
        self.eta = datetime.now(timezone.utc) + timedelta(minutes=5)
        self.stop = StopInfo(operator=operator, stop_id=operator.value, name_tc="尖沙咀碼頭",
                             name_sc="尖沙咀码头", name_en="Tsim Sha Tsui Pier",
                             latitude=22.3, longitude=114.2)
        self.route = RouteSummary(
            operator=operator, route=number, direction=Direction.OUTBOUND,
            origin_tc="觀塘", origin_en="Kwun Tong", destination_tc="中環",
            destination_en="Central", service_type="1" if operator == Operator.KMB else None,
        )

    async def list_routes(self):
        return [self.route]

    async def get_route_stops(self, route):
        return [RouteStopDetail(route=route, stop=self.stop, sequence=1)]

    async def get_eta(self, route_stop):
        entries = [] if self.no_eta else [EtaEntry(eta=self.eta)]
        return EtaQueryResult(route_stop=route_stop, entries=entries)

    async def search_stops(self, query):
        return [self.stop] if any(query.casefold() in name.casefold() for name in (
            self.stop.name_tc, self.stop.name_sc, self.stop.name_en,
        )) else []

    async def get_stop_etas(self, stop_id):
        if stop_id != self.stop.stop_id:
            raise AssertionError("Stop IDs are operator-specific")
        if self.no_eta:
            return []
        return [{"route": self.route.route, "eta": self.eta.isoformat(), "dest_tc": "中環"}]


class NormalizationTests(unittest.TestCase):
    def test_bilingual_exact_and_fuzzy_ranking(self):
        pier = MockProvider(Operator.KMB).stop
        other = pier.model_copy(update={
            "stop_id": "other", "name_tc": "觀塘碼頭", "name_sc": "观塘码头",
            "name_en": "Kwun Tong Pier",
        })
        for query in ("尖沙嘴碼頭", "尖沙咀码头", "TSIM SHA TSUI PIER!", "Tsim Sha Tsu Pier", "尖沙咀碼"):
            with self.subTest(query=query):
                self.assertEqual(rank_stops(query, [other, pier], limit=1), [pier])
        self.assertEqual(score_stop_match("尖沙嘴码头", pier), 1)
        self.assertEqual(rank_stops("機場", [other, pier]), [])

    def test_route_numbers_operators_and_hints(self):
        for number in ("1A", "720", "101", "A21", "N241", "E23A"):
            with self.subTest(number=number):
                hints = extract_query_hints(f"LWB{number.lower()}往中環在尖沙嘴碼頭幾時到？")
                self.assertEqual(hints.route_no, number)
                self.assertEqual(hints.operator, Operator.KMB)
                self.assertEqual(hints.direction_hint, "中环")
                self.assertEqual(hints.stop_query, "尖沙咀码头")
                self.assertEqual(hints.intent, "route_eta")
        self.assertEqual(extract_query_hints("CTB 720 去中環").operator, Operator.CTB)
        self.assertEqual(extract_query_hints("城巴 720 去中環").intent, "route_info")
        self.assertEqual(extract_query_hints("尖沙嘴碼頭下一班車").stop_query, "尖沙咀码头")
        self.assertEqual(extract_query_hints("When will A21 arrive at Tsim Sha Tsui?").stop_query,
                         "tsim sha tsui")
        self.assertEqual(extract_query_hints("尖沙咀碼頭 A21 號線資料").intent, "route_info")


class AssistantTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.kmb = MockProvider(Operator.KMB)
        self.ctb = MockProvider(Operator.CTB)
        self.registry = BusRegistry(self.kmb, self.ctb)
        self.assistant = BusAssistant(self.registry, Settings())

    async def test_local_route_info_and_joint_route(self):
        reply = await self.assistant.reply("九巴 101 去中環")
        self.assertEqual(reply.mode, "local")
        self.assertEqual(reply.routes, [self.kmb.route])
        self.assertEqual(len(reply.route_stops), 1)
        self.assertTrue(reply.is_joint_route)
        self.assertIn("联营", reply.answer)

    async def test_local_route_eta_and_chat_response(self):
        reply = await self.assistant.reply("101往中環在尖沙嘴碼頭幾時到？")
        self.assertEqual(len(reply.eta_results), 2)
        self.assertIn("分钟", reply.answer)
        self.assertEqual(reply.to_chat_response().eta_results, reply.eta_results)

    async def test_local_stop_eta_and_fuzzy_candidate_search(self):
        for question in ("尖沙嘴碼頭下一班車", "Tsim Sha Tsu Pier arrivals", "尖沙咀碼投到站時間"):
            with self.subTest(question=question):
                reply = await self.assistant.reply(question)
                self.assertEqual(reply.matched_stops, [self.kmb.stop, self.ctb.stop])
                self.assertEqual({row["operator"] for row in reply.stop_etas}, {"KMB", "CTB"})
                self.assertIn("101", reply.answer)

    async def test_local_help_and_missing_stop(self):
        reply = await self.assistant.reply("你好")
        self.assertIn("可以查", reply.answer)
        self.assertEqual(reply.routes, [])
        reply = await self.assistant.reply("101 下一班車")
        self.assertIn("哪个站", reply.answer)
        self.assertEqual(reply.eta_results, [])

    async def test_no_eta_and_partial_provider_warning(self):
        self.kmb.no_eta = True
        for message in ("九巴 101 尖沙嘴碼頭幾時到", "九巴 尖沙嘴碼頭下一班車"):
            reply = await self.assistant.reply(message)
            self.assertIn("尾班车", reply.answer)

        async def unavailable():
            raise BusProviderError("operator unavailable")

        self.ctb.list_routes = unavailable
        reply = await self.assistant.reply("101 路線資料")
        self.assertFalse(reply.is_joint_route)
        self.assertEqual(reply.routes, [self.kmb.route])
        self.assertEqual(len(reply.warnings), 1)
        self.assertIn("CTB", reply.warnings[0])

    async def test_llm_complete_two_rounds(self):
        requests = []

        def handler(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer offline-key")
            body = json.loads(request.content)
            requests.append(body)
            self.assertEqual(body["model"], "test-model")
            self.assertEqual(len(body["tools"]), 4)
            if len(requests) == 1:
                return completion(tool_calls=[tool_call("one", "find_routes", {"route_no": "101"})])
            tool_result = json.loads(body["messages"][-1]["content"])
            if len(requests) == 2:
                self.assertTrue(tool_result["is_joint_route"])
                self.assertEqual(body["messages"][-1]["tool_call_id"], "one")
                return completion(tool_calls=[tool_call(
                    "two", "get_route_stop_eta",
                    {"route_no": "101", "stop_query": "Tsim Sha Tsui Pier", "operator": "KMB"},
                )])
            self.assertEqual(body["messages"][-1]["tool_call_id"], "two")
            self.assertEqual(len(tool_result["eta_results"]), 1)
            return completion(content="101 联营路线，九巴班次预计约 5 分钟抵达。")

        reply = await self.llm_reply(handler)
        self.assertEqual(len(requests), 3)
        self.assertEqual(reply.mode, "llm")
        self.assertTrue(reply.is_joint_route)
        self.assertEqual(len(reply.routes), 2)
        self.assertEqual(len(reply.route_stops), 1)
        self.assertEqual(len(reply.eta_results), 1)
        self.assertEqual(reply.matched_stops, [self.kmb.stop])
        self.assertIn("5 分钟", reply.answer)

    async def test_llm_failure_falls_back(self):
        def timeout(request):
            raise httpx.ReadTimeout("timeout", request=request)

        for handler in (timeout, lambda _: httpx.Response(503),
                        lambda _: httpx.Response(200, json={"choices": []}),
                        lambda _: completion(content="  "),
                        lambda _: completion(tool_calls=[tool_call("one", "unknown", {})])):
            with self.subTest(handler=handler):
                reply = await self.llm_reply(handler)
                self.assertEqual(reply.mode, "local")
                self.assertEqual(len(reply.eta_results), 2)
                self.assertIn("本地查询", reply.warnings[-1])

    async def test_llm_stops_after_three_tool_rounds(self):
        count = 0

        def handler(request):
            nonlocal count
            count += 1
            if count == 4:
                self.assertEqual(json.loads(request.content)["tool_choice"], "none")
            return completion(tool_calls=[tool_call(str(count), "find_routes", {"route_no": "101"})])

        reply = await self.llm_reply(handler)
        self.assertEqual(count, 4)
        self.assertEqual(reply.mode, "local")

    async def llm_reply(self, handler):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assistant = BusAssistant(
                self.registry, Settings("offline-key", "https://example.test/v1", "test-model"), client,
            )
            return await assistant.reply("101 在尖沙咀碼頭幾時到")


def tool_call(call_id, name, arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def completion(**message):
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", **message}}]})
