"""Exercise the HTTP boundary without calling external bus or AI services."""

from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models import Direction, EtaEntry, EtaQueryResult, Operator, RouteStopDetail, RouteSummary, StopInfo
from app.nlp.assistant import AssistantReply, BusAssistant
from app.providers.registry import BusRegistry, RegistryResult


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.route = RouteSummary(
            operator=Operator.KMB, route="101", direction=Direction.OUTBOUND, service_type="1",
            origin_tc="觀塘", origin_en="Kwun Tong", destination_tc="堅尼地城",
            destination_en="Kennedy Town",
        )
        self.inbound = self.route.model_copy(update={"direction": Direction.INBOUND})
        self.citybus = self.route.model_copy(update={"operator": Operator.CTB, "service_type": None})
        self.stop = StopInfo(
            operator=Operator.KMB, stop_id="ABC", name_tc="旺角站",
            name_en="Mong Kok Station", latitude=22.32, longitude=114.17,
        )
        self.route_stop = RouteStopDetail(route=self.route, stop=self.stop, sequence=1)
        eta_time = datetime.now(timezone.utc) + timedelta(minutes=3, seconds=30)
        self.result = EtaQueryResult(
            route_stop=self.route_stop, entries=[EtaEntry(eta=eta_time), EtaEntry(remark_tc="暫停服務")],
        )
        self.raw_eta = {"route": "101", "eta": eta_time.isoformat()}
        self.registry = AsyncMock(spec=BusRegistry)
        self.registry.find_routes.return_value = RegistryResult([self.inbound, self.route, self.citybus])
        self.registry.get_route_stops.return_value = RegistryResult([self.route_stop])
        self.registry.get_eta.return_value = RegistryResult(self.result)
        self.registry.search_stops.return_value = RegistryResult([self.stop], {Operator.CTB: "暫未回應"})
        self.registry.get_stop_etas.return_value = RegistryResult({
            Operator.KMB: [self.raw_eta, {"route": "1A", "eta": None}, {"route": "2", "eta": "invalid"}],
        })
        self.assistant = AsyncMock(spec=BusAssistant)
        self.assistant.reply.return_value = AssistantReply(
            answer="預計四分鐘", mode="local", eta_results=[self.result], stop_etas=[self.raw_eta],
        )
        client = TestClient(create_app(self.registry, self.assistant, Settings()))
        self.client = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)

    def payload(self, path, **params):
        response = self.client.get(path, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_index_and_static_assets(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("香港巴士 AI 助手", response.text)
        for asset in ("styles.css", "app.js"):
            self.assertEqual(self.client.get(f"/static/{asset}").status_code, 200)

    def test_health_and_owned_registry_lifespan(self):
        self.assertEqual(self.payload("/api/health"), {
            "status": "ok", "mode": "local", "operators": ["KMB", "CTB"],
        })
        with patch("app.main.BusRegistry", return_value=self.registry) as factory:
            with TestClient(create_app(settings=Settings(llm_api_key="test", cache_ttl_seconds=7))) as client:
                self.assertEqual(client.get("/api/health").json()["mode"], "llm")
                self.registry.aclose.assert_not_awaited()
            self.registry.aclose.assert_awaited_once()
            self.assertEqual(factory.call_args.kwargs["cache"].ttl, 7)

    def test_chat_serializes_reply_and_countdowns(self):
        response = self.client.post("/api/chat", json={"message": "  101 幾時到  "})
        self.assertEqual(response.status_code, 200)
        self.assistant.reply.assert_awaited_once_with("101 幾時到")
        data = response.json()
        self.assertEqual(data["answer"], "預計四分鐘")
        self.assertEqual([entry["remaining_minutes"] for entry in data["eta_results"][0]["entries"]], [4, None])
        self.assertEqual(data["stop_etas"][0]["remaining_minutes"], 4)

    def test_routes_filter_and_keep_joint_route_status(self):
        data = self.payload("/api/routes/101", operator="KMB", direction="O", service_type="1")
        self.assertEqual(data["routes"], [self.route.model_dump(mode="json")])
        self.assertTrue(data["is_joint_route"])
        self.assertEqual(data["route_stops"][0]["stop"]["stop_id"], "ABC")
        self.registry.get_route_stops.assert_awaited_once_with(self.route)

    def test_routes_report_partial_source_failure(self):
        self.registry.find_routes.return_value = RegistryResult([self.route], {Operator.CTB: "暫未回應"})
        data = self.payload("/api/routes/101")
        self.assertIsNone(data["is_joint_route"])
        self.assertEqual(data["warnings"], ["CTB：暫未回應"])
        self.assertEqual(len(data["routes"]), 1)

    def test_stops_search_ranks_and_preserves_warnings(self):
        other = self.stop.model_copy(update={"stop_id": "OTHER", "name_tc": "旺角站附近"})
        self.registry.search_stops.return_value.data.insert(0, other)
        data = self.payload("/api/stops/search", q=" 旺角站 ")
        self.assertEqual(data["matched_stops"][0]["stop_id"], "ABC")
        self.assertEqual(data["warnings"], ["CTB：暫未回應"])
        self.registry.search_stops.assert_awaited_once_with("旺角站", None)

    def test_eta_resolves_route_stop_and_queries_provider(self):
        params = dict(operator="KMB", route="101", direction="outbound", service_type="1")
        data = self.payload("/api/eta", stop_id="ABC", **params)
        self.assertEqual(data["eta_results"][0]["entries"][0]["remaining_minutes"], 4)
        self.registry.get_eta.assert_awaited_once_with(self.route_stop)
        self.assertEqual(self.payload("/api/eta", stop_id="UNKNOWN", **params)["eta_results"], [])
        self.assertEqual(self.registry.get_eta.await_count, 1)

    def test_stop_eta_preserves_rows_and_adds_countdowns(self):
        data = self.payload("/api/stop-eta/KMB/ABC")
        self.assertEqual([row["remaining_minutes"] for row in data["stop_etas"]], [4, None, None])
        self.assertEqual(data["stop_etas"][0]["operator"], "KMB")
        self.assertEqual(data["stop_etas"][0]["stop_id"], "ABC")
        self.registry.get_stop_etas.assert_awaited_once_with("ABC", Operator.KMB)

    def test_invalid_parameters(self):
        for path in (
            "/api/routes/101?direction=wrong", "/api/routes/101?operator=wrong",
            "/api/routes/101?service_type=%20", "/api/stops/search", "/api/stops/search?q=%20",
            "/api/eta", "/api/eta?operator=KMB&direction=O&route=101&stop_id=",
            "/api/stop-eta/unknown/ABC", "/api/stop-eta/KMB/%20",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 422)
        self.assertEqual(self.client.post("/api/chat", json={"message": "  "}).status_code, 422)
        self.assistant.reply.assert_not_awaited()
