"""Exercise the frontend API against real adapters with offline upstream fixtures."""

import re
import unittest
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.nlp.assistant import BusAssistant
from app.nlp.normalize import extract_query_hints
from app.providers.cache import JsonTTLCache
from app.providers.ctb import CtbProvider
from app.providers.kmb import KmbProvider
from app.providers.registry import BusRegistry


def route(number, origin, destination, bound="O", service="1"):
    return {
        "route": number, "bound": bound, "service_type": service,
        "orig_tc": origin, "orig_en": origin, "dest_tc": destination, "dest_en": destination,
    }


def stop(stop_id, name, english):
    return {"stop": stop_id, "name_tc": name, "name_en": english, "lat": "22.3", "long": "114.2"}


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.kmb_routes = [
            *(route("101", "觀塘", "堅尼地城", service=str(service)) for service in range(2, 8)),
            route("101", "觀塘", "堅尼地城"),
            route("101", "堅尼地城", "觀塘", "I"),
            route("1A", "中秀茂坪", "尖沙咀碼頭"),
        ]
        self.ctb_routes = [
            route("101", "觀塘", "堅尼地城"),
            route("720", "西灣河", "中環"),
            route("A21", "紅磡站", "機場"),
        ]
        self.stops = {
            "PIER": stop("PIER", "尖沙咀碼頭", "Tsim Sha Tsui Pier"),
            "MONG": stop("MONG", "旺角鐵路站", "Mong Kok Station"),
            "CTB-O": stop("CTB-O", "中環", "Central"),
            "CTB-I": stop("CTB-I", "西灣河", "Sai Wan Ho"),
        }
        self.eta = (datetime.now(timezone.utc) + timedelta(minutes=20)).isoformat()
        self.route_arrivals = [{"dir": "O", "eta": self.eta, "eta_seq": 1}]
        self.stop_arrivals = [{"dir": "O", "route": "1A", "eta": self.eta, "dest_tc": "尖沙咀碼頭"}]
        self.failures = {}
        self.requests = Counter()
        upstream = httpx.AsyncClient(transport=httpx.MockTransport(self.upstream))
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        cache = JsonTTLCache(directory.name, ttl=300)
        registry = BusRegistry(KmbProvider(upstream, cache, retry_delay=0), CtbProvider(upstream, cache))
        settings = Settings()
        client = TestClient(create_app(
            registry=registry, assistant=BusAssistant(registry, settings), settings=settings,
        ))
        self.client = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.addCleanup(client.portal.call, upstream.aclose)

    def upstream(self, request):
        path = request.url.path
        self.requests[path] += 1
        failures = self.failures.get(path)
        if failures:
            failure = failures.pop(0)
            if isinstance(failure, type):
                raise failure("simulated connection failure", request=request)
            return httpx.Response(failure)

        prefix, _, resource = path.removeprefix("/v1/transport/").removeprefix(
            "/v2/transport/"
        ).partition("/")
        if prefix == "kmb":
            if resource == "route/":
                data = self.kmb_routes
            elif resource == "stop":
                data = [self.stops["PIER"], self.stops["MONG"]]
            elif resource.startswith("route-stop/"):
                data = [{"seq": 1, "stop": "PIER"}]
            elif resource == "eta/PIER/1A/1":
                data = self.route_arrivals
            elif resource in {"stop-eta/MONG", "stop-eta/PIER"}:
                data = self.stop_arrivals
            else:
                self.fail(f"Unexpected KMB resource {resource}")
        elif prefix == "citybus":
            if resource == "route/CTB":
                data = self.ctb_routes
            elif resource.startswith("route-stop/CTB/"):
                direction = resource.rsplit("/", 1)[-1]
                data = [{"seq": 1, "stop": {"outbound": "CTB-O", "inbound": "CTB-I"}[direction]}]
            elif resource.startswith("stop/"):
                data = self.stops[resource.split("/")[1]]
            elif resource == "eta/CTB/CTB-I/720":
                data = [{"dir": "I", "eta": self.eta, "eta_seq": 1}]
            else:
                self.fail(f"Unexpected Citybus resource {resource}")
        elif resource == "stop-eta/CTB/CTB-I":
            data = [{"dir": "I", "route": "720", "eta": self.eta}]
        else:
            self.fail(f"Unexpected upstream URL {request.url}")
        return httpx.Response(200, json={"data": data})

    def chat(self, message):
        response = self.client.post("/api/chat", json={"message": message})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["mode"], "local")
        return result

    def test_frontend_examples(self):
        source = (Path(__file__).resolve().parents[1] / "static/app.js").read_text(encoding="utf-8")
        match = re.search(r"const examples = \[(.*?)\];", source, re.S)
        self.assertIsNotNone(match)
        examples = re.findall(r'"([^"]+)"', match[1])
        self.assertEqual(len(examples), 5)
        first, citybus, joint, mong_kok, airport = [self.chat(question) for question in examples]
        for result in (first, citybus, joint, mong_kok, airport):
            self.assertEqual(result["warnings"], [])
        eta = first["eta_results"][0]
        self.assertEqual(eta["route_stop"]["stop"]["stop_id"], "PIER")
        self.assertEqual(eta["route_stop"]["route"]["route"], "1A")
        self.assertGreater(eta["entries"][0]["remaining_minutes"], 0)
        self.assertEqual({(r["operator"], r["route"], r["direction"]) for r in citybus["routes"]},
                         {("CTB", "720", "outbound"), ("CTB", "720", "inbound")})
        self.assertTrue(joint["is_joint_route"])
        self.assertTrue(joint["answer"].startswith("联营路线（九巴 KMB + 城巴 CTB）"))
        self.assertEqual({(r["operator"], r["direction"], r["service_type"]) for r in joint["routes"][:4]},
                         {("KMB", "outbound", "1"), ("KMB", "inbound", "1"),
                          ("CTB", "outbound", None), ("CTB", "inbound", None)})
        self.assertEqual([s["stop_id"] for s in mong_kok["matched_stops"]], ["MONG"])
        self.assertGreater(mong_kok["stop_etas"][0]["remaining_minutes"], 0)
        self.assertEqual([(r["route"], r["destination_tc"]) for r in airport["routes"]], [("A21", "機場")])

    def test_colloquial_queries_and_search(self):
        for suffix in ("有什么车快到", "有什么巴士", "有咩車", "哪些车", "快到"):
            with self.subTest(suffix=suffix):
                self.assertEqual(extract_query_hints("旺角站" + suffix).stop_query, "旺角站")
        for query, stop_id in (("旺角站", "MONG"), ("尖沙嘴", "PIER")):
            with self.subTest(query=query):
                response = self.client.get("/api/stops/search", params={"q": query, "operator": "KMB"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual([s["stop_id"] for s in response.json()["matched_stops"]], [stop_id])

    def test_no_arrivals_and_last_bus_remarks(self):
        for remark in (None, "", "尾班車已過", "時段以外"):
            with self.subTest(remark=remark):
                row = {"dir": "O", "eta": None, "rmk_tc": remark}
                self.route_arrivals = [row] if remark is not None else []
                self.stop_arrivals = [{**row, "route": "1A"}] if remark is not None else []
                expected = remark or "目前暂无即将到站班次（可能已过尾班车或未到服务时段）"
                for query in ("1A 到尖沙咀码头还有多久", "旺角站有咩車"):
                    result = self.chat(query)
                    self.assertIn(expected, result["answer"])
                    self.assertEqual(result["warnings"], [])

    def test_transient_errors_recover_within_two_retries(self):
        path = "/v1/transport/kmb/eta/PIER/1A/1"
        for failures in ([httpx.ReadTimeout, httpx.ConnectError], [502, 503], [504]):
            with self.subTest(failures=failures):
                self.failures[path] = list(failures)
                previous = self.requests[path]
                result = self.chat("1A 到尖沙咀码头还有几分钟？")
                self.assertEqual(self.requests[path] - previous, len(failures) + 1)
                self.assertEqual(result["warnings"], [])
                self.assertGreater(result["eta_results"][0]["entries"][0]["remaining_minutes"], 0)

    def test_failed_operator_keeps_other_operator_results(self):
        path = "/v2/transport/citybus/route/CTB"
        self.failures[path] = [503, 503, 503]
        result = self.chat("101 联营路线")
        self.assertEqual(self.requests[path], 3)
        self.assertEqual({r["operator"] for r in result["routes"]}, {"KMB"})
        self.assertFalse(result["is_joint_route"])
        self.assertEqual(len(result["warnings"]), 1)
        self.assertTrue(result["warnings"][0].startswith("CTB："))
        self.assertIn("部分巴士资料暂时无法取得", result["answer"])

    def test_direction_switch_and_eta_endpoints(self):
        response = self.client.get("/api/routes/720", params={"operator": "CTB", "direction": "inbound"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["warnings"], [])
        self.assertEqual([r["direction"] for r in result["routes"]], ["inbound"])
        stop_id = result["route_stops"][0]["stop"]["stop_id"]
        self.assertEqual(stop_id, "CTB-I")
        response = self.client.get("/api/eta", params={
            "route": "720", "operator": "CTB", "direction": "inbound", "stop_id": stop_id,
        })
        self.assertEqual(response.status_code, 200)
        eta = response.json()["eta_results"][0]
        self.assertEqual(eta["route_stop"]["route"]["direction"], "inbound")
        self.assertGreater(eta["entries"][0]["remaining_minutes"], 0)
        response = self.client.get(f"/api/stop-eta/CTB/{stop_id}")
        self.assertEqual(response.status_code, 200)
        row = response.json()["stop_etas"][0]
        self.assertEqual((row["operator"], row["stop_id"], row["route"]), ("CTB", stop_id, "720"))
        self.assertGreater(row["remaining_minutes"], 0)
