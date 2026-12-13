from __future__ import annotations

import os
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    Direction,
    EtaEntry,
    EtaQueryResult,
    Operator,
    RouteSummary,
)


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_settings(), Settings(None, None, None, 300))

    def test_environment_overrides(self):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": " test-key ",
                "LLM_BASE_URL": "https://example.com/v1",
                "LLM_MODEL": "test-model",
                "CACHE_TTL_SECONDS": "0",
            },
            clear=True,
        ):
            self.assertEqual(
                get_settings(),
                Settings("test-key", "https://example.com/v1", "test-model", 0),
            )

    def test_invalid_cache_ttl(self):
        for value in ("-1", "abc"):
            with self.subTest(value=value):
                with patch.dict(os.environ, {"CACHE_TTL_SECONDS": value}, clear=True):
                    with self.assertRaisesRegex(ValueError, "CACHE_TTL_SECONDS"):
                        get_settings()


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.route = {
            "operator": "KMB",
            "route": "1",
            "direction": "O",
            "service_type": "1",
            "origin_tc": "竹園邨",
            "origin_en": "Chuk Yuen Estate",
            "destination_tc": "尖沙咀碼頭",
            "destination_en": "Star Ferry",
        }
        self.stop = {
            "operator": "KMB",
            "stop_id": "example-stop",
            "name_tc": "竹園邨",
            "name_en": "Chuk Yuen Estate",
            "latitude": "22.34",
            "longitude": "114.19",
        }

    def test_direction_normalization(self):
        for raw, expected in (
            ("O", Direction.OUTBOUND),
            (" outbound ", Direction.OUTBOUND),
            ("i", Direction.INBOUND),
            ("INBOUND", Direction.INBOUND),
        ):
            with self.subTest(raw=raw):
                route = RouteSummary(**dict(self.route, direction=raw))
                self.assertIs(route.direction, expected)
                self.assertEqual(route.model_dump(mode="json")["direction"], expected.value)

    def test_invalid_route_fields(self):
        for field, value in (("operator", "unknown"), ("direction", "north"), ("route", " ")):
            with self.subTest(field=field):
                with self.assertRaises(ValidationError):
                    RouteSummary(**dict(self.route, **{field: value}))

    def test_nested_eta_result(self):
        result = EtaQueryResult.model_validate(
            {
                "route_stop": {"route": self.route, "stop": self.stop, "sequence": 1},
                "entries": [{"eta": "2026-12-13T12:00:00+08:00"}],
            }
        )
        self.assertIs(result.route_stop.route.operator, Operator.KMB)
        self.assertEqual(result.route_stop.stop.latitude, 22.34)
        self.assertEqual(len(result.entries), 1)

    def test_invalid_stop_or_sequence(self):
        for stop, sequence in ((dict(self.stop, latitude=91), 1), (self.stop, 0)):
            with self.subTest(stop=stop, sequence=sequence):
                with self.assertRaises(ValidationError):
                    EtaQueryResult.model_validate(
                        {"route_stop": {"route": self.route, "stop": stop, "sequence": sequence}}
                    )

    def test_chat_models(self):
        self.assertEqual(ChatRequest(message="  1 號巴士  ").message, "1 號巴士")
        with self.assertRaises(ValidationError):
            ChatRequest(message="   ")
        self.assertEqual(ChatResponse(answer="查詢結果").eta_results, [])


class EtaTests(unittest.TestCase):
    def test_remaining_minutes(self):
        now = datetime.fromisoformat("2026-12-13T04:00:00+00:00")
        for eta, expected in (
            ("2026-12-13T12:01:01+08:00", 2),
            ("2026-12-13T12:01:00+08:00", 1),
            ("2026-12-13T12:00:00+08:00", 0),
            ("2026-12-13T11:59:59+08:00", 0),
            (None, None),
        ):
            with self.subTest(eta=eta):
                self.assertEqual(EtaEntry(eta=eta).remaining_minutes(now), expected)
        entry = EtaEntry(eta=datetime.now(now.tzinfo) - timedelta(minutes=1))
        self.assertEqual(entry.remaining_minutes(), 0)

    def test_rejects_naive_timestamps(self):
        with self.assertRaises(ValidationError):
            EtaEntry(eta="2026-12-13T12:00:00")
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            EtaEntry(eta="2026-12-13T12:00:00+08:00").remaining_minutes(
                datetime(2026, 12, 13, 12)
            )
