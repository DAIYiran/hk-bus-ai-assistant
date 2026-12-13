"""Run bus queries locally or through an OpenAI-compatible chat model."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from math import ceil
from typing import List, Literal, Optional, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field
from zhconv import convert

from app.config import Settings, get_settings
from app.models import ChatResponse, Direction, EtaQueryResult, Operator, RouteStopDetail, RouteSummary, StopInfo
from app.providers.registry import BusRegistry, RegistryResult, distance_m

from .normalize import _name_score, extract_query_hints, normalize_text, rank_stops, score_stop_match

_MAX_TOOL_ROUNDS = 3
_TIMEOUT = 15.0
_JOINT_ROUTE_LABEL = "联营路线（九巴 KMB + 城巴 CTB）"
_NO_ARRIVALS = "目前暂无即将到站班次（可能已过尾班车或未到服务时段）"
_LOCATION_REQUIRED = "请先点击「定位附近車站」，或选择尖沙咀、旺角、中环等香港示例位置。"
_NO_NEARBY_STOPS = "这个位置附近没有找到香港巴士站，你可能不在香港境内。"
_ResultData = TypeVar("_ResultData")


class AssistantReply(BaseModel):
    answer: str
    mode: Literal["llm", "local"]
    routes: List[RouteSummary] = Field(default_factory=list)
    route_stops: List[RouteStopDetail] = Field(default_factory=list)
    eta_results: List[EtaQueryResult] = Field(default_factory=list)
    matched_stops: List[StopInfo] = Field(default_factory=list)
    stop_etas: List[dict] = Field(default_factory=list)
    is_joint_route: bool = False
    warnings: List[str] = Field(default_factory=list)

    def to_chat_response(self) -> ChatResponse:
        return ChatResponse(answer=self.answer, eta_results=self.eta_results)

    def collect(self, result: RegistryResult[_ResultData]) -> _ResultData:
        for operator, warning in result.warnings.items():
            message = f"{operator.value}：{warning}"
            if message not in self.warnings:
                self.warnings.append(message)
        return result.data

    def merge(self, other: AssistantReply) -> None:
        for field in ("routes", "route_stops", "eta_results", "matched_stops", "stop_etas", "warnings"):
            items = getattr(self, field)
            for item in getattr(other, field):
                if item not in items:
                    items.append(item)
        self.is_joint_route |= other.is_joint_route


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    operator: Optional[Operator] = None


class _RouteArguments(_Arguments):
    route_no: str = Field(pattern=r"^[A-Za-z]?[0-9]{1,3}[A-Za-z]?$")
    direction_hint: Optional[str] = Field(default=None, min_length=1)
    direction: Optional[Direction] = None
    service_type: Optional[str] = Field(default=None, min_length=1)


class _RouteEtaArguments(_RouteArguments):
    stop_query: str = Field(min_length=1)


class _StopArguments(_Arguments):
    stop_query: str = Field(min_length=1)


class _NearbyArguments(_Arguments):
    route_no: Optional[str] = Field(default=None, pattern=r"^[A-Za-z]?[0-9]{1,3}[A-Za-z]?$")
    direction_hint: Optional[str] = Field(default=None, min_length=1)


_TOOL_SPECS = {
    "find_routes": (_RouteArguments, "Find a Hong Kong bus route and its directions and variants by route number."),
    "get_route_stops": (_RouteArguments, "List ordered stops for the matching route directions and variants."),
    "get_route_stop_eta": (_RouteEtaArguments, "Get arrivals for a numbered route at a named stop."),
    "search_stops_and_eta": (_StopArguments, "Find named stops and get arrivals for routes serving them."),
}
_TOOLS = [
    {"type": "function", "function": {"name": name, "description": description,
                                     "parameters": arguments.model_json_schema()}}
    for name, (arguments, description) in _TOOL_SPECS.items()
]
_NEARBY_TOOL = {"type": "function", "function": {
    "name": "get_nearby_arrivals",
    "description": "Get nearby stops and arrivals using the current location, optionally for a numbered route.",
    "parameters": _NearbyArguments.model_json_schema(),
}}


class BusAssistant:
    def __init__(
        self,
        registry: BusRegistry,
        settings: Settings | None = None,
        llm_client: httpx.AsyncClient | None = None,
    ):
        self.registry = registry
        self.settings = settings if settings is not None else get_settings()
        self.llm_client = llm_client

    async def reply(
        self, message: str, latitude: float | None = None, longitude: float | None = None,
    ) -> AssistantReply:
        location = (latitude, longitude) if latitude is not None and longitude is not None else None
        nearby = extract_query_hints(message).intent == "nearby"
        if nearby and location is None:
            return await self._local_reply(message)
        if (self.settings.llm_api_key or "").strip():
            try:
                if self.llm_client is not None:
                    return await self._llm_reply(message, self.llm_client, location, nearby)
                async with httpx.AsyncClient() as client:
                    return await self._llm_reply(message, client, location, nearby)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError):
                reply = await self._local_reply(message, location)
                reply.warnings.append("AI 服务暂不可用，已使用本地查询。")
                return reply
        return await self._local_reply(message, location)

    async def _find_routes(self, args: _RouteArguments, reply: AssistantReply) -> None:
        result = await self.registry.find_routes(args.route_no)
        routes = reply.collect(result)
        reply.is_joint_route = len({route.operator for route in routes}) > 1
        selected = [
            route for route in routes
            if (args.operator is None or route.operator == args.operator)
            and (args.direction is None or route.direction == args.direction)
            and (args.service_type is None or route.service_type == args.service_type)
        ]
        if args.direction_hint:
            scores = [
                max(_name_score(args.direction_hint, name) for name in
                    (route.destination_tc, route.destination_sc, route.destination_en))
                for route in selected
            ]
            best = max(scores, default=0)
            selected = [
                route for route, score in zip(selected, scores)
                if score >= 0.60 and score >= best - 0.04
            ]
        reply.routes = sorted(selected, key=lambda route: route.service_type not in {None, "1"})

    async def _route_stops(self, reply: AssistantReply) -> None:
        results = await asyncio.gather(*(self.registry.get_route_stops(route) for route in reply.routes))
        for result in results:
            reply.route_stops.extend(reply.collect(result))

    async def _route_eta(self, query: str, reply: AssistantReply) -> None:
        stops = {(item.stop.operator, item.stop.stop_id): item.stop for item in reply.route_stops }
        ranked = rank_stops(query, stops.values())
        if not ranked:
            return
        best = score_stop_match(query, ranked[0])
        reply.matched_stops = [stop for stop in ranked if score_stop_match(query, stop) >= best - 0.06]
        await self._matched_route_etas(reply)

    async def _matched_route_etas(self, reply: AssistantReply) -> None:
        keys = {(stop.operator, stop.stop_id) for stop in reply.matched_stops}
        results = await asyncio.gather(*(
            self.registry.get_eta(item) for item in reply.route_stops
            if (item.stop.operator, item.stop.stop_id) in keys
        ))
        for result in results:
            eta = reply.collect(result)
            if eta is not None:
                reply.eta_results.append(eta)

    async def _stop_eta(self, args: _StopArguments, reply: AssistantReply) -> None:
        query = args.stop_query
        normalized = normalize_text(query)
        candidates = {}

        async def search(terms):
            results = await asyncio.gather(*(
                self.registry.search_stops(term, args.operator)
                for term in dict.fromkeys(term for term in terms if term)
            ))
            for result in results:
                for stop in reply.collect(result):
                    candidates[(stop.operator, stop.stop_id)] = stop

        traditional = convert(normalized, "zh-hk")
        await search([query, normalized, traditional, traditional.replace("尖沙咀", "尖沙嘴"),
                      *re.findall(r"[a-z0-9]{2,}", normalized)[:8]])
        ranked = rank_stops(query, candidates.values())
        if not ranked or score_stop_match(query, ranked[0]) < 0.84:
            # Provider searches are substring filters. Broaden their candidate set
            # when a typo prevents the full query from reaching the ranker.
            chinese = re.findall(r"[\u3400-\u9fff]", traditional)
            words = re.findall(r"[a-z]{3,}", normalized)
            await search([*chinese[:8], *(word[:2] for word in words[:4]),
                          *(word[-2:] for word in words[:4])])
            ranked = rank_stops(query, candidates.values())

        if not ranked:
            return
        best = score_stop_match(query, ranked[0])
        reply.matched_stops = [stop for stop in ranked if score_stop_match(query, stop) >= best - 0.10]
        await self._matched_stop_etas(reply)

    async def _matched_stop_etas(self, reply: AssistantReply) -> None:
        results = await asyncio.gather(*(
            self.registry.get_stop_etas(stop.stop_id, stop.operator) for stop in reply.matched_stops
        ))
        for stop, result in zip(reply.matched_stops, results):
            for row in reply.collect(result).get(stop.operator, []):
                reply.stop_etas.append({
                    **row, "operator": stop.operator.value, "stop_id": stop.stop_id,
                    "stop_name": stop.name_tc or stop.name_en,
                })

    async def _nearby(
        self, args: _NearbyArguments, location: tuple[float, float] | None, reply: AssistantReply,
    ) -> None:
        if location is None:
            reply.answer = _LOCATION_REQUIRED
            return
        lat, lng = location
        if args.route_no:
            await self._find_routes(_RouteArguments(
                route_no=args.route_no, operator=args.operator, direction_hint=args.direction_hint,
            ), reply)
            if not reply.routes:
                reply.answer = f"未找到符合条件的 {args.route_no} 路线。"
                return
            await self._route_stops(reply)
            if not reply.route_stops:
                reply.answer = f"暂时无法取得 {args.route_no} 的沿途站资料。"
                return
            closest = min(reply.route_stops, key=lambda item: distance_m(lat, lng, item.stop))
            stop = closest.stop
            distance = round(distance_m(lat, lng, stop))
            reply.matched_stops = [stop]
            await self._matched_route_etas(reply)
            name = stop.name_tc or stop.name_en
            reply.answer = (f"{args.route_no} 离你最近的站是 {name}（{distance} 米）。\n"
                            + self._route_eta_answer(args.route_no, name, reply))
            return

        stops = reply.collect(await self.registry.nearby_stops(lat, lng, operator=args.operator))
        if not stops:
            reply.answer = "暂时无法确认附近有哪些巴士站。" if reply.warnings else _NO_NEARBY_STOPS
            return
        reply.matched_stops = [item["stop"] for item in stops]
        distances = {(item["stop"].operator.value, item["stop"].stop_id): item["distance_m"] for item in stops}
        await self._matched_stop_etas(reply)
        for row in reply.stop_etas:
            row["distance_m"] = distances[row["operator"], row["stop_id"]]
        names = "、".join(
            f"{stop.name_tc or stop.name_en}（{distances[stop.operator.value, stop.stop_id]} 米）"
            for stop in reply.matched_stops
        )
        reply.answer = f"附近车站：{names}\n" + self._stop_answer("附近", reply)

    async def _local_reply(
        self, message: str, location: tuple[float, float] | None = None,
    ) -> AssistantReply:
        hints = extract_query_hints(message)
        reply = AssistantReply(answer="", mode="local")
        if hints.intent == "nearby":
            await self._nearby(_NearbyArguments(
                operator=hints.operator, route_no=hints.route_no, direction_hint=hints.direction_hint,
            ), location, reply)
        elif hints.intent == "help":
            reply.answer = "可以查路线、沿途站和到站时间。试试「A21 往机场」或「尖沙咀码头下一班车」。"
        elif hints.route_no:
            args = _RouteArguments(route_no=hints.route_no, operator=hints.operator,
                                   direction_hint=hints.direction_hint)
            await self._find_routes(args, reply)
            if not reply.routes:
                direction = f"往{hints.direction_hint}的" if hints.direction_hint else ""
                reply.answer = f"未找到{direction}{hints.route_no}路线。"
            elif hints.intent == "route_eta" and hints.stop_query:
                await self._route_stops(reply)
                await self._route_eta(hints.stop_query, reply)
                reply.answer = self._route_eta_answer(hints.route_no, hints.stop_query, reply)
            else:
                if hints.intent == "route_info":
                    await self._route_stops(reply)
                reply.answer = self._route_answer(reply)
                if hints.intent == "route_eta":
                    reply.answer += "\n请告诉我你想在哪个站上车。"
        elif hints.stop_query:
            await self._stop_eta(_StopArguments(
                stop_query=hints.stop_query, operator=hints.operator,
            ), reply)
            reply.answer = self._stop_answer(hints.stop_query, reply)
        if reply.is_joint_route and reply.routes:
            reply.answer = f"{_JOINT_ROUTE_LABEL}\n{reply.answer}"
        if reply.warnings:
            reply.answer += "\n部分巴士资料暂时无法取得，请稍后再试。"
        return reply

    @staticmethod
    def _route_answer(reply: AssistantReply) -> str:
        lines = []
        for route in reply.routes:
            stops = sorted((item for item in reply.route_stops if item.route == route),
                           key=lambda item: item.sequence)
            line = (f"{route.operator.value} {route.route}："
                    f"{route.origin_tc or route.origin_en} → {route.destination_tc or route.destination_en}")
            if stops:
                preview = "、".join(item.stop.name_tc or item.stop.name_en for item in stops[:5])
                line += f"（共 {len(stops)} 站，前几站：{preview}）"
            lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _route_eta_answer(route_no: str, query: str, reply: AssistantReply) -> str:
        if not reply.matched_stops:
            if not reply.route_stops and reply.warnings:
                return f"暂时无法取得 {route_no} 的沿途站资料。"
            return f"在 {route_no} 的沿途站中未找到「{query}」。"
        if not reply.eta_results and reply.warnings:
            return f"找到 {route_no} 的相关站点，但暂时无法取得到站资料。"

        lines = []
        now = datetime.now(timezone.utc)
        for result in reply.eta_results:
            route, stop = result.route_stop.route, result.route_stop.stop
            arrivals = []
            for entry in result.entries:
                minutes = entry.remaining_minutes(now)
                remark = entry.remark_tc or entry.remark_sc or entry.remark_en
                if minutes is not None:
                    arrivals.append(f"{minutes} 分钟" + (f"（{remark}）" if remark else ""))
                elif remark and remark not in arrivals:
                    arrivals.append(remark)
            status = "、".join(arrivals) or _NO_ARRIVALS
            lines.append(
                f"{route.operator.value} {route.route} 往 {route.destination_tc or route.destination_en}，"
                f"{stop.name_tc or stop.name_en}：{status}。"
            )
        return "\n".join(lines) or f"{route_no} {_NO_ARRIVALS}。"

    @staticmethod
    def _stop_answer(query: str, reply: AssistantReply) -> str:
        if not reply.matched_stops:
            return f"未找到与「{query}」相符的站点，可以试试完整站名。"
        now = datetime.now(timezone.utc)
        arrivals = []
        remarks = []
        for row in reply.stop_etas:
            route = row.get("route")
            label = f"{row['stop_name']} · {row['operator']}"
            if route:
                label += f" {route}"
            destination = row.get("dest_tc") or row.get("dest_sc") or row.get("dest_en")
            if destination:
                label += f" 往 {destination}"
            remark = row.get("rmk_tc") or row.get("rmk_sc") or row.get("rmk_en")
            raw_eta = row.get("eta")
            try:
                eta = datetime.fromisoformat(raw_eta.replace("Z", "+00:00")) if isinstance(raw_eta, str) else None
            except ValueError:
                eta = None
            if eta is not None and eta.utcoffset() is not None:
                seconds = (eta - now).total_seconds()
                status = f"{max(0, ceil(seconds / 60))} 分钟"
                arrivals.append((eta, f"{label}：{status}" + (f"（{remark}）" if remark else "")))
            elif remark:
                remarks.append(f"{label}：{remark}")
        if arrivals or remarks:
            lines = [line for _, line in sorted(arrivals)][:8]
            lines.extend(list(dict.fromkeys(remarks))[:8 - len(lines)])
            return "\n".join(lines)
        names = "、".join(dict.fromkeys(stop.name_tc or stop.name_en for stop in reply.matched_stops))
        if reply.warnings:
            return f"{names} 暂时无法确认到站班次。"
        return f"{names} {_NO_ARRIVALS}。"

    async def _run_tool(
        self, name: str, arguments: str, location: tuple[float, float] | None = None,
    ) -> AssistantReply:
        reply = AssistantReply(answer="", mode="llm")
        if name == "get_nearby_arrivals":
            await self._nearby(_NearbyArguments.model_validate_json(arguments), location, reply)
            return reply
        if name not in _TOOL_SPECS:
            raise ValueError("Unknown bus tool")
        args = _TOOL_SPECS[name][0].model_validate_json(arguments)
        if isinstance(args, _StopArguments):
            await self._stop_eta(args, reply)
        else:
            await self._find_routes(args, reply)
            if name != "find_routes":
                await self._route_stops(reply)
            if isinstance(args, _RouteEtaArguments):
                await self._route_eta(args.stop_query, reply)
        return reply

    async def _llm_reply(
        self, message: str, client: httpx.AsyncClient,
        location: tuple[float, float] | None = None, nearby: bool = False,
    ) -> AssistantReply:
        base = (self.settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        messages = [
            {"role": "system", "content": (
                "你是香港巴士助手。查询路线、站点和到站班次时调用工具，按工具结果用中文简洁回答。"
                "有路线号且问某站何时到，用 get_route_stop_eta；只问站点班次用 search_stops_and_eta。"
                "用户指定目的地时，将其填入 direction_hint。"
                "用户查询某条路线的到站时间却未提供上车站时，请询问站名。说明联营、没有预计班次和数据源警告，勿编造时刻。"
                "问当前位置附近的车站、班次或某路线最近的站时，使用 get_nearby_arrivals。"
                "保留该工具提供的站名、距离和到站信息。"
                + ("当前已授权定位。" if location is not None else f"当前无定位。{_LOCATION_REQUIRED}")
            )},
            {"role": "user", "content": message},
        ]
        reply = AssistantReply(answer="", mode="llm")
        used_nearby = False
        tools = [*_TOOLS, _NEARBY_TOOL] if location is not None else _TOOLS
        for round_no in range(_MAX_TOOL_ROUNDS + 1):
            response = await client.post(
                url, headers={"Authorization": f"Bearer {self.settings.llm_api_key.strip()}"},
                json={"model": self.settings.llm_model or "gpt-4o-mini", "messages": messages,
                      "tools": tools, "tool_choice": "none" if round_no == _MAX_TOOL_ROUNDS else "auto"},
                timeout=_TIMEOUT,
            )
            response.raise_for_status()
            try:
                choice = response.json()["choices"][0]
                assistant = _Completion.model_validate(choice["message"])
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError("Invalid chat completion") from exc
            if not assistant.tool_calls:
                if nearby and not used_nearby:
                    return await self._local_reply(message, location)
                if not assistant.content or not assistant.content.strip() or choice.get("finish_reason") in {
                    "length", "content_filter", "tool_calls",
                }:
                    raise ValueError("Incomplete assistant answer")
                reply.answer = assistant.content.strip()
                if reply.is_joint_route and reply.routes and not reply.answer.startswith(_JOINT_ROUTE_LABEL):
                    reply.answer = f"{_JOINT_ROUTE_LABEL}\n{reply.answer}"
                return reply
            if round_no == _MAX_TOOL_ROUNDS:
                break
            ids = {call.id for call in assistant.tool_calls}
            if len(ids) != len(assistant.tool_calls):
                raise ValueError("Duplicate tool call ID")
            messages.append(assistant.model_dump(exclude_none=True))
            for call in assistant.tool_calls:
                result = await self._run_tool(call.function.name, call.function.arguments, location)
                used_nearby |= call.function.name == "get_nearby_arrivals"
                reply.merge(result)
                messages.append({
                    "role": "tool", "tool_call_id": call.id,
                    "content": json.dumps(result.model_dump(mode="json", exclude={"mode"} if result.answer
                                                                else {"answer", "mode"}),
                                          ensure_ascii=False),
                })
        raise ValueError("Tool round limit exceeded")


class _FunctionCall(BaseModel):
    name: str
    arguments: str


class _ToolCall(BaseModel):
    id: str = Field(min_length=1)
    type: Literal["function"]
    function: _FunctionCall


class _Completion(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[List[_ToolCall]] = None
