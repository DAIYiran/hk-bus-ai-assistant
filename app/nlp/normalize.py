"""Normalize bus questions and rank bilingual stop names."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable

from zhconv import convert

from app.models import Operator, StopInfo

_OPERATOR = re.compile(
    r"(?<![a-z])(?:kmb|lwb|ctb)(?![a-z](?![0-9]))|九龙巴士|龙运巴士|九巴|龙运|城巴"
)
_ROUTE = re.compile(r"(?<![a-z0-9])[a-z]?\d{1,3}[a-z]?(?![a-z0-9])")
_DIRECTION = re.compile(r"(?:开往|前往|往|去)\s*|\b(?:towards?|bound for|to)\s+")
_JOINT_ROUTE = re.compile(r"联营(?:路线)?")
_NEARBY = re.compile(r"附近|离我最近|距我最近|离当前位置最近|我这里|我这边|\b(?:nearby|near me|closest to me)\b")
_ETA = re.compile(
    r"还有几分钟|还有多久|有什么车快到|有什么巴士|有什么车|有咩车|哪些车|快到|"
    r"等几耐|几耐|几时|几点|几分钟|多久|到站(?:时间)?|预计到达|到达时间|"
    r"下一班车?|下班车|下一辆车?|尾班车?|末班车?|什么时候|"
    r"\b(?:eta|next bus|last bus|when|arrival(?:s| time)?)\b"
)
_ENGLISH_ETA_PREFIX = re.compile(r"^\s*(?:when|what time)\s+(?:(?:is|does|will)\s+)?")
_HELP = re.compile(
    r"^(?:你好|您好|嗨|帮助|求助|使用帮助|怎么用|如何使用|你能做什么|"
    r"你(?:能|可以)(?:帮我)?(?:查|做)什么|hi|hello|help|how (?:do i use this|does this work))$"
)


def normalize_text(value: str) -> str:
    value = convert(unicodedata.normalize("NFKC", value).casefold(), "zh-hans")
    value = value.replace("尖沙嘴", "尖沙咀")
    return " ".join(re.sub(r"[^\w]+|_", " ", value).split())


def _name_score(query: str, name: str) -> float:
    query, name = normalize_text(query), normalize_text(name)
    if not query or not name:
        return 0.0
    if query == name:
        return 1.0
    if query in name:
        return 0.84 + 0.15 * len(query) / len(name)
    if query.endswith("站") and len(query) > 1 and query[:-1] in name.removesuffix("站"):
        return 0.84
    query_tokens, name_tokens = set(query.split()), set(name.split())
    overlap = len(query_tokens & name_tokens) / len(query_tokens | name_tokens)
    similarity = SequenceMatcher(None, query, name, autojunk=False).ratio()
    if len(query) < 3:
        return 0.0
    return max(0.83 * similarity, 0.72 * overlap + 0.18 * similarity)


def score_stop_match(query: str, stop: StopInfo) -> float:
    return max(_name_score(query, name) for name in (stop.name_tc, stop.name_sc, stop.name_en))


def rank_stops(query: str, stops: Iterable[StopInfo], limit: int = 8) -> list[StopInfo]:
    scored = [(score_stop_match(query, stop), stop) for stop in stops]
    scored.sort(key=lambda item: -item[0])
    return [stop for score, stop in scored if score >= 0.53][:max(0, limit)]


@dataclass(frozen=True)
class QueryHints:
    operator: Operator | None = None
    route_no: str | None = None
    direction_hint: str | None = None
    stop_query: str | None = None
    intent: str = "help"


def _clean_stop(value: str) -> str:
    value = re.sub(
        r"^(?:(?:请问|麻烦|帮我|我想|想|查询|查(?:一下)?|看看|搜索|找|"
        r"在|从|由|于|巴士站(?=\s)|(?:please|show me|find|for|at|from|in|the)\b)\s*)+",
        "", value.strip(),
    )
    return re.sub(r"\s*(?:吗|呢|啊|吧|是多少|是几点)$", "", value).strip()


def extract_query_hints(message: str) -> QueryHints:
    value = normalize_text(message)
    if not value or _HELP.fullmatch(value):
        return QueryHints()
    operator_match = _OPERATOR.search(value)
    operator = None
    if operator_match:
        operator = Operator.CTB if operator_match[0] in {"城巴", "ctb"} else Operator.KMB
        value = _OPERATOR.sub(" ", value)

    joint_requested = bool(_JOINT_ROUTE.search(value))
    value = _JOINT_ROUTE.sub(" ", value).strip()
    route_match = _ROUTE.search(value)
    route_no = route_match[0].upper() if route_match else None
    nearby_requested = bool(_NEARBY.search(value))
    eta_requested = bool(_ETA.search(value) or _ENGLISH_ETA_PREFIX.match(value))
    explicit_info = joint_requested or bool(re.search(r"(?:路线|号线)(?:资料|信息|详情|走向)|途经|经过|有哪[些几]站|站点列表|"
                                   r"沿途站|(?:路线|线路)$|\b(?:route info|route stops|stop list)\b", value))
    direction_hint = None
    if route_match:
        before, after = value[:route_match.start()], value[route_match.end():]
        after = re.sub(r"^\s*(?:号(?:线)?|路(?!线(?:资料|信息|详情|走向))线?|巴士|线)\s*", "", after)
        leading_direction = re.search(r"(?:往|去)\s*(.+?)的\s*$", before)
        if leading_direction:
            direction_hint = _clean_stop(leading_direction[1]) or None
            before = before[:leading_direction.start()]
        direction = _DIRECTION.match(after.lstrip())
        if direction:
            destination = after.lstrip()[direction.end():]
            parts = re.split(r"\s+(?:at|from)\s+|(?:方向|一侧|(?:在|从|于)(?=\S))|"
                             + _ETA.pattern + "|" + _NEARBY.pattern, destination, maxsplit=1)
            direction_hint = _clean_stop(parts[0]) or None
            # Keep the stop introducer and ETA wording outside the destination.
            after = destination[len(parts[0]):]
        value = before + " " + after

    if nearby_requested:
        return QueryHints(operator, route_no, direction_hint, intent="nearby")

    value = _ENGLISH_ETA_PREFIX.sub("", value)
    value = _ETA.sub(" ", value)
    if eta_requested:
        value = re.sub(r"(?<=\s)(?:到|抵达)(?=\S)", "", value)
    value = re.sub(
        r"(?:路线|号线)(?:资料|信息|详情|走向)|途经|经过|有哪[些几]站|站点列表|沿途站|"
        r"(?:到达|到咗|到|抵达|到站|有车|发车|经过|开出)(?=\s|$)|"
        r"(?:路线|线路)$|\b(?:route info|route stops|stop list|route|bus|arrive|coming|is|does|will)\b",
        " ", value,
    )
    value = re.sub(r"^\s*(?:抵达|到)\s*", "", value) if route_no else value
    stop_query = _clean_stop(" ".join(value.split())) or None
    if route_no:
        intent = "route_eta" if eta_requested or (stop_query and not explicit_info) else "route_info"
    else:
        intent = "stop_eta" if stop_query else "help"
    return QueryHints(operator, route_no, direction_hint, stop_query, intent)
