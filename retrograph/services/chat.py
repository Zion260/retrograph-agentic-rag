"""High-level chat orchestration, persistence and SSE stream."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from ..agent.graph import AgentEngine, STAGE_LABELS
from ..config import Settings, get_settings
from ..database import now_local
from ..rag.chunker import KnowledgeBase
from ..rag.retriever import HybridRetriever
from . import commerce, sessions as session_service


@dataclass
class ChatResult:
    session_id: str
    message_id: str
    answer: str
    route: str
    route_label: str
    intents: list[str]
    citations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    suggestions: list[str]
    handoff: bool
    handoff_ticket: str
    mode: str
    confidence: float
    latency_ms: int
    tool_calls: int
    guard_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "message_id": self.message_id,
            "answer": self.answer,
            "route": self.route,
            "route_label": self.route_label,
            "intents": self.intents,
            "citations": self.citations,
            "trace": self.trace,
            "suggestions": self.suggestions,
            "handoff": self.handoff,
            "handoff_ticket": self.handoff_ticket,
            "mode": self.mode,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "tool_calls": self.tool_calls,
            "guard_warnings": self.guard_warnings,
        }


class ChatService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.kb = KnowledgeBase.load(self.settings.knowledge_path)
        self.retriever = HybridRetriever(self.kb)
        self.engine = AgentEngine(self.retriever)
        self.started_at = now_local()

    # --------------------------------------------------------------- helpers
    def _history(self, session_id: str) -> list[dict[str, str]]:
        messages = session_service.get_messages(
            session_id, limit=self.settings.session_history_limit
        )
        return [
            {"role": message["role"], "content": message["content"]}
            for message in messages
            if message["role"] in {"user", "assistant"}
        ]

    def _update_facts(
        self,
        session: dict[str, Any],
        *,
        query: str,
        result: ChatResult,
        entities: dict[str, Any],
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        facts = dict(session.get("facts") or {})
        facts["turn_count"] = int(facts.get("turn_count", 0)) + 1
        facts["last_query"] = query[:200]
        facts["last_intents"] = result.intents

        if entities.get("order_id"):
            facts["last_order_id"] = entities["order_id"]
        if entities.get("sku"):
            facts["last_sku"] = entities["sku"]
            facts["last_product_name"] = entities.get("product_name")
        if result.handoff_ticket:
            facts["last_ticket_id"] = result.handoff_ticket

        for item in results:
            if item.get("tool") == "get_order" and item.get("ok"):
                data = item.get("data") or {}
                if data.get("order"):
                    facts["last_order_id"] = data["order"]["order_id"]
                    items = data["order"].get("items") or []
                    if items:
                        facts["last_sku"] = items[0].get("sku")
                        facts["last_product_name"] = items[0].get("name")
                elif data.get("orders"):
                    facts["last_order_list"] = [
                        order["order_id"] for order in data["orders"][:5]
                    ]
            if item.get("tool") == "check_return_eligibility" and item.get("ok"):
                data = item.get("data") or {}
                if data.get("order_id"):
                    facts["last_order_id"] = data["order_id"]
            if item.get("tool") == "check_inventory" and item.get("ok"):
                data = item.get("data") or {}
                if data.get("sku"):
                    facts["last_sku"] = data["sku"]
                    facts["last_product_name"] = data.get("name")
            if item.get("tool") == "search_products" and item.get("ok"):
                products = (item.get("data") or {}).get("products") or []
                if len(products) == 1:
                    facts["last_sku"] = products[0].get("sku")
                    facts["last_product_name"] = products[0].get("name")

        return facts

    def _title_for(self, session: dict[str, Any], query: str) -> str:
        if session.get("title") and session["title"] != "新的对话":
            return session["title"]
        title = re.sub(r"\s+", " ", query).strip()
        return (title[:22] + "…") if len(title) > 22 else title or "新的对话"

    def _summary_for(self, query: str, result: ChatResult) -> str:
        intents = "、".join(result.intents) or "咨询"
        return f"用户咨询：{query[:80]}｜意图：{intents}｜路由：{result.route_label}"[:240]

    # ---------------------------------------------------------------- public
    def bootstrap(self, customer_id: str) -> dict[str, Any]:
        customer = commerce.get_customer(customer_id) or commerce.get_customer(
            self.settings.demo_customer_id
        )
        customer_id = (customer or {}).get("id", customer_id)
        return {
            "app": {
                "name": "澄屿严选",
                "assistant": "小屿",
                "tagline": "AI 售后顾问",
                "mode": self.settings.mode,
                "mode_label": self.settings.mode_label,
                "llm_enabled": self.settings.llm_enabled,
                "model": self.settings.llm_model if self.settings.llm_enabled else "",
            },
            "customer": customer,
            "orders": commerce.list_orders(customer_id, limit=5),
            "sessions": session_service.list_sessions(customer_id, limit=12),
            "suggestions": [
                "我的耳机到哪了？",
                "昨天签收的手表还能退吗？",
                "预算 1000 元，推荐一款通勤耳机",
                "电子发票怎么开？",
            ],
            "capabilities": [
                {"icon": "truck", "title": "订单物流", "desc": "实时轨迹与派送异常"},
                {"icon": "return", "title": "退换货", "desc": "资格判断与退款时效"},
                {"icon": "sparkles", "title": "商品选购", "desc": "参数对比与库存价格"},
                {"icon": "headset", "title": "人工兜底", "desc": "投诉升级与工单转接"},
            ],
            "rag": self.retriever.stats(),
            "service_hours": "09:00–22:00",
        }

    def get_session_payload(self, session_id: str, customer_id: str) -> dict[str, Any] | None:
        session = session_service.get_session(session_id)
        if not session or session["customer_id"] != customer_id:
            return None
        return {
            **session,
            "messages": session_service.get_messages(session_id),
        }

    async def chat(
        self,
        message: str,
        *,
        session_id: str | None,
        customer_id: str,
    ) -> ChatResult:
        started = time.perf_counter()
        session = session_service.get_or_create_session(session_id, customer_id)
        session_id = session["id"]
        history = self._history(session_id)
        customer = commerce.get_customer(customer_id)
        session_service.save_message(session_id, "user", message)

        state = await self.engine.ainvoke(
            query=message,
            session_id=session_id,
            customer_id=customer_id,
            customer=customer,
            history=history,
            facts=session.get("facts") or {},
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        answer = state.get("answer", "")
        route = state.get("route", "clarify")
        citations = state.get("citations") or []
        trace = state.get("trace") or []
        results = state.get("results") or []
        suggestions = state.get("suggestions") or []
        message_id = session_service.save_message(
            session_id,
            "assistant",
            answer,
            meta={
                "route": route,
                "route_label": state.get("route_label"),
                "citations": citations,
                "trace": trace,
                "suggestions": suggestions,
                "handoff": state.get("handoff", False),
                "handoff_ticket": state.get("handoff_ticket", ""),
                "mode": state.get("mode", "demo"),
            },
        )["message_id"]

        result = ChatResult(
            session_id=session_id,
            message_id=message_id,
            answer=answer,
            route=route,
            route_label=state.get("route_label", ""),
            intents=state.get("intents") or [],
            citations=citations,
            trace=trace,
            suggestions=suggestions,
            handoff=bool(state.get("handoff")),
            handoff_ticket=state.get("handoff_ticket", ""),
            mode=state.get("mode", "demo"),
            confidence=float(state.get("confidence") or 0),
            latency_ms=latency_ms,
            tool_calls=len([item for item in results if item.get("tool") != "kb_search"]),
            guard_warnings=state.get("guard_warnings") or [],
        )
        facts = self._update_facts(
            session,
            query=message,
            result=result,
            entities=state.get("entities") or {},
            results=results,
        )
        session_service.update_session(
            session_id,
            title=self._title_for(session, message),
            summary=self._summary_for(message, result),
            facts=facts,
        )
        return result

    async def stream_chat(
        self,
        message: str,
        *,
        session_id: str | None,
        customer_id: str,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield ``(event, payload)`` for Server-Sent Events."""
        started = time.perf_counter()
        session = session_service.get_or_create_session(session_id, customer_id)
        session_id = session["id"]
        history = self._history(session_id)
        customer = commerce.get_customer(customer_id)
        user_message = session_service.save_message(session_id, "user", message)

        yield "session", {
            "session_id": session_id,
            "user_message_id": user_message["message_id"],
            "title": self._title_for(session, message),
            "mode": self.settings.mode,
        }

        merged: dict[str, Any] = {
            "trace": [],
            "citations": [],
            "results": [],
            "suggestions": [],
        }
        seen_events: set[str] = set()
        try:
            async for node, delta in self.engine.astream(
                query=message,
                session_id=session_id,
                customer_id=customer_id,
                customer=customer,
                history=history,
                facts=session.get("facts") or {},
            ):
                merged.update(delta)
                trace = delta.get("trace") or []
                event = trace[-1] if trace else {}
                new_events = [
                    item for item in trace if item.get("id") and item["id"] not in seen_events
                ]
                for item in new_events:
                    seen_events.add(item["id"])
                stage_payload = {
                    "stage": node,
                    "label": STAGE_LABELS.get(node, node),
                    "event": event,
                    "events": new_events,
                    "status": event.get("status", "done"),
                }
                yield "stage", stage_payload
                if node == "act":
                    new_results = delta.get("results") or []
                    for result in new_results[-4:]:
                        yield "tool", {
                            "tool": result.get("tool"),
                            "ok": result.get("ok"),
                            "summary": result.get("summary"),
                            "citation_count": len(result.get("citations") or []),
                        }
                if node == "reflect":
                    yield "reflection", {
                        "complete": delta.get("reflection_complete"),
                        "note": delta.get("reflection"),
                    }
        except Exception as exc:
            yield "error", {
                "message": "生成回答时出现问题，请稍后重试或转人工。",
                "detail": f"{exc.__class__.__name__}: {exc}",
            }
            return

        answer = merged.get("answer", "")
        citations = merged.get("citations") or []
        trace = merged.get("trace") or []
        suggestions = merged.get("suggestions") or []
        route = merged.get("route", "clarify")
        route_label = merged.get("route_label", "")
        handoff = bool(merged.get("handoff"))
        ticket = merged.get("handoff_ticket", "")
        mode = merged.get("mode", self.settings.mode)

        # Emit a final citations event before token streaming, so the client can
        # render source cards while the answer is being typed.
        yield "citations", {"citations": citations, "trace": trace}

        for chunk in _chunks(answer):
            yield "token", {"text": chunk}
            await asyncio.sleep(0.006)

        latency_ms = int((time.perf_counter() - started) * 1000)
        assistant_message = session_service.save_message(
            session_id,
            "assistant",
            answer,
            meta={
                "route": route,
                "route_label": route_label,
                "citations": citations,
                "trace": trace,
                "suggestions": suggestions,
                "handoff": handoff,
                "handoff_ticket": ticket,
                "mode": mode,
            },
        )

        result = ChatResult(
            session_id=session_id,
            message_id=assistant_message["message_id"],
            answer=answer,
            route=route,
            route_label=route_label,
            intents=merged.get("intents") or [],
            citations=citations,
            trace=trace,
            suggestions=suggestions,
            handoff=handoff,
            handoff_ticket=ticket,
            mode=mode,
            confidence=float(merged.get("confidence") or 0),
            latency_ms=latency_ms,
            tool_calls=len(
                [item for item in (merged.get("results") or []) if item.get("tool") != "kb_search"]
            ),
            guard_warnings=merged.get("guard_warnings") or [],
        )
        facts = self._update_facts(
            session,
            query=message,
            result=result,
            entities=merged.get("entities") or {},
            results=merged.get("results") or [],
        )
        session_service.update_session(
            session_id,
            title=self._title_for(session, message),
            summary=self._summary_for(message, result),
            facts=facts,
        )

        yield "done", result.to_dict()


def _chunks(text: str, size: int = 14) -> list[str]:
    """Split on punctuation-ish boundaries so the typewriter effect looks natural."""
    if not text:
        return [""]
    pieces = re.findall(r"[^\n]{1,%d}|\n" % size, text)
    return pieces or [text]
