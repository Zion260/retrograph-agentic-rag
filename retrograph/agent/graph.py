"""LangGraph agent: analyze -> plan -> act -> reflect -> respond -> guard."""

from __future__ import annotations

import re
import time
from typing import Any, AsyncIterator, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from ..config import get_settings
from ..rag.retriever import HybridRetriever
from ..tools.registry import ToolContext, build_tools
from .llm import generate_answer
from .offline import Answer, compose_answer
from .planner import Reflection, ToolCall, make_plan, reflect
from .router import RouteDecision, analyze

TOOL_LABELS = {
    "kb_search": "混合检索知识库",
    "get_order": "查询订单",
    "get_logistics": "查询物流",
    "search_products": "筛选商品",
    "check_inventory": "查询库存",
    "check_return_eligibility": "判断售后资格",
    "get_invoice": "查询发票",
    "get_member_profile": "查询会员权益",
    "create_service_ticket": "创建人工工单",
}

STAGE_LABELS = {
    "analyze": "理解问题与意图路由",
    "plan": "制定检索与工具计划",
    "act": "执行工具调用",
    "reflect": "校验证据覆盖",
    "respond": "生成有依据的回答",
    "guard": "安全与隐私检查",
}


class AgentState(TypedDict, total=False):
    query: str
    session_id: str
    customer_id: str
    customer: Optional[dict[str, Any]]
    history: list[dict[str, str]]
    facts: dict[str, Any]
    tools: dict[str, Any]

    route: str
    route_label: str
    intents: list[str]
    intent_labels: list[str]
    sub_queries: list[str]
    entities: dict[str, Any]
    confidence: float
    route_reason: str
    decision: RouteDecision

    current_plan: list[ToolCall]
    executed: list[str]
    iterations: int
    results: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    reflection: str
    reflection_complete: bool

    answer: str
    suggestions: list[str]
    handoff: bool
    handoff_ticket: str
    mode: str
    guard_warnings: list[str]
    trace: list[dict[str, Any]]
    error: str


def _event(
    trace: list[dict[str, Any]],
    kind: str,
    title: str,
    detail: str = "",
    *,
    duration_ms: int = 0,
    status: str = "done",
    **meta: Any,
) -> dict[str, Any]:
    return {
        "id": f"evt-{len(trace) + 1}",
        "type": kind,
        "title": title,
        "detail": detail,
        "status": status,
        "duration_ms": max(0, int(duration_ms)),
        **{key: value for key, value in meta.items() if value is not None},
    }


class AgentEngine:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever
        self.settings = get_settings()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ graph
    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("analyze", self._analyze)
        builder.add_node("plan", self._plan)
        builder.add_node("act", self._act)
        builder.add_node("reflect", self._reflect)
        builder.add_node("respond", self._respond)
        builder.add_node("guard", self._guard)

        builder.add_edge(START, "analyze")
        builder.add_edge("analyze", "plan")
        builder.add_conditional_edges(
            "plan", self._after_plan, {"act": "act", "respond": "respond"}
        )
        builder.add_edge("act", "reflect")
        builder.add_conditional_edges(
            "reflect", self._after_reflect, {"act": "act", "respond": "respond"}
        )
        builder.add_edge("respond", "guard")
        builder.add_edge("guard", END)
        return builder.compile()

    def _after_plan(self, state: AgentState) -> str:
        return "act" if state.get("current_plan") else "respond"

    def _after_reflect(self, state: AgentState) -> str:
        if state.get("current_plan") and state.get("iterations", 0) < self.settings.max_supplement_rounds + 1:
            return "act"
        return "respond"

    # ------------------------------------------------------------------ nodes
    def _analyze(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        decision = analyze(
            state["query"],
            facts=state.get("facts") or {},
            history=state.get("history") or [],
        )
        elapsed = (time.perf_counter() - started) * 1000
        detail = " · ".join(decision.intent_labels) or "未识别"
        trace = list(state.get("trace") or [])
        trace.append(
            _event(
                trace,
                "route",
                f"意图路由：{decision.route_label}",
                f"{detail}｜{decision.reason}",
                duration_ms=elapsed,
                route=decision.route,
                route_label=decision.route_label,
                intents=decision.intent_labels,
                confidence=round(decision.confidence, 2),
            )
        )
        return {
            "route": decision.route,
            "route_label": decision.route_label,
            "intents": decision.intents,
            "intent_labels": decision.intent_labels,
            "sub_queries": decision.sub_queries,
            "entities": decision.entities,
            "confidence": decision.confidence,
            "route_reason": decision.reason,
            "decision": decision,
            "executed": [],
            "iterations": 0,
            "results": [],
            "citations": [],
            "trace": trace,
        }

    def _plan(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        decision: RouteDecision = state["decision"]
        calls = make_plan(
            decision,
            facts=state.get("facts") or {},
            executed=state.get("executed") or [],
        )
        elapsed = (time.perf_counter() - started) * 1000
        trace = list(state.get("trace") or [])
        if calls:
            labels = [f"{TOOL_LABELS.get(call.name, call.name)}" for call in calls]
            detail = " → ".join(labels)
        else:
            detail = "无需外部证据，直接生成回答"
        trace.append(
            _event(
                trace,
                "plan",
                "制定执行计划",
                detail,
                duration_ms=elapsed,
                planned=[call.to_dict() for call in calls],
                count=len(calls),
            )
        )
        return {"current_plan": calls, "trace": trace}

    async def _act(self, state: AgentState) -> dict[str, Any]:
        calls: list[ToolCall] = state.get("current_plan") or []
        tools = state.get("tools") or {}
        results = list(state.get("results") or [])
        citations = list(state.get("citations") or [])
        executed = list(state.get("executed") or [])
        trace = list(state.get("trace") or [])
        iterations = int(state.get("iterations") or 0) + 1

        for call in calls:
            signature = (
                f"{call.name}:{call.args.get('order_id', '')}:"
                f"{call.args.get('query', '')}:{call.args.get('product_query', '')}"
            )
            if signature in executed:
                continue
            started = time.perf_counter()
            spec = tools.get(call.name)
            if spec is None:
                result = {
                    "tool": call.name,
                    "args": call.args,
                    "ok": False,
                    "summary": f"工具 {call.name} 不存在",
                    "data": {},
                    "citations": [],
                }
            else:
                try:
                    raw = await spec.ainvoke(call.args)
                    if not isinstance(raw, dict):
                        raw = {"ok": True, "result": raw, "summary": str(raw)[:200]}
                    result_citations = list(raw.get("citations") or [])
                    summary = str(raw.get("summary") or "")
                    data = {
                        key: value
                        for key, value in raw.items()
                        if key not in {"summary", "citations"}
                    }
                    result = {
                        "tool": call.name,
                        "args": call.args,
                        "ok": bool(raw.get("ok", True)),
                        "summary": summary,
                        "data": data,
                        "citations": result_citations,
                    }
                    for citation in result_citations:
                        citation_id = citation.get("id")
                        if citation_id and all(item.get("id") != citation_id for item in citations):
                            citations.append(citation)
                except Exception as exc:  # tool errors must not break the conversation
                    result = {
                        "tool": call.name,
                        "args": call.args,
                        "ok": False,
                        "summary": f"工具执行失败：{exc.__class__.__name__}",
                        "data": {},
                        "citations": [],
                        "error": str(exc),
                    }
            elapsed = (time.perf_counter() - started) * 1000
            results.append(result)
            executed.append(signature)
            kind = "retrieval" if call.name == "kb_search" else "tool"
            trace.append(
                _event(
                    trace,
                    kind,
                    TOOL_LABELS.get(call.name, call.name),
                    result["summary"] or call.reason,
                    duration_ms=elapsed,
                    status="done" if result["ok"] else "error",
                    tool=call.name,
                    args=call.args,
                    result_count=len(result.get("citations") or []),
                    best_score=(
                        max(
                            (citation.get("score", 0) for citation in result.get("citations") or []),
                            default=None,
                        )
                        if result.get("citations")
                        else None
                    ),
                )
            )

        citations.sort(key=lambda item: item.get("score", 0), reverse=True)
        citations = citations[:8]
        for index, citation in enumerate(citations, start=1):
            citation["rank"] = index

        return {
            "results": results,
            "citations": citations,
            "executed": executed,
            "iterations": iterations,
            "current_plan": [],
            "trace": trace,
        }

    def _reflect(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        decision: RouteDecision = state["decision"]
        reflection: Reflection = reflect(
            decision,
            state.get("results") or [],
            round_no=int(state.get("iterations") or 0),
            max_rounds=self.settings.max_supplement_rounds + 1,
        )
        elapsed = (time.perf_counter() - started) * 1000
        trace = list(state.get("trace") or [])
        if reflection.supplement_calls:
            detail = reflection.note + " → " + "、".join(
                TOOL_LABELS.get(call.name, call.name) for call in reflection.supplement_calls
            )
        else:
            detail = reflection.note
        trace.append(
            _event(
                trace,
                "reflection",
                "证据覆盖检查",
                detail,
                duration_ms=elapsed,
                complete=reflection.complete,
                supplement=len(reflection.supplement_calls),
                round=int(state.get("iterations") or 0),
            )
        )
        return {
            "current_plan": reflection.supplement_calls,
            "reflection": reflection.note,
            "reflection_complete": reflection.complete,
            "trace": trace,
        }

    async def _respond(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        decision: RouteDecision = state["decision"]
        results = state.get("results") or []
        citations = state.get("citations") or []
        customer = state.get("customer")
        facts = state.get("facts") or {}
        trace = list(state.get("trace") or [])

        fallback: Answer = compose_answer(
            decision,
            results,
            citations,
            customer=customer,
            facts=facts,
        )
        text = fallback.text
        mode = "demo"
        llm_error = ""
        # Safety-critical and conversational routes stay deterministic even when
        # an LLM is configured.  The model is only allowed to synthesise an
        # answer from tools/retrieval, never to handle a refusal or inject itself
        # into a greeting.
        if self.settings.llm_enabled and decision.route not in {"refuse", "direct", "clarify"}:
            try:
                text = await generate_answer(
                    query=state["query"],
                    decision=decision.to_dict(),
                    results=results,
                    citations=citations,
                    history=state.get("history") or [],
                    customer=customer,
                    facts=facts,
                )
                mode = "llm"
            except Exception as exc:  # graceful degradation
                llm_error = f"{exc.__class__.__name__}: {exc}"
                mode = "demo_fallback"
                text = fallback.text

        handoff = fallback.handoff or any(
            result.get("tool") == "create_service_ticket" and result.get("ok")
            for result in results
        )
        ticket = fallback.handoff_ticket
        if not ticket:
            for result in results:
                if result.get("tool") == "create_service_ticket" and result.get("ok"):
                    ticket = result.get("data", {}).get("ticket_id", "")
                    break

        elapsed = (time.perf_counter() - started) * 1000
        detail = (
            f"{mode} · {len(text)} 字 · {len(citations)} 条证据"
            if mode == "llm"
            else f"离线可复现回答 · {len(text)} 字 · {len(citations)} 条证据"
        )
        if llm_error:
            detail += " · LLM 调用失败，已降级"
        trace.append(
            _event(
                trace,
                "answer",
                "生成最终答复",
                detail,
                duration_ms=elapsed,
                mode=mode,
                citation_count=len(citations),
                llm_error=llm_error or None,
            )
        )
        return {
            "answer": text,
            "suggestions": fallback.suggestions,
            "handoff": handoff,
            "handoff_ticket": ticket,
            "mode": mode,
            "trace": trace,
        }

    def _guard(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        answer = (state.get("answer") or "").strip()
        warnings: list[str] = []
        if not answer:
            answer = "抱歉，我暂时没有生成有效答复。你可以换个说法，或转人工客服继续处理。"
            warnings.append("empty_answer")

        # Mask accidental raw phone numbers; tools already mask their outputs.
        sanitized = re.sub(
            r"(?<!\d)(1[3-9]\d)(\d{4})(\d{4})(?!\d)",
            r"\1****\3",
            answer,
        )
        if sanitized != answer:
            warnings.append("phone_masked")
            answer = sanitized

        allowed_order_ids = set(re.findall(r"ORD\d{8,}", state.get("query", "")))
        for result in state.get("results") or []:
            allowed_order_ids.update(
                re.findall(r"ORD\d{8,}", str(result.get("data", "")))
            )
        mentioned = set(re.findall(r"ORD\d{8,}", answer))
        unknown_orders = mentioned - allowed_order_ids
        if unknown_orders:
            warnings.append("unverified_order_id")

        trace = list(state.get("trace") or [])
        trace.append(
            _event(
                trace,
                "guard",
                "安全检查通过" if not warnings else "安全检查（有提示）",
                "未发现隐私或越权问题" if not warnings else "、".join(warnings),
                duration_ms=(time.perf_counter() - started) * 1000,
                warnings=warnings,
            )
        )
        return {"answer": answer, "guard_warnings": warnings, "trace": trace}

    # ------------------------------------------------------------------- API
    def initial_state(
        self,
        *,
        query: str,
        session_id: str,
        customer_id: str,
        customer: Optional[dict[str, Any]],
        history: list[dict[str, str]],
        facts: dict[str, Any],
    ) -> AgentState:
        tools = build_tools(
            ToolContext(
                customer_id=customer_id,
                session_id=session_id,
                retriever=self.retriever,
            )
        )
        return {
            "query": query,
            "session_id": session_id,
            "customer_id": customer_id,
            "customer": customer,
            "history": history,
            "facts": facts,
            "tools": tools,
            "trace": [],
            "results": [],
            "citations": [],
            "executed": [],
            "iterations": 0,
        }

    async def ainvoke(self, **kwargs: Any) -> AgentState:
        state = self.initial_state(**kwargs)
        return await self.graph.ainvoke(
            state, config={"recursion_limit": 30}
        )

    async def astream(
        self, **kwargs: Any
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield ``(node_name, update)`` as each LangGraph node finishes."""
        state = self.initial_state(**kwargs)
        async for update in self.graph.astream(
            state, config={"recursion_limit": 30}, stream_mode="updates"
        ):
            for node_name, delta in update.items():
                yield node_name, delta
