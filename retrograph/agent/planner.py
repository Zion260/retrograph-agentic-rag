"""Deterministic tool planner + evidence reflection for the LangGraph agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .router import RouteDecision


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "args": self.args, "reason": self.reason}


@dataclass
class Reflection:
    complete: bool
    note: str
    supplement_calls: list[ToolCall] = field(default_factory=list)


CATEGORY_BY_INTENT = {
    "return": "售后服务",
    "refund": "售后服务",
    "exchange": "售后服务",
    "warranty": "售后服务",
    "invoice": "支付开票",
    "payment": "支付开票",
    "shipping": "配送服务",
    "membership": "会员权益",
    "promotion": "促销活动",
    "product_info": "商品指南",
    "cancel": "订单帮助",
    "address_change": "订单帮助",
    "logistics": "订单帮助",
}


def _category_for(decision: RouteDecision) -> str:
    for intent in (
        "return",
        "refund",
        "exchange",
        "warranty",
        "invoice",
        "payment",
        "shipping",
        "membership",
        "promotion",
        "cancel",
        "address_change",
        "logistics",
        "product_info",
    ):
        if intent in decision.intents:
            return CATEGORY_BY_INTENT[intent]
    return ""


def _policy_query(decision: RouteDecision, fallback: str) -> str:
    return decision.sub_queries[0] if decision.sub_queries else fallback


def make_plan(
    decision: RouteDecision,
    facts: dict[str, Any] | None = None,
    executed: list[str] | None = None,
) -> list[ToolCall]:
    facts = facts or {}
    executed = executed or []
    intents = set(decision.intents)
    entities = decision.entities
    order_id = entities.get("order_id") or facts.get("last_order_id") or ""
    product_query = entities.get("product_name") or facts.get("last_product_name") or ""
    sku = entities.get("sku") or facts.get("last_sku") or ""
    category = _category_for(decision)
    calls: list[ToolCall] = []

    if decision.route in {"direct", "clarify", "refuse"}:
        return []

    def add(name: str, args: dict[str, Any], reason: str) -> None:
        if len(calls) >= 8:
            return
        signature = f"{name}:{args.get('order_id', '')}:{args.get('query', '')}:{args.get('product_query', '')}"
        if signature in executed:
            return
        if any(f"{c.name}:{c.args.get('order_id', '')}:{c.args.get('query', '')}:{c.args.get('product_query', '')}" == signature for c in calls):
            return
        calls.append(ToolCall(name=name, args={k: v for k, v in args.items() if v not in (None, "")}, reason=reason))

    # --------------------------------------------------------- handoff first
    if {"human", "complaint"} & intents:
        priority = "high" if "complaint" in intents else "normal"
        subject = "用户投诉升级" if "complaint" in intents else "用户请求转人工"
        add(
            "create_service_ticket",
            {
                "subject": subject,
                "description": decision.sub_queries[0] if decision.sub_queries else "用户请求人工服务",
                "priority": priority,
                "order_id": order_id,
            },
            "用户明确要求人工或投诉，需创建服务工单",
        )
        return calls

    # -------------------------------------------------------------- orders
    if "order_status" in intents:
        if order_id:
            add("get_order", {"order_id": order_id}, "查询订单详情与状态")
        else:
            add("get_order", {}, "用户未提供订单号，先列出最近订单")

    if "logistics" in intents:
        if decision.route == "tool" or order_id or product_query:
            add(
                "get_logistics",
                {"order_id": order_id, "product_query": product_query if not order_id else ""},
                "查询承运商与最新物流轨迹",
            )
            if not order_id and not product_query:
                add("get_order", {}, "定位最近的发货订单")
        else:
            add(
                "kb_search",
                {"query": "物流长时间不更新 催件 延迟 签收", "category": "订单帮助"},
                "检索物流异常处理规则",
            )

    if {"return", "refund", "exchange"} & intents:
        needs_eligibility = bool(order_id or product_query)
        if needs_eligibility:
            add(
                "check_return_eligibility",
                {
                    "order_id": order_id,
                    "product_query": product_query if not order_id else "",
                    "reason": decision.entities.get("return_reason", ""),
                },
                "根据签收时间与原因判断退换货资格",
            )
        elif decision.route == "tool":
            add("get_order", {}, "先列出订单，帮助用户选择要退的商品")
        # Policy grounding is useful for almost every return question.  Use a
        # canonical query instead of the raw sentence so the evidence is the
        # return policy, not a shipping or address-change paragraph.
        add(
            "kb_search",
            {"query": "七天无理由退货 条件 流程 退款到账 质量问题 换货", "category": "售后服务"},
            "检索退货政策与退款时效",
        )

    if "warranty" in intents:
        if order_id or (product_query and decision.route == "tool"):
            add(
                "check_return_eligibility",
                {
                    "order_id": order_id,
                    "product_query": product_query if not order_id else "",
                    "reason": "质量问题",
                },
                "判断是否仍在质量退换期或保修期",
            )
        add(
            "kb_search",
            {"query": "保修期 维修流程 人为损坏 延保", "category": "售后服务"},
            "检索保修与维修政策",
        )
        if product_query:
            add(
                "kb_search",
                {
                    "query": f"{product_query} 保修 质保 期限 售后",
                    "product_id": sku,
                    "category": "商品指南",
                },
                "检索该商品的保修期限",
            )
            add("check_inventory", {"sku": sku}, "补充该商品的保修期限与价格")

    if "invoice" in intents:
        if order_id:
            add("get_invoice", {"order_id": order_id}, "查询发票状态与可开票信息")
        elif decision.route == "tool":
            add("get_order", {}, "定位可开票订单")
        add(
            "kb_search",
            {"query": "电子发票 开票时效 抬头 税号 专票", "category": "支付开票"},
            "检索开票规则",
        )

    if "membership" in intents:
        add("get_member_profile", {}, "查询会员等级、积分与权益")
        if any(word in _policy_query(decision, "") for word in ("规则", "怎么", "如何", "多少", "权益")):
            add(
                "kb_search",
                {"query": "会员等级 积分规则 优惠券 免邮", "category": "会员权益"},
                "检索会员权益细则",
            )

    if "stock" in intents:
        add(
            "check_inventory",
            {"sku": sku, "query": product_query or decision.sub_queries[0]},
            "查询商品库存与实时价格",
        )

    if "recommendation" in intents:
        add(
            "search_products",
            {
                "query": decision.sub_queries[0],
                "max_price": entities.get("max_price"),
            },
            "按需求和预算筛选商品",
        )

    if "product_info" in intents and sku:
        add(
            "check_inventory",
            {"sku": sku},
            "补充商品实时价格与库存",
        )

    # ------------------------------------------------------- policy / FAQ
    kb_intents = {
        "shipping",
        "payment",
        "promotion",
        "cancel",
        "address_change",
        "product_info",
        "unknown",
    }
    policy_intents = {"return", "refund", "exchange", "warranty", "invoice", "membership"}
    if intents & kb_intents or decision.route in {"single_retrieval", "multi_retrieval"}:
        query_limit = 3 if decision.route == "multi_retrieval" else 2
        for query in decision.sub_queries[:query_limit]:
            add(
                "kb_search",
                {"query": query, "product_id": sku, "category": category, "top_k": 5},
                "混合检索知识库证据",
            )

    # A product question with a known SKU should always retrieve its guide.
    if "product_info" in intents and not any(c.name == "kb_search" for c in calls):
        add(
            "kb_search",
            {"query": f"{product_query or decision.sub_queries[0]} 参数 使用 常见问题", "product_id": sku, "category": "商品指南"},
            "检索商品指南",
        )

    # Order changes need the concrete order when the user refers to "my order".
    if intents & {"cancel", "address_change"} and decision.route == "tool":
        add("get_order", {"order_id": order_id}, "查询订单当前状态，判断能否取消或改地址")

    # Generic order questions with no policy intent can still use the order FAQ.
    if intents & {"cancel", "address_change"} and not any(c.name == "kb_search" for c in calls):
        add(
            "kb_search",
            {"query": "取消订单 修改地址 已发货 改派 拦截", "category": "订单帮助"},
            "检索订单变更规则",
        )

    # If routing says tool but no concrete call was produced, fall back to
    # grounded knowledge retrieval instead of hallucinating.
    if decision.route == "tool" and not calls:
        add(
            "kb_search",
            {"query": _policy_query(decision, decision.sub_queries[0] if decision.sub_queries else "售后政策"), "category": category},
            "未匹配到业务工具，使用知识库兜底",
        )

    return calls[:8]


def reflect(
    decision: RouteDecision,
    results: list[dict[str, Any]],
    *,
    round_no: int,
    max_rounds: int = 2,
) -> Reflection:
    """Check evidence coverage and optionally request supplemental retrieval."""
    if round_no >= max_rounds:
        return Reflection(complete=True, note="已达到最大补充检索轮次")

    successful = [item for item in results if item.get("ok")]
    if not results:
        return Reflection(complete=True, note="无需工具调用")

    names = {item.get("tool") for item in successful}
    kb_results = [item for item in successful if item.get("tool") == "kb_search"]
    kb_hits = [hit for item in kb_results for hit in item.get("citations", [])]
    max_score = max((hit.get("score", 0) for hit in kb_hits), default=0.0)

    # Return / refund questions need both the order verdict and the policy.
    if {"return", "refund", "exchange"} & set(decision.intents):
        has_order = bool({"get_order", "check_return_eligibility"} & names)
        if not has_order and decision.route == "tool":
            return Reflection(
                complete=False,
                note="缺少订单上下文，补充查询最近订单",
                supplement_calls=[ToolCall("get_order", {}, "补齐订单上下文")],
            )
        if not kb_results:
            return Reflection(
                complete=False,
                note="有订单结论但缺少政策依据，补充检索退货政策",
                supplement_calls=[
                    ToolCall(
                        "kb_search",
                        {"query": "七天无理由退货 条件 流程 退款到账", "category": "售后服务"},
                        "补齐政策证据",
                    )
                ],
            )

    # A logistics answer without any event should fall back to the FAQ.
    for result in successful:
        if result.get("tool") == "get_logistics":
            data = result.get("data", {})
            if not data.get("has_logistics") and not kb_results:
                return Reflection(
                    complete=False,
                    note="暂无物流轨迹，补充查询物流异常处理规则",
                    supplement_calls=[
                        ToolCall(
                            "kb_search",
                            {"query": "物流长时间不更新 催件 延迟 签收", "category": "订单帮助"},
                            "补齐物流异常处理依据",
                        )
                    ],
                )

    # Low-confidence retrieval gets one rewritten query.
    if kb_results and max_score < 0.34 and len(kb_hits) < 4:
        return Reflection(
            complete=False,
            note=f"检索最高分 {max_score:.2f} 偏低，补充同义查询",
            supplement_calls=[
                ToolCall(
                    "kb_search",
                    {
                        "query": f"{decision.sub_queries[0]} 售后 政策 官方说明",
                        "category": category,
                        "top_k": 6,
                    },
                    "低置信度补检",
                )
            ],
        )

    # A single product-guide question legitimately lives in one document.
    if "product_info" in decision.intents and len(decision.intents) == 1:
        return Reflection(complete=True, note="商品指南证据已覆盖")

    # Multi-intent questions should have evidence from more than one section.
    if decision.route == "multi_retrieval" and len({hit.get("doc_id") for hit in kb_hits}) < 2:
        return Reflection(
            complete=False,
            note="多意图问题证据集中在单一文档，补充第二路检索",
            supplement_calls=[
                ToolCall(
                    "kb_search",
                    {"query": " ".join(decision.intent_labels[:3]) + " 政策 规则", "top_k": 5},
                    "多意图补检",
                )
            ],
        )

    return Reflection(complete=True, note="证据覆盖充分")
