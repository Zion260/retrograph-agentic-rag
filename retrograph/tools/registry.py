"""LangChain tools exposed to the agent.

Every tool is bound to the authenticated customer/session through a closure; the
model can never pass a different customer id.  Tool outputs are deliberately
small, structured and already masked before they reach the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool, tool

from ..rag.retriever import HybridRetriever
from ..services import commerce


@dataclass
class ToolContext:
    customer_id: str
    session_id: str
    retriever: HybridRetriever


def _latest_order_id(
    customer_id: str,
    product_query: str = "",
    *,
    require_carrier: bool = False,
) -> str:
    if product_query:
        resolved = commerce.latest_order_id_for_product(customer_id, product_query)
        if resolved:
            return resolved
    orders = commerce.list_orders(customer_id, limit=8)
    if require_carrier:
        for order in orders:
            if order.get("carrier"):
                return order["order_id"]
    return orders[0]["order_id"] if orders else ""


def _order_brief(order: dict[str, Any]) -> str:
    return (
        f"{order.get('order_id')} · {order.get('status_label')} · "
        f"{order.get('item_summary')} · ¥{order.get('payable', 0):.2f}"
    )


def build_tools(context: ToolContext) -> dict[str, BaseTool]:
    customer_id = context.customer_id
    session_id = context.session_id
    retriever = context.retriever

    @tool("kb_search")
    def search_knowledge_base(
        query: str,
        product_id: str = "",
        category: str = "",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """检索售后政策、配送、发票、会员和商品使用指南。当用户询问规则、流程、参数或“能不能/怎么办”时使用。query 应是完整的中文问题或关键词。category 可选：售后服务/配送服务/支付开票/会员权益/促销活动/商品指南/订单帮助/服务支持。"""

        hits = retriever.search_many(
            [query],
            top_k=max(1, min(int(top_k or 5), 8)),
            product_id=product_id or None,
        )
        # Keep the evidence inside the requested domain when possible; this
        # prevents a return-policy question from citing a chair manual.
        if category:
            matching = [
                hit for hit in hits if str(hit.metadata.get("category", "")) == category
            ]
            if matching:
                hits = matching
        best = hits[0].score if hits else 0.0
        # Drop long-tail neighbours that only share generic words.  Relative
        # filtering keeps multi-document questions useful while preventing the
        # source panel from filling up with unrelated policies.
        hits = [hit for hit in hits if hit.score >= max(0.30, best * 0.72)][:5]
        citations = [hit.citation(index + 1) for index, hit in enumerate(hits)]
        return {
            "ok": bool(citations),
            "query": query,
            "count": len(citations),
            "best_score": best,
            "citations": citations,
            "context": [
                {
                    "title": citation["title"],
                    "section": citation["section"],
                    "content": citation["content"],
                }
                for citation in citations
            ],
            "summary": (
                f"检索到 {len(citations)} 条证据，最高相关度 {best:.0%}"
                if citations
                else "知识库未检索到相关证据"
            ),
        }

    @tool
    def get_order(order_id: str = "") -> dict[str, Any]:
        """查询当前登录用户的订单。传入订单号可查详情；不传订单号时返回最近订单列表。订单号格式为 ORD 开头加数字。"""

        result = commerce.get_order(customer_id, order_id or None)
        if not result.get("ok"):
            return {**result, "summary": result.get("message", "订单查询失败")}
        if "orders" in result:
            if not result["orders"]:
                return {**result, "summary": "当前账号下没有订单"}
            lines = [_order_brief(order) for order in result["orders"][:5]]
            return {**result, "summary": "最近订单：" + "；".join(lines)}
        order = result["order"]
        return {**result, "summary": _order_brief(order)}

    @tool
    def get_logistics(order_id: str = "", product_query: str = "") -> dict[str, Any]:
        """查询订单的承运商、运单号和物流轨迹。订单号未知时可传商品名（如“耳机”），系统会定位该商品最近一笔订单。"""

        resolved = order_id or _latest_order_id(
            customer_id, product_query, require_carrier=True
        )
        if not resolved:
            return {
                "ok": False,
                "error": "order_not_found",
                "message": "没有找到可查询物流的订单，请提供订单号。",
                "summary": "未找到可查询物流的订单",
            }
        result = commerce.get_logistics(customer_id, resolved)
        if not result.get("ok"):
            return {**result, "summary": result.get("message", "物流查询失败")}
        latest = result.get("latest") or {}
        if result.get("has_logistics"):
            summary = (
                f"{result.get('carrier')} {result.get('tracking_no')} · "
                f"{latest.get('time', '')} {latest.get('description', '')}"
            )
        else:
            summary = result.get("message", "暂无物流信息")
        return {**result, "summary": summary}

    @tool
    def search_products(
        query: str = "",
        max_price: float = 0,
        category: str = "",
    ) -> dict[str, Any]:
        """按用户需求、预算或品类推荐在售商品，返回价格、库存和核心卖点。max_price 为 0 表示不限预算。"""

        result = commerce.search_products(
            query=query,
            category=category,
            max_price=max_price if max_price and max_price > 0 else None,
        )
        count = result.get("count", 0)
        if count:
            names = "、".join(
                f"{p['name']}（¥{p['price']:.0f}，{'现货' if p['in_stock'] else '缺货'}）"
                for p in result["products"][:4]
            )
            summary = f"找到 {count} 款商品：{names}"
        else:
            summary = "没有找到符合预算/关键词的商品"
        return {**result, "summary": summary}

    @tool
    def check_inventory(sku: str = "", query: str = "") -> dict[str, Any]:
        """查询单个商品的实时库存和价格。可传 SKU 或商品名，例如“Air Pro 2”“耳机”。"""

        result = commerce.check_inventory(sku=sku, query=query)
        if not result.get("ok"):
            return {**result, "summary": result.get("message", "未找到商品")}
        summary = (
            f"{result['name']} 售价 ¥{result['price']:.2f}，"
            f"{'现货 ' + str(result['stock']) + ' 件' if result['in_stock'] else '暂时缺货'}"
        )
        return {**result, "summary": summary}

    @tool
    def check_return_eligibility(
        order_id: str = "",
        product_query: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        """判断订单是否符合七天无理由退货、质量问题退换或保修条件。订单号未知时可传商品名；reason 填写用户说明的退货原因。"""

        resolved = order_id or _latest_order_id(customer_id, product_query)
        if not resolved:
            return {
                "ok": False,
                "error": "order_not_found",
                "message": "没有找到可售后订单，请提供订单号。",
                "summary": "未找到可售后订单",
            }
        result = commerce.check_return_eligibility(
            customer_id, resolved, reason=reason or ""
        )
        if not result.get("ok"):
            return {**result, "summary": result.get("message", "售后资格查询失败")}
        verdict = result.get("verdict", "")
        return {
            **result,
            "summary": (
                f"{resolved} · {result.get('type', '售后')} · "
                f"{'可申请' if result.get('eligible') else '不可直接申请'} · {verdict}"
            ),
        }

    @tool
    def get_invoice(order_id: str = "") -> dict[str, Any]:
        """查询订单发票状态、开票金额和下载入口；订单号未知时定位最近一笔已签收订单。"""

        resolved = order_id or _latest_order_id(customer_id)
        if not resolved:
            return {
                "ok": False,
                "error": "order_not_found",
                "message": "没有找到可开票订单，请提供订单号。",
                "summary": "未找到可开票订单",
            }
        result = commerce.get_invoice(customer_id, resolved)
        if not result.get("ok"):
            return {**result, "summary": result.get("message", "发票查询失败")}
        return {
            **result,
            "summary": f"{resolved} · 发票状态：{result.get('invoice_status')} · {result.get('message')}",
        }

    @tool
    def get_member_profile() -> dict[str, Any]:
        """查询当前用户的会员等级、积分余额、积分抵扣金额和会员权益。"""

        result = commerce.get_member_profile(customer_id)
        return {
            **result,
            "summary": result.get("message", "会员信息查询失败"),
        }

    @tool
    def create_service_ticket(
        subject: str,
        description: str = "",
        priority: str = "normal",
        order_id: str = "",
    ) -> dict[str, Any]:
        """创建人工客服工单并转接人工。用户明确要求转人工、投诉、情绪激烈或问题超出权限时使用。priority 可选 normal/high/urgent。"""

        priority = priority if priority in {"normal", "high", "urgent"} else "normal"
        result = commerce.create_ticket(
            customer_id=customer_id,
            session_id=session_id,
            subject=subject or "用户请求人工服务",
            description=description,
            priority=priority,
            order_id=order_id or None,
        )
        return {
            **result,
            "summary": (
                f"已创建工单 {result['ticket_id']}，优先级 {priority}，"
                f"预计等待 {result['estimated_wait']}"
            ),
        }

    tools: list[BaseTool] = [
        search_knowledge_base,
        get_order,
        get_logistics,
        search_products,
        check_inventory,
        check_return_eligibility,
        get_invoice,
        get_member_profile,
        create_service_ticket,
    ]
    return {item.name: item for item in tools}


READ_ONLY_TOOL_NAMES = {
    "kb_search",
    "get_order",
    "get_logistics",
    "search_products",
    "check_inventory",
    "check_return_eligibility",
    "get_invoice",
    "get_member_profile",
}
