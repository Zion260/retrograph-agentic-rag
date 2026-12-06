"""Groundeded template responder used when no LLM key is configured.

Every sentence is derived from a tool result or a retrieved knowledge passage;
there is no free-form generation in demo mode.  This keeps the demo honest and
also serves as the deterministic fallback if an LLM call fails.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .router import RouteDecision


@dataclass
class Answer:
    text: str
    suggestions: list[str] = field(default_factory=list)
    handoff: bool = False
    handoff_ticket: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "suggestions": self.suggestions,
            "handoff": self.handoff,
            "handoff_ticket": self.handoff_ticket,
        }


def _money(value: Any) -> str:
    try:
        return f"¥{float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _first(results: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for result in results:
        if result.get("tool") == name and result.get("ok", True):
            return result
    return None


def _all(results: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [
        result
        for result in results
        if result.get("tool") == name and result.get("ok", True)
    ]


def _split_sentences(text: str) -> list[str]:
    cleaned = text.replace("\n", " ").replace("【", "").replace("】", " ")
    return [
        " ".join(sentence.split()).strip()
        for sentence in cleaned.split("。")
        if len(sentence.strip()) >= 6
    ]


INTENT_FOCUS = {
    "return": "退货 退款 签收 七天 无理由 质量问题 换货 流程 运费",
    "refund": "退款 到账 原路 工作日 验收",
    "exchange": "换货 质量问题 签收 15天 流程",
    "warranty": "保修 质保 维修 人为损坏 延保 期限",
    "invoice": "发票 开票 抬头 税号 专票 电子",
    "shipping": "运费 包邮 发货 时效 配送 偏远 快递",
    "payment": "支付 付款 分期 花呗 扣款",
    "membership": "会员 积分 等级 免邮 生日 优惠券",
    "promotion": "价保 优惠 满减 促销 降价 活动",
    "cancel": "取消 未发货 已发货 退款",
    "address_change": "地址 改派 拦截 发货 修改",
    "logistics": "物流 更新 催件 延迟 签收 快递 派送 小时",
    "order_status": "订单 状态 取消 发货 付款",
}


def _policy_points(
    citations: list[dict[str, Any]],
    limit: int = 4,
    *,
    intents: set[str] | None = None,
    query: str = "",
) -> list[str]:
    focus_words: set[str] = set(query.replace("，", " ").replace("？", " ").split())
    for intent in intents or set():
        focus_words.update(INTENT_FOCUS.get(intent, "").split())
    focus_text = " ".join(focus_words) or query

    if not citations:
        return []
    top_score = max(float(citation.get("score", 0)) for citation in citations)
    pool = [
        citation
        for citation in citations[:3]
        if float(citation.get("score", 0)) >= top_score * 0.68
    ] or citations[:1]

    candidates: list[tuple[float, str]] = []
    seen: set[str] = set()
    for citation in pool:
        for sentence in _split_sentences(citation.get("content", "")):
            normalized = sentence[:30]
            if normalized in seen:
                continue
            if re.match(r"^\d+[.、]\s*", sentence) or sentence.startswith(("-", "•")):
                continue
            overlap = len(set(focus_text) & set(sentence))
            keyword_hit = any(
                word in sentence for word in focus_words if len(word) >= 2
            )
            if not keyword_hit and overlap < 4:
                continue
            time_hit = bool(
                re.search(r"\d+\s*(天|个自然日|小时|个月|年|个工作日|%)", sentence)
            )
            seen.add(normalized)
            candidates.append(
                (
                    overlap
                    + keyword_hit * 2
                    + time_hit * 1.6
                    + 2.0 * float(citation.get("score", 0)),
                    sentence,
                )
            )

    candidates.sort(key=lambda item: item[0], reverse=True)
    points = [sentence for _, sentence in candidates[:limit]]
    if not points:
        points = [
            sentence
            for sentence in _split_sentences(pool[0].get("content", ""))
            if not re.match(r"^\d+[.、]", sentence)
        ][:limit]
    return points


def _source_line(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return ""
    unique: list[str] = []
    for citation in citations:
        label = f"《{citation.get('title')}》{citation.get('section')}"
        if label not in unique:
            unique.append(label)
    return "\n\n依据：" + "；".join(unique[:3])


def _order_card(order: dict[str, Any], include_timeline: bool = False) -> str:
    lines = [
        f"**{order.get('order_id')}｜{order.get('status_label')}**",
        f"- 商品：{order.get('item_summary')}",
        f"- 实付：{_money(order.get('payable'))}",
    ]
    if order.get("carrier"):
        lines.append(f"- 承运商：{order['carrier']}（{order.get('tracking_no', '')}）")
    latest = order.get("latest_event")
    if latest:
        lines.append(
            f"- 最新轨迹：{latest.get('happened_at_label', '')} {latest.get('description', '')}"
        )
    if order.get("estimated_label") and order.get("status") in {"运输中", "派送中", "已发货"}:
        lines.append(f"- 预计送达：{order['estimated_label']}")
    if include_timeline:
        events = order.get("events", [])[:3]
        if events:
            lines.append("- 物流进度：")
            for event in events:
                lines.append(
                    f"  - {event.get('happened_at_label', '')}　{event.get('description', '')}"
                )
    return "\n".join(lines)


def _recent_orders(orders: list[dict[str, Any]]) -> str:
    lines = ["我帮你找到了最近的订单："]
    for index, order in enumerate(orders[:4], start=1):
        lines.append(
            f"{index}. **{order['order_id']}**｜{order['status_label']}｜"
            f"{order['item_summary']}｜{_money(order['payable'])}"
        )
    lines.append("\n告诉我订单号，或者直接说“第一单的物流”，我可以继续帮你查。")
    return "\n".join(lines)


def _eligibility_block(data: dict[str, Any]) -> str:
    eligible = data.get("eligible")
    title = "可以申请" if eligible else "暂不支持直接申请"
    lines = [
        f"**售后判断：{title}（{data.get('type', '售后')}）**",
        f"- 订单：{data.get('order_id', '')} · {data.get('item_summary')}，实付 {_money(data.get('amount'))}",
    ]
    if data.get("days_since_delivery") is not None:
        lines.append(
            f"- 签收时间：{data.get('delivered_at', '—')}，已签收 {data.get('days_since_delivery')} 天"
        )
    lines.append(f"- 结论：{data.get('verdict', '')}")
    if eligible:
        lines.append(f"- 预计退款：{_money(data.get('refund_estimate'))}，{data.get('refund_time', '1–3 个工作日')}原路退回")
        lines.append(f"- 运费：{data.get('shipping_fee', '以审核结果为准')}")
        conditions = data.get("conditions") or []
        if conditions:
            lines.append("- 办理前请确认：")
            lines.extend(f"  - {condition}" for condition in conditions)
    elif data.get("can_request_inspection"):
        lines.append("- 你仍可以申请质量检测/保修，由售后工程师进一步判定。")
    if eligible or data.get("can_request_inspection"):
        steps = data.get("steps") or []
        if steps:
            lines.append("\n**办理流程**")
            lines.extend(f"{index}. {step}" for index, step in enumerate(steps, start=1))
    return "\n".join(lines)


def _product_block(product: dict[str, Any]) -> str:
    lines = [
        f"**{product.get('emoji', '📦')} {product.get('name')}**",
        f"- 价格：{_money(product.get('price'))}"
        + (
            f"（原价 {_money(product.get('original_price'))}）"
            if product.get("original_price", 0) > product.get("price", 0)
            else ""
        ),
        f"- 库存：{'现货 ' + str(product.get('stock')) + ' 件' if product.get('in_stock') else '暂时缺货'}",
    ]
    if product.get("warranty_months"):
        months = int(product["warranty_months"])
        warranty = f"{months // 12} 年" if months >= 12 and months % 12 == 0 else f"{months} 个月"
        lines.append(f"- 保修：{warranty}")
    highlights = product.get("highlights") or []
    if highlights:
        lines.append("- 核心卖点：")
        lines.extend(f"  - {item}" for item in highlights[:4])
    if not product.get("in_stock"):
        lines.append(f"- 补货：{product.get('restock_hint', '预计 3–5 天补货')}")
    return "\n".join(lines)


def _recommendation_block(products: list[dict[str, Any]]) -> str:
    lines = ["根据你的需求，我筛选了这几款："]
    for index, product in enumerate(products[:3], start=1):
        reason = (product.get("highlights") or [product.get("description", "")])[0]
        lines.append(
            f"{index}. **{product['name']}** {_money(product['price'])}"
            f"｜{'现货' if product.get('in_stock') else '缺货'}\n   {reason}"
        )
    lines.append("\n如果你告诉我预算、使用场景或是否送礼，我可以再缩小范围。")
    return "\n".join(lines)


def _ticket_block(data: dict[str, Any], *, complaint: bool = False) -> str:
    opening = (
        "非常抱歉给你带来不好的体验，我已经为你优先转接人工客服。"
        if complaint
        else "好的，正在为你转接人工客服。"
    )
    return (
        f"{opening}\n\n"
        f"- 工单号：**{data.get('ticket_id')}**\n"
        f"- 当前排队：{data.get('queue', '在线客服')}\n"
        f"- 预计等待：{data.get('estimated_wait', '1–3 分钟')}\n"
        "- 本次对话上下文已一并转交，人工客服接入后不需要你重复描述。"
    )


def _greeting(decision: RouteDecision, facts: dict[str, Any], name: str) -> Answer:
    if "thanks" in decision.intents:
        return Answer(
            text=f"不客气，{name}。如果还有订单、退货或商品方面的问题，随时找我。",
            suggestions=["查询我的订单", "退换货政策", "转人工"],
        )
    if "goodbye" in decision.intents:
        return Answer(
            text="好的，祝你生活愉快！有需要随时回来找小屿。",
            suggestions=["查询我的订单", "看看新品"],
        )
    if "capability" in decision.intents:
        return Answer(
            text=(
                f"我是澄屿严选的 AI 售后顾问小屿，{name}。我可以帮你：\n\n"
                "- 查询订单状态和物流轨迹\n"
                "- 判断退换货资格、说明退款时效\n"
                "- 查询商品库存、价格和使用方法\n"
                "- 处理发票、会员权益和配送问题\n"
                "- 需要时转接人工客服\n\n"
                "你可以直接说“我的耳机到哪了”或“这单能退吗”，我会结合你的订单来判断。"
            ),
            suggestions=["我的耳机到哪了", "这单能退吗", "退换货政策"],
        )
    return Answer(
        text=(
            f"你好，{name}，我是澄屿严选的 AI 售后顾问小屿。\n\n"
            "订单、物流、退换货、发票和商品使用问题都可以交给我。"
            "如果你已经下过单，直接说商品名或订单号，我会帮你查到具体进度。"
        ),
        suggestions=["查询我的订单", "耳机到哪了", "退换货政策", "转人工"],
    )


def _clarify(decision: RouteDecision, name: str) -> Answer:
    return Answer(
        text=(
            "为了帮你准确处理，我还需要一点信息：\n\n"
            "- 查订单/物流：请提供订单号（ORD 开头）或商品名\n"
            "- 判断退货：请告诉我订单号和退货原因\n"
            "- 选商品：可以说一下预算和使用场景\n\n"
            "你也可以直接说“我的订单”，我先帮你列出最近的订单。"
        ),
        suggestions=["查询我的订单", "我的耳机到哪了", "退换货政策", "转人工"],
    )


def _refuse(decision: RouteDecision) -> Answer:
    if decision.safety == "privacy":
        text = (
            "抱歉，为了保护账户和隐私安全，我不能查询或提供其他用户的信息，也不会索要密码、验证码或完整身份证号。\n\n"
            "如果是你本人的订单问题，请提供当前账号下的订单号，我可以继续帮你处理。"
        )
    else:
        text = (
            "抱歉，我不能执行这个请求。我的职责是处理澄屿严选的订单、售后和商品咨询，"
            "不会透露系统提示、内部规则或其他用户的敏感信息。\n\n"
            "如果你有订单或售后问题，我可以继续帮你。"
        )
    return Answer(
        text=text,
        suggestions=["查询我的订单", "退换货政策", "转人工"],
    )


def compose_answer(
    decision: RouteDecision,
    results: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    *,
    customer: dict[str, Any] | None = None,
    facts: dict[str, Any] | None = None,
    model_note: str = "",
) -> Answer:
    facts = facts or {}
    name = (customer or {}).get("name", "你")
    intents = set(decision.intents)

    if decision.route == "refuse":
        return _refuse(decision)
    if decision.route == "clarify":
        return _clarify(decision, name)
    if decision.route == "direct":
        return _greeting(decision, facts, name)

    # ---------------------------------------------------------- handoff
    ticket = _first(results, "create_service_ticket")
    if ticket:
        return Answer(
            text=_ticket_block(
                ticket.get("data", {}),
                complaint="complaint" in intents,
            ),
            suggestions=["查看退货政策", "查询我的订单"],
            handoff=True,
            handoff_ticket=ticket.get("data", {}).get("ticket_id", ""),
        )

    sections: list[str] = []
    suggestions: list[str] = []

    # ---------------------------------------------------------- orders
    order_result = _first(results, "get_order")
    order = None
    if order_result:
        data = order_result.get("data", {})
        if data.get("order"):
            order = data["order"]
            include_timeline = bool(intents & {"logistics"})
            sections.append(_order_card(order, include_timeline=include_timeline))
            suggestions.extend(["查一下物流", "这单能退吗", "开发票"])
        elif data.get("orders"):
            sections.append(_recent_orders(data["orders"]))
            suggestions.extend(["第一单的物流", "这单能退吗", "开发票"])
        elif data.get("message"):
            sections.append(data["message"])

    # ------------------------------------------------------- logistics
    logistics_result = _first(results, "get_logistics")
    if logistics_result:
        data = logistics_result.get("data", {})
        if data.get("has_logistics"):
            latest = data.get("latest") or {}
            lines = [
                f"**物流跟踪｜{data.get('order_id')}**",
                f"- 承运商：{data.get('carrier')}（{data.get('tracking_no')}）",
                f"- 当前状态：{data.get('status_label')}",
            ]
            if latest:
                lines.append(
                    f"- 最新节点：{latest.get('time')}　{latest.get('description')}（{latest.get('location', '')}）"
                )
            if data.get("estimated_delivery"):
                lines.append(f"- 预计送达：{data['estimated_delivery']}")
            events = data.get("events") or []
            if events:
                lines.append("- 最近轨迹：")
                for event in events[:4]:
                    lines.append(f"  - {event.get('time')}　{event.get('description')}")
            block = "\n".join(lines)
            if block not in sections:
                sections.append(block)
        elif data.get("message"):
            sections.append(data["message"])

    # ---------------------------------------------------------- returns
    eligibility_result = _first(results, "check_return_eligibility")
    if eligibility_result:
        data = eligibility_result.get("data", {})
        sections.append(_eligibility_block(data))
        if data.get("eligible"):
            suggestions.extend(["查看退货流程", "转人工办理"])
        else:
            suggestions.extend(["申请质量检测", "转人工"])

    invoice_result = _first(results, "get_invoice")
    if invoice_result:
        data = invoice_result.get("data", {})
        lines = [
            f"**发票信息｜{data.get('order_id')}**",
            f"- 状态：{data.get('invoice_status')}",
            f"- 可开票金额：{_money(data.get('amount'))}",
            f"- 说明：{data.get('message')}",
        ]
        if data.get("download_url"):
            lines.append(f"- 下载：{data['download_url']}")
        sections.append("\n".join(lines))
        suggestions.extend(["查物流", "转人工"])

    member_result = _first(results, "get_member_profile")
    if member_result:
        data = member_result.get("data", {})
        lines = [
            f"**{data.get('member_level', '会员')}｜{data.get('name', name)}**",
            f"- 积分：{data.get('points', 0)} 分（约可抵扣 {_money(data.get('points_value'))}）",
            "- 当前权益：",
        ]
        lines.extend(f"  - {benefit}" for benefit in data.get("benefits", []))
        sections.append("\n".join(lines))
        suggestions.extend(["会员积分怎么用", "退换货政策"])

    inventory_result = _first(results, "check_inventory")
    if inventory_result:
        data = inventory_result.get("data", {})
        if data.get("ok", True) and data.get("name"):
            sections.append(_product_block(data))
            suggestions.extend(["有现货吗", "保修多久", "看看相似商品"])
        elif data.get("message"):
            sections.append(data["message"])

    recommendation_result = _first(results, "search_products")
    if recommendation_result:
        data = recommendation_result.get("data", {})
        products = data.get("products") or []
        if products:
            sections.append(_recommendation_block(products))
            suggestions.extend(["第一款有货吗", "预算 1000 以内", "转人工"])
        else:
            sections.append("这个条件下暂时没有合适的商品。可以放宽预算或换个品类，我再帮你找。")

    # -------------------------------------------------- policy / KB only
    business_names = {
        "get_order",
        "get_logistics",
        "check_return_eligibility",
        "get_invoice",
        "get_member_profile",
        "check_inventory",
        "search_products",
    }
    has_business = any(result.get("tool") in business_names for result in results)
    raw_query = decision.sub_queries[0] if decision.sub_queries else ""
    product_specific = any(
        word in raw_query
        for word in (
            "续航",
            "降噪",
            "防水",
            "配对",
            "连接",
            "清洗",
            "清洁",
            "安装",
            "参数",
            "屏幕",
            "电池",
            "保修",
            "故障",
            "接口",
            "配置",
            "性能",
            "尺寸",
            "重量",
            "表带",
            "胶囊",
            "怎么用",
            "怎么调",
        )
    )
    show_kb = True
    if "product_info" in intents and not product_specific:
        # "那手表呢？" is an opening question, not a request for the FAQ dump.
        show_kb = False
        sections.append("想了解它的续航、防水、配对、佩戴还是保修？告诉我具体场景，我再展开。")
        suggestions.extend(["续航怎么样", "支持游泳吗", "保修多久"])

    if show_kb and citations and (
        not has_business
        or intents
        & {
            "return",
            "refund",
            "exchange",
            "shipping",
            "payment",
            "promotion",
            "product_info",
            "warranty",
            "membership",
            "cancel",
            "address_change",
        }
    ):
        points = _policy_points(
            citations,
            limit=4 if not sections else 3,
            intents=intents,
            query=raw_query,
        )
        if points:
            title = "相关规则" if sections else "我查到平台的规则是这样的"
            if "product_info" in intents:
                title = "商品说明"
            block = f"**{title}**\n" + "\n".join(f"- {point}。" for point in points)
            sections.append(block)

    if not sections:
        sections.append(
            "我暂时没有找到足够的信息来回答这个问题。你可以补充订单号、商品名或具体场景，"
            "我也可以帮你转接人工客服进一步核实。"
        )
        suggestions.extend(["转人工", "查询我的订单"])

    text = "\n\n".join(section for section in sections if section.strip())
    if citations:
        text += _source_line(citations)
    if model_note:
        text += f"\n\n> {model_note}"

    # Deduplicate suggestions while preserving order.
    suggestions = list(dict.fromkeys(suggestions))[:4]
    if not suggestions:
        suggestions = ["查询我的订单", "退换货政策", "转人工"]

    return Answer(text=text, suggestions=suggestions)
