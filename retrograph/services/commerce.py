"""Business reads used by agent tools.  All access is scoped by customer."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from typing import Any

from ..database import get_connection, now_local, parse_dt

QUALITY_WORDS = (
    "质量",
    "故障",
    "坏",
    "破损",
    "裂",
    "不亮",
    "不充电",
    "无法",
    "异响",
    "漏水",
    "缺件",
    "少件",
    "描述不符",
    "假货",
    "屏幕",
    "电池",
    "开不了机",
    "自动关机",
    "质量问题",
)

STATUS_PROGRESS = {
    "待付款": 0,
    "待发货": 1,
    "已发货": 2,
    "运输中": 3,
    "派送中": 3,
    "已签收": 4,
    "已完成": 4,
    "已取消": -1,
    "退款中": 4,
}

STATUS_LABELS = {
    "待付款": "等待付款",
    "待发货": "商家备货中",
    "已发货": "已发货",
    "运输中": "运输中",
    "已签收": "已签收",
    "已完成": "已完成",
    "已取消": "已取消",
    "退款中": "售后处理中",
}


def mask_phone(phone: str | None) -> str:
    if not phone:
        return ""
    digits = re.sub(r"\D", "", phone)
    if len(digits) >= 7:
        return f"{digits[:3]}****{digits[-4:]}"
    return "***"


def mask_address(address: str | None) -> str:
    if not address:
        return ""
    # Keep the city/district and the last 4 characters of the detailed address.
    return re.sub(
        r"([\u4e00-\u9fff]{2,}(?:市|区|县)).*?(\d+号|\d+弄)?.*$",
        lambda m: f"{m.group(1)} ****",
        address,
    )


def fmt_dt(value: str | datetime | None, *, with_time: bool = True) -> str:
    dt = parse_dt(value) if isinstance(value, str) else value
    if not dt:
        return ""
    if with_time:
        return f"{dt.month}月{dt.day}日 {dt:%H:%M}"
    return f"{dt.year}年{dt.month}月{dt.day}日"


def _row_to_product(row) -> dict[str, Any]:
    data = dict(row)
    for key in ("highlights", "specs"):
        try:
            data[key] = json.loads(data.get(key) or "[]")
        except (TypeError, json.JSONDecodeError):
            data[key] = [] if key == "highlights" else {}
    data["in_stock"] = int(data.get("stock") or 0) > 0
    data["stock_label"] = "现货" if data["in_stock"] else "暂时缺货"
    return data


def list_products(query: str = "", limit: int = 6) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM products ORDER BY stock DESC, price ASC").fetchall()
    products = [_row_to_product(row) for row in rows]
    if not query.strip():
        return products[:limit]

    needle = query.lower().strip()
    aliases = {
        "耳机": ["AUD-AP2-BLK", "耳机"],
        "降噪": ["AUD-AP2-BLK", "降噪"],
        "电脑": ["LAP-14P-16G", "电脑", "笔记本"],
        "笔记本": ["LAP-14P-16G", "笔记本"],
        "手表": ["WAT-S3-GRY", "手表"],
        "咖啡": ["COF-GO-01", "咖啡"],
        "椅子": ["CHA-ERG-02", "椅"],
        "人体工学": ["CHA-ERG-02", "人体工学"],
        "充电宝": ["PWR-MAG-01", "充电宝"],
        "加湿器": ["PWR-MAG-01", "加湿"],
        "门锁": ["LOCK-S1-01", "门锁"],
        "锁": ["LOCK-S1-01", "锁"],
    }
    keywords = [needle]
    for alias, values in aliases.items():
        if alias in needle:
            keywords.extend(v.lower() for v in values)

    scored: list[tuple[int, dict[str, Any]]] = []
    for product in products:
        haystack = " ".join(
            [
                product["name"],
                product["sku"],
                product["category"],
                product["brand"],
                product["description"],
                " ".join(product.get("highlights") or []),
            ]
        ).lower()
        score = sum(2 for keyword in keywords if keyword and keyword in haystack)
        if score:
            scored.append((score, product))
    scored.sort(key=lambda item: (-item[0], -item[1]["stock"]))
    return [product for _, product in scored[:limit]]


def find_product(sku: str = "", query: str = "") -> dict[str, Any] | None:
    with get_connection() as conn:
        if sku:
            row = conn.execute("SELECT * FROM products WHERE UPPER(sku)=UPPER(?)", (sku,)).fetchone()
            if row:
                return _row_to_product(row)
    matches = list_products(query or sku, limit=1)
    return matches[0] if matches else None


def get_customer(customer_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM customers WHERE id=?", (customer_id,)).fetchone()
    if not row:
        return None
    data = dict(row)
    data["phone_masked"] = mask_phone(data.get("phone"))
    data["points_value"] = round(data.get("points", 0) / 100, 2)
    return data


def list_orders(customer_id: str, limit: int = 6) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT o.*, (SELECT name FROM order_items WHERE order_id=o.id LIMIT 1) AS item_name,
                      (SELECT qty FROM order_items WHERE order_id=o.id LIMIT 1) AS item_qty
               FROM orders o WHERE o.customer_id=?
               ORDER BY o.created_at DESC LIMIT ?""",
            (customer_id, limit),
        ).fetchall()
    result = []
    for row in rows:
        data = dict(row)
        result.append(
            {
                "order_id": data["id"],
                "status": data["status"],
                "status_label": STATUS_LABELS.get(data["status"], data["status"]),
                "item_name": data.get("item_name"),
                "item_qty": data.get("item_qty"),
                "payable": round(float(data["payable"]), 2),
                "created_at": fmt_dt(data["created_at"]),
                "created_at_iso": data["created_at"],
                "carrier": data.get("carrier"),
                "tracking_no": data.get("tracking_no"),
            }
        )
    return result


def _order_detail(conn, order_row, customer_id: str) -> dict[str, Any]:
    order_id = order_row["id"]
    items = [
        dict(row)
        for row in conn.execute(
            "SELECT oi.*, p.emoji FROM order_items oi LEFT JOIN products p ON p.sku=oi.sku WHERE oi.order_id=?",
            (order_id,),
        ).fetchall()
    ]
    events = [
        dict(row)
        for row in conn.execute(
            "SELECT * FROM logistics_events WHERE order_id=? ORDER BY happened_at DESC",
            (order_id,),
        ).fetchall()
    ]
    for item in items:
        item["price"] = round(float(item["price"]), 2)
    for event in events:
        event["happened_at_label"] = fmt_dt(event["happened_at"])
    latest = events[0] if events else None
    data = dict(order_row)
    data["payable"] = round(float(data["payable"]), 2)
    data["total"] = round(float(data["total"]), 2)
    data["discount"] = round(float(data["discount"]), 2)
    data["receiver"] = data["receiver"][:1] + "**"
    data["phone_masked"] = mask_phone(data.get("phone"))
    data["address_masked"] = mask_address(data.get("address"))
    data["created_at_label"] = fmt_dt(data["created_at"])
    data["paid_at_label"] = fmt_dt(data.get("paid_at"))
    data["shipped_at_label"] = fmt_dt(data.get("shipped_at"))
    data["delivered_at_label"] = fmt_dt(data.get("delivered_at"))
    data["estimated_label"] = fmt_dt(data.get("estimated_delivery"))
    data["status_label"] = STATUS_LABELS.get(data["status"], data["status"])
    # The latest scan is more precise than the coarse order status (e.g. the
    # order is "运输中" but the parcel is already "派送中").
    if latest and data["status"] in {"运输中", "已发货"} and latest.get("status") == "派送中":
        data["status_label"] = "派送中"
        data["display_status"] = "派送中"
    else:
        data["display_status"] = data["status"]
    data["progress"] = STATUS_PROGRESS.get(data["status"], 0)
    data["items"] = items
    data["events"] = events
    data["latest_event"] = latest
    data["item_summary"] = "、".join(
        f"{item['name']} ×{item['qty']}" for item in items
    )
    data["order_id"] = order_id
    data["customer_id"] = customer_id
    # Never expose the raw values to the model.
    data.pop("address", None)
    data.pop("phone", None)
    data.pop("receiver_raw", None)
    return data


def latest_order_id_for_product(customer_id: str, product_query: str) -> str | None:
    """Resolve "我的耳机到哪了" without asking the user for an order number."""
    product = find_product(query=product_query)
    if not product:
        return None
    with get_connection() as conn:
        row = conn.execute(
            """SELECT o.id FROM orders o
               JOIN order_items oi ON oi.order_id=o.id
               WHERE o.customer_id=? AND oi.sku=?
               ORDER BY o.created_at DESC LIMIT 1""",
            (customer_id, product["sku"]),
        ).fetchone()
    return row["id"] if row else None


def get_order(customer_id: str, order_id: str | None = None) -> dict[str, Any]:
    with get_connection() as conn:
        if order_id:
            row = conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone()
            if not row:
                return {
                    "ok": False,
                    "error": "order_not_found",
                    "message": f"没有找到订单 {order_id}，请核对订单号。",
                }
            if row["customer_id"] != customer_id:
                # Same response as not found to avoid leaking another user's order.
                return {
                    "ok": False,
                    "error": "order_not_found",
                    "message": "该订单不在当前账号下，请确认登录账号或订单号。",
                }
            return {"ok": True, "order": _order_detail(conn, row, customer_id)}

        rows = conn.execute(
            "SELECT * FROM orders WHERE customer_id=? ORDER BY created_at DESC LIMIT 8",
            (customer_id,),
        ).fetchall()
        if not rows:
            return {"ok": True, "orders": [], "message": "当前账号下还没有订单。"}
        orders = [_order_detail(conn, row, customer_id) for row in rows]
        return {
            "ok": True,
            "orders": [
                {
                    "order_id": o["order_id"],
                    "status": o["status"],
                    "status_label": o["status_label"],
                    "item_summary": o["item_summary"],
                    "payable": o["payable"],
                    "created_at": o["created_at_label"],
                    "latest_event": (o.get("latest_event") or {}).get("description"),
                    "carrier": o.get("carrier"),
                    "tracking_no": o.get("tracking_no"),
                }
                for o in orders
            ],
            "count": len(orders),
        }


def get_logistics(customer_id: str, order_id: str) -> dict[str, Any]:
    result = get_order(customer_id, order_id)
    if not result.get("ok"):
        return result
    order = result["order"]
    if not order.get("carrier"):
        if order["status"] == "待付款":
            return {
                "ok": True,
                "order_id": order_id,
                "has_logistics": False,
                "message": "订单还未付款，暂无物流信息。",
            }
        return {
            "ok": True,
            "order_id": order_id,
            "has_logistics": False,
            "message": "商家正在备货，物流信息会在发货后更新。",
        }
    latest = order.get("latest_event") or {}
    return {
        "ok": True,
        "order_id": order_id,
        "has_logistics": True,
        "status": order["status"],
        "status_label": order["status_label"],
        "carrier": order.get("carrier"),
        "tracking_no": order.get("tracking_no"),
        "estimated_delivery": order.get("estimated_label"),
        "latest": {
            "time": latest.get("happened_at_label"),
            "status": latest.get("status"),
            "description": latest.get("description"),
            "location": latest.get("location"),
        }
        if latest
        else None,
        "events": [
            {
                "time": event.get("happened_at_label"),
                "status": event.get("status"),
                "description": event.get("description"),
                "location": event.get("location"),
            }
            for event in order.get("events", [])
        ],
    }


def get_invoice(customer_id: str, order_id: str) -> dict[str, Any]:
    result = get_order(customer_id, order_id)
    if not result.get("ok"):
        return result
    order = result["order"]
    if order["status"] == "待付款":
        return {
            "ok": True,
            "order_id": order_id,
            "invoice_status": "不可开票",
            "message": "订单尚未付款，付款并确认收货后可申请电子发票。",
        }
    status = order.get("invoice_status") or "未申请"
    return {
        "ok": True,
        "order_id": order_id,
        "invoice_status": status,
        "invoice_title": order.get("invoice_title"),
        "amount": order["payable"],
        "can_apply": status == "未申请",
        "download_url": f"/api/invoices/{order_id}" if status == "已开票" else None,
        "message": {
            "已开票": "发票已开具，可在订单详情或本对话的发票入口下载。",
            "可开票": "订单已签收，可以申请电子普通发票，提交后 1–3 个工作日开具。",
            "未申请": "订单支持开票，可在订单详情提交抬头和税号后申请。",
        }.get(status, "发票状态以订单详情为准。"),
    }


def check_inventory(sku: str = "", query: str = "") -> dict[str, Any]:
    product = find_product(sku=sku, query=query)
    if not product:
        alternatives = list_products(query, limit=3)
        return {
            "ok": False,
            "error": "product_not_found",
            "message": "没有找到对应商品，可以告诉我商品名称或 SKU。",
            "alternatives": [
                {"sku": p["sku"], "name": p["name"], "price": p["price"], "stock": p["stock"]}
                for p in alternatives
            ],
        }
    return {
        "ok": True,
        "sku": product["sku"],
        "name": product["name"],
        "price": product["price"],
        "original_price": product["original_price"],
        "stock": product["stock"],
        "in_stock": product["in_stock"],
        "stock_label": product["stock_label"],
        "warranty_months": product.get("warranty_months", 12),
        "emoji": product["emoji"],
        "highlights": product.get("highlights", []),
        "restock_hint": "预计 3–5 天补货，可登记到货提醒。" if not product["in_stock"] else "",
    }


def search_products(
    query: str = "",
    category: str = "",
    max_price: float | None = None,
    limit: int = 4,
) -> dict[str, Any]:
    products = list_products(query, limit=12)
    if category:
        products = [
            p for p in products if category in p["category"] or p["category"] in category
        ]
    if max_price is not None:
        products = [p for p in products if p["price"] <= max_price]
    products = products[:limit]
    return {
        "ok": True,
        "count": len(products),
        "products": [
            {
                "sku": p["sku"],
                "name": p["name"],
                "category": p["category"],
                "price": p["price"],
                "original_price": p["original_price"],
                "stock": p["stock"],
                "in_stock": p["in_stock"],
                "emoji": p["emoji"],
                "highlights": p.get("highlights", [])[:3],
                "description": p["description"],
            }
            for p in products
        ],
    }


def _business_days_text(days: int) -> str:
    return "1–3 个工作日"


def check_return_eligibility(
    customer_id: str,
    order_id: str,
    reason: str = "",
    now: datetime | None = None,
) -> dict[str, Any]:
    result = get_order(customer_id, order_id)
    if not result.get("ok"):
        return result
    order = result["order"]
    current = now or now_local()
    delivered = parse_dt(order.get("delivered_at")) if order.get("delivered_at") else None

    base = {
        "ok": True,
        "order_id": order_id,
        "item_summary": order["item_summary"],
        "amount": order["payable"],
        "status": order["status"],
        "reason": reason or "未说明",
        "steps": [
            "在订单详情点击「申请售后」，选择退货/换货并填写原因",
            "客服在 2 小时内审核，通过后预约上门取件",
            "寄回商品并填写物流单号",
            "仓库验收通过后 1–3 个工作日原路退款",
        ],
    }

    if order["status"] == "待付款":
        return {
            **base,
            "eligible": False,
            "type": "未付款",
            "verdict": "订单尚未付款，无法申请退货；可直接取消未付款订单。",
            "days_since_delivery": None,
        }
    if order["status"] in {"待发货", "已发货", "运输中", "派送中"}:
        return {
            **base,
            "eligible": False,
            "type": "未签收",
            "verdict": "商品尚未签收，暂不能申请退货。发货后可拒收，或签收后按七天无理由流程申请。",
            "days_since_delivery": None,
            "can_refuse": order["status"] in {"运输中", "派送中"},
        }
    if not delivered:
        return {
            **base,
            "eligible": False,
            "verdict": "订单缺少签收时间，需要人工核实。",
            "days_since_delivery": None,
        }

    days = max(0, (current - delivered).days)
    quality = any(word in (reason or "") for word in QUALITY_WORDS)
    base["days_since_delivery"] = days
    base["delivered_at"] = order.get("delivered_at_label")

    if days <= 7:
        return {
            **base,
            "eligible": True,
            "type": "七天无理由退货",
            "quality_issue": quality,
            "window": "签收次日起 7 个自然日内",
            "verdict": "仍在七天无理由退货期内，商品完好即可申请。",
            "refund_estimate": order["payable"],
            "refund_time": _business_days_text(3),
            "shipping_fee": "质量问题商家承担；无理由退货由用户承担（有运费险可理赔）",
            "conditions": [
                "商品及包装、配件、赠品完好",
                "数码产品未激活、未绑定个人账号",
                "耳机未拆封佩戴（质量问题除外）",
            ],
        }
    if quality and days <= 15:
        return {
            **base,
            "eligible": True,
            "type": "质量问题退换",
            "quality_issue": True,
            "window": "签收后 15 个自然日内",
            "verdict": "已超过七天无理由期限，但仍在质量问题退换期内，可申请检测后换货或退货。",
            "refund_estimate": order["payable"],
            "refund_time": _business_days_text(3),
            "shipping_fee": "质量问题往返运费由商家承担",
        }
    if days <= 15:
        return {
            **base,
            "eligible": False,
            "type": "七天无理由已过期",
            "quality_issue": False,
            "window": "签收次日起 7 个自然日内",
            "verdict": "已超过七天无理由退货期。若商品存在性能故障，可申请质量检测；若为无理由退货，目前无法受理。",
            "can_request_inspection": True,
        }
    return {
        **base,
        "eligible": False,
        "type": "保修期内售后",
        "quality_issue": quality,
        "window": "签收后 15 天质量问题退换 / 12–60 个月保修",
        "verdict": "已超过退换货期限，但商品仍在保修期内，可申请免费检测维修。",
        "can_request_inspection": True,
        "warranty_hint": "在订单详情提交维修申请，整机保修期以商品页为准。",
    }


def create_ticket(
    customer_id: str,
    session_id: str,
    subject: str,
    description: str = "",
    priority: str = "normal",
    order_id: str | None = None,
) -> dict[str, Any]:
    ticket_id = "TK" + uuid.uuid4().hex[:10].upper()
    created_at = now_local().isoformat()
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO tickets
            (id,session_id,customer_id,order_id,subject,description,priority,status,created_at)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                ticket_id,
                session_id,
                customer_id,
                order_id,
                subject[:120],
                description[:1000],
                priority,
                "open",
                created_at,
            ),
        )
    return {
        "ok": True,
        "ticket_id": ticket_id,
        "priority": priority,
        "status": "open",
        "queue": "售后专席" if priority in {"high", "urgent"} else "在线客服",
        "estimated_wait": "1–3 分钟" if priority != "urgent" else "30 秒内",
        "message": "已为你创建人工服务工单，对话上下文会一并转交。",
        "created_at": created_at,
    }


def get_member_profile(customer_id: str) -> dict[str, Any]:
    customer = get_customer(customer_id)
    if not customer:
        return {"ok": False, "error": "customer_not_found", "message": "未找到会员信息。"}
    benefits = {
        "普通会员": ["消费积分", "会员日优惠"],
        "白银会员": ["每月 1 张免邮券", "生日礼", "专属客服"],
        "黄金会员": ["每月 2 张免邮券", "生日双倍积分", "专属客服", "优先发货"],
        "黑金会员": ["不限次免邮", "生日礼包", "专属售后通道", "每年一次上门清洁"],
    }.get(customer["member_level"], [])
    return {
        "ok": True,
        "customer_id": customer_id,
        "name": customer["name"],
        "member_level": customer["member_level"],
        "points": customer["points"],
        "points_value": customer["points_value"],
        "benefits": benefits,
        "phone_masked": customer["phone_masked"],
        "message": f"你是{customer['member_level']}，当前有 {customer['points']} 积分，可抵扣约 ¥{customer['points_value']:.2f}。",
    }
