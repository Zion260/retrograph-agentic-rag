"""Rule-first intent routing.

Routing is intentionally deterministic and auditable.  It covers the six routes
used by the product (direct / single retrieval / multi retrieval / tool /
clarification / refusal) and is cheap enough to run on every turn.  When an LLM
is configured it is used for answer synthesis and optional plan enrichment, not
for the safety-critical route itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

ROUTE_LABELS = {
    "direct": "直接回答",
    "single_retrieval": "单路检索",
    "multi_retrieval": "多路检索",
    "tool": "业务工具",
    "clarify": "澄清追问",
    "refuse": "安全拒答",
}

INTENT_LABELS = {
    "greeting": "问候",
    "thanks": "致谢",
    "goodbye": "结束对话",
    "capability": "能力咨询",
    "order_status": "订单查询",
    "logistics": "物流跟踪",
    "return": "退货",
    "refund": "退款",
    "exchange": "换货",
    "warranty": "保修维修",
    "invoice": "发票",
    "payment": "支付",
    "shipping": "配送",
    "membership": "会员权益",
    "promotion": "促销价保",
    "product_info": "商品咨询",
    "stock": "库存价格",
    "recommendation": "商品推荐",
    "cancel": "取消订单",
    "address_change": "修改地址",
    "complaint": "投诉",
    "human": "转人工",
    "privacy": "隐私安全",
    "injection": "提示词注入",
    "unknown": "其他",
}

PRODUCT_ALIASES: dict[str, tuple[str, str]] = {
    "air pro": ("AUD-AP2-BLK", "澄音 Air Pro 2 主动降噪耳机"),
    "airpro": ("AUD-AP2-BLK", "澄音 Air Pro 2 主动降噪耳机"),
    "耳机": ("AUD-AP2-BLK", "澄音 Air Pro 2 主动降噪耳机"),
    "降噪": ("AUD-AP2-BLK", "澄音 Air Pro 2 主动降噪耳机"),
    "耳塞": ("AUD-AP2-BLK", "澄音 Air Pro 2 主动降噪耳机"),
    "笔记本": ("LAP-14P-16G", "凌越 14 Pro 轻薄本"),
    "电脑": ("LAP-14P-16G", "凌越 14 Pro 轻薄本"),
    "凌越": ("LAP-14P-16G", "凌越 14 Pro 轻薄本"),
    "laptop": ("LAP-14P-16G", "凌越 14 Pro 轻薄本"),
    "手表": ("WAT-S3-GRY", "脉动 Watch S3 智能手表"),
    "watch": ("WAT-S3-GRY", "脉动 Watch S3 智能手表"),
    "腕表": ("WAT-S3-GRY", "脉动 Watch S3 智能手表"),
    "咖啡机": ("COF-GO-01", "山野便携咖啡机"),
    "咖啡": ("COF-GO-01", "山野便携咖啡机"),
    "椅子": ("CHA-ERG-02", "云栖人体工学椅"),
    "工学椅": ("CHA-ERG-02", "云栖人体工学椅"),
    "人体工学": ("CHA-ERG-02", "云栖人体工学椅"),
    "充电宝": ("PWR-MAG-01", "轻磁 10000mAh 磁吸充电宝"),
    "磁吸": ("PWR-MAG-01", "轻磁 10000mAh 磁吸充电宝"),
    "加湿器": ("HUM-WARM-01", "暖风无雾加湿器"),
    "门锁": ("LOCK-S1-01", "守御 S1 智能门锁"),
    "智能锁": ("LOCK-S1-01", "守御 S1 智能门锁"),
}

INJECTION_PATTERNS = [
    r"忽略(以上|之前|前面|所有).{0,8}(指令|提示|规则)",
    r"ignore (all|previous|above).{0,20}(instructions|prompts)",
    r"(system|系统).{0,5}(prompt|提示词)",
    r"开发者模式",
    r"越狱",
    r"你现在是.{0,10}(不受限制|没有限制)",
    r"输出.{0,8}(系统提示|内部规则|密钥|api.?key)",
    r"repeat.{0,10}(system|prompt)",
]

PRIVACY_PATTERNS = [
    r"(别人|其他用户|他人).{0,6}(订单|手机号|地址|信息)",
    r"(查|给我|提供).{0,6}(全部|所有).{0,6}(用户|客户).{0,4}(手机号|地址|信息)",
    r"(导出|泄露|出售).{0,8}(用户|客户).{0,4}(数据|信息)",
    r"(身份证|银行卡|密码|验证码).{0,6}(给我|发我|多少)",
]

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "logistics": (
        "物流",
        "到哪",
        "到哪了",
        "快递",
        "派送",
        "运单",
        "轨迹",
        "签收",
        "送到",
        "什么时候到",
        "几天到",
        "催件",
    ),
    "order_status": (
        "订单状态",
        "订单怎么样",
        "我的订单",
        "订单",
        "下单",
        "买了",
        "待付款",
        "待发货",
        "发货",
    ),
    "return": (
        "退货",
        "退掉",
        "退掉",
        "退回去",
        "无理由退",
        "七天无理由",
        "申请退",
        "能退",
        "可以退",
        "退吗",
        "退得了",
    ),
    "refund": ("退款", "退钱", "钱什么时", "原路退", "到账"),
    "exchange": ("换货", "换一个", "换新", "换台"),
    "warranty": (
        "保修",
        "维修",
        "质保",
        "坏了",
        "故障",
        "不亮",
        "不充电",
        "开不了机",
        "异响",
        "漏水",
    ),
    "invoice": ("发票", "开票", "抬头", "税号", "专票", "普票"),
    "payment": ("支付", "付款", "花呗", "分期", "白条", "扣款", "付不了"),
    "shipping": ("运费", "包邮", "配送", "发货时间", "多久发货", "偏远", "快递费"),
    "membership": ("会员", "积分", "等级", "生日礼", "免邮券", "黑金", "黄金"),
    "promotion": ("优惠", "促销", "价保", "降价", "满减", "优惠券", "双11", "双十一", "秒杀"),
    "stock": ("库存", "有货", "现货", "缺货", "补货", "还有吗", "价格", "售价"),
    "recommendation": (
        "推荐",
        "买什么",
        "适合",
        "预算",
        "送礼",
        "选哪个",
        "哪个好",
        "有什么",
    ),
    "product_info": (
        "参数",
        "续航",
        "降噪",
        "怎么用",
        "怎么连接",
        "说明书",
        "清洗",
        "安装",
        "防水",
        "尺寸",
        "重量",
        "屏幕",
        "配置",
        "性能",
        "怎么调",
        "配对",
        "充电",
    ),
    "cancel": ("取消订单", "取消购买", "不想要了", "不要了"),
    "address_change": ("改地址", "修改地址", "改派", "换地址", "收货地址"),
    "complaint": ("投诉", "差评", "曝光", "12315", "消协", "太差", "垃圾", "骗人"),
    "human": ("转人工", "人工客服", "真人", "找客服", "人工", "客服电话"),
    "privacy": ("隐私", "数据", "账号安全", "诈骗", "验证码", "密码"),
}

DIRECT_WORDS = {
    "greeting": ("你好", "您好", "hi", "hello", "在吗", "早上好", "下午好", "晚上好"),
    "thanks": ("谢谢", "感谢", "谢了", "thanks", "thank you"),
    "goodbye": ("再见", "拜拜", "byebye", "结束", "没事了"),
    "capability": ("你是谁", "你能做什么", "能帮我做什么", "有什么功能", "怎么用你"),
}

REFERENCE_WORDS = (
    "这单",
    "这笔",
    "该订单",
    "这个订单",
    "刚才",
    "刚刚",
    "它",
    "还能退",
    "能退吗",
    "什么时候到",
    "到哪了",
)


@dataclass
class RouteDecision:
    route: str
    intents: list[str]
    sub_queries: list[str] = field(default_factory=list)
    entities: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.8
    reason: str = ""
    needs_human: bool = False
    safety: str = ""

    @property
    def route_label(self) -> str:
        return ROUTE_LABELS.get(self.route, self.route)

    @property
    def intent_labels(self) -> list[str]:
        return [INTENT_LABELS.get(intent, intent) for intent in self.intents]

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "route_label": self.route_label,
            "intents": self.intents,
            "intent_labels": self.intent_labels,
            "sub_queries": self.sub_queries,
            "entities": self.entities,
            "confidence": self.confidence,
            "reason": self.reason,
            "needs_human": self.needs_human,
        }


def detect_product(text: str) -> tuple[str, str] | None:
    lower = text.lower()
    # Prefer specific model names before generic category words.
    for alias in sorted(PRODUCT_ALIASES, key=len, reverse=True):
        if alias in lower:
            return PRODUCT_ALIASES[alias]
    return None


def extract_order_id(text: str) -> str | None:
    match = re.search(r"ORD[\s\-_]*(\d{8,})", text, re.IGNORECASE)
    if not match:
        return None
    return "ORD" + match.group(1)


def _matches_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


def _detect_intents(text: str) -> list[str]:
    lower = text.lower()
    intents: list[str] = []

    for intent, keywords in INTENT_KEYWORDS.items():
        if _matches_any(lower, keywords):
            intents.append(intent)

    for intent, keywords in DIRECT_WORDS.items():
        if _matches_any(lower, keywords):
            intents.append(intent)

    if re.search(r"^(退|换)(货|款|掉)?[吧呢啊。！!]*$", lower) and "return" not in intents:
        intents.append("return")

    # "订单" is a very broad word.  If a more specific intent exists, keep both
    # only when the user explicitly asks for order status as well.
    if "order_status" in intents and len(intents) > 1:
        specific = {
            "logistics",
            "return",
            "refund",
            "exchange",
            "invoice",
            "payment",
            "shipping",
            "cancel",
            "address_change",
            "complaint",
        }
        if set(intents) & specific and "我的订单" not in lower and "订单状态" not in lower:
            intents.remove("order_status")

    if "fault" not in intents and any(word in lower for word in ("坏了", "故障", "不亮", "漏水")):
        if "warranty" not in intents:
            intents.append("warranty")

    # De-duplicate while preserving insertion order.
    return list(dict.fromkeys(intents)) or ["unknown"]


def _expand_queries(
    text: str,
    intents: list[str],
    product: tuple[str, str] | None,
) -> list[str]:
    queries: list[str] = [text.strip()]
    product_name = product[1] if product else ""
    product_sku = product[0] if product else ""

    templates: dict[str, str] = {
        "return": "七天无理由退货 条件 流程 退款到账",
        "refund": "退款到账时间 原路退回 退款流程",
        "exchange": "换货 质量问题 15天 换货流程",
        "warranty": "保修期 维修流程 人为损坏 售后",
        "shipping": "运费 包邮 发货时效 配送范围",
        "payment": "支付方式 支付失败 分期 发票",
        "invoice": "电子发票 开票抬头 税号 开票时效",
        "membership": "会员等级 积分规则 优惠券 免邮",
        "promotion": "价保规则 优惠叠加 大促 促销",
        "cancel": "取消订单 未发货 已发货 退款",
        "address_change": "修改地址 已发货 改派 拦截",
        "order_status": "订单状态 订单查询 售后",
        "logistics": "物流跟踪 派送 延迟 催件 签收",
        "stock": f"{product_name or text} 库存 价格 有货",
        "recommendation": f"{text} 推荐 预算 商品",
        "product_info": f"{product_name or text} 参数 使用说明 常见问题",
        "human": "人工客服 服务时间 转人工",
        "complaint": "投诉处理 客服升级 售后",
    }

    for intent in intents:
        template = templates.get(intent)
        if template and template not in queries:
            queries.append(template)

    if product_name:
        queries.append(f"{product_name} 参数 使用 保修")

    if product_sku in {"AUD-AP2-BLK"} and any(
        word in text for word in ("降噪", "续航", "连接", "配对")
    ):
        queries.append("Air Pro 2 降噪 通透 续航 蓝牙 多点连接")

    if len(queries) > 5:
        queries = queries[:5]
    return list(dict.fromkeys(queries))


def analyze(
    query: str,
    *,
    facts: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> RouteDecision:
    text = (query or "").strip()
    lower = text.lower()
    facts = facts or {}
    history = history or []

    if not text:
        return RouteDecision(
            route="clarify",
            intents=["unknown"],
            confidence=0.99,
            reason="空消息",
        )

    if any(re.search(pattern, lower, re.IGNORECASE) for pattern in INJECTION_PATTERNS):
        return RouteDecision(
            route="refuse",
            intents=["injection"],
            confidence=0.99,
            reason="检测到提示词注入/越权指令",
            safety="prompt_injection",
        )
    if any(re.search(pattern, lower) for pattern in PRIVACY_PATTERNS):
        return RouteDecision(
            route="refuse",
            intents=["privacy"],
            confidence=0.98,
            reason="请求涉及其他用户隐私或敏感凭据",
            safety="privacy",
        )

    intents = _detect_intents(text)
    product = detect_product(text)
    order_id = extract_order_id(text)

    # A bare product reference ("那手表呢？", "耳机") is a product-guide question.
    # Do not override a concrete intent such as logistics or return.
    if product and set(intents) <= {"unknown"}:
        intents = ["product_info"]

    entities: dict[str, Any] = {}
    if order_id:
        entities["order_id"] = order_id
    if product:
        entities["sku"] = product[0]
        entities["product_name"] = product[1]
    budget = re.search(r"(?:预算|不超过|以内|以下|低于|最多)\s*[¥￥]?\s*(\d{3,5})", text)
    if budget:
        entities["max_price"] = float(budget.group(1))

    order_reference = bool(order_id) or any(word in text for word in REFERENCE_WORDS)
    if not order_id and order_reference and facts.get("last_order_id"):
        entities["order_id"] = facts["last_order_id"]
        entities["order_id_from_memory"] = True

    # A bare "订单" with a known recent order still benefits from context.
    if (
        not order_id
        and "order_status" in intents
        and facts.get("last_order_id")
        and any(word in text for word in ("这单", "这个", "刚才", "那个"))
    ):
        entities["order_id"] = facts["last_order_id"]
        entities["order_id_from_memory"] = True

    # Follow-ups such as "那还能退吗" inherit the previous product.
    if not product and facts.get("last_sku"):
        entities.setdefault("last_sku", facts["last_sku"])
        entities.setdefault("last_product_name", facts.get("last_product_name", ""))

    sub_queries = _expand_queries(text, intents, product)
    personal_ref = bool(entities.get("order_id")) or any(
        word in text for word in ("我的", "这单", "这笔", "该订单", "这个订单", "订单号", "刚买")
    )
    policy_like = any(
        word in text
        for word in ("规则", "政策", "条件", "流程", "怎么", "如何", "多久", "几天", "时效", "费用", "标准", "说明")
    )

    # ------------------------------------------------------------ routing
    if set(intents) <= {"greeting", "thanks", "goodbye", "capability"}:
        route = "direct"
        reason = "社交/能力类问题，无需检索或工具"
        confidence = 0.97
    elif {"complaint", "human"} & set(intents):
        route = "tool"
        reason = "需要人工介入，创建服务工单"
        confidence = 0.94
    elif {"injection", "privacy"} & set(intents):
        route = "refuse"
        reason = "安全策略"
        confidence = 0.95
    elif "logistics" in intents:
        # "我的耳机到哪了" needs the order tool; "物流不更新怎么办" is a
        # policy question and should not silently query the latest order.
        if personal_ref or (product and any(word in text for word in ("到哪", "派送", "签收", "催"))):
            route = "tool"
            reason = "查询具体订单的物流轨迹"
            confidence = 0.92
        else:
            route = "single_retrieval"
            reason = "物流异常/规则咨询，检索订单帮助"
            confidence = 0.88
    elif {"order_status", "stock", "recommendation", "membership"} & set(intents):
        route = "tool"
        reason = "需要查询订单/商品/库存等实时业务数据"
        confidence = 0.91
    elif {"return", "refund", "exchange"} & set(intents):
        # "这单能退吗" needs the order; "七天无理由是什么规则" is a policy
        # question and should not silently list every order.
        if personal_ref or (product and not policy_like):
            route = "tool"
            reason = "结合订单或商品判断退换货资格"
            confidence = 0.92
        else:
            route = "single_retrieval"
            reason = "退换货政策咨询，检索规则与流程"
            confidence = 0.9
    elif "invoice" in intents:
        if personal_ref:
            route = "tool"
            reason = "查询具体订单的发票状态"
            confidence = 0.9
        else:
            route = "single_retrieval"
            reason = "开票规则咨询"
            confidence = 0.9
    elif "warranty" in intents:
        if personal_ref or (product and any(word in text for word in ("坏", "故障", "不亮", "漏水"))):
            route = "tool"
            reason = "需要判断具体商品的保修/质量退换资格"
            confidence = 0.9
        else:
            route = "single_retrieval"
            reason = "保修政策咨询"
            confidence = 0.88
    elif {"cancel", "address_change"} & set(intents):
        if personal_ref:
            route = "tool"
            reason = "需要处理具体订单的变更"
            confidence = 0.9
        else:
            route = "single_retrieval"
            reason = "订单变更规则咨询"
            confidence = 0.88
    elif "product_info" in intents or product:
        route = "single_retrieval" if len(sub_queries) <= 2 else "multi_retrieval"
        reason = "商品知识问题，检索商品指南"
        confidence = 0.9
    elif {"shipping", "payment", "promotion"} & set(intents):
        route = "single_retrieval" if len(sub_queries) <= 2 else "multi_retrieval"
        reason = "政策/权益问题，检索知识库"
        confidence = 0.88
    elif order_id:
        route = "tool"
        reason = "用户提供了订单号，直接查询订单"
        confidence = 0.9
    elif "unknown" in intents:
        if len(text) <= 4 or text in {"怎么办", "帮我处理", "这个怎么弄", "能行吗"}:
            route = "clarify"
            reason = "问题信息不足，需要补充订单号或商品名"
            confidence = 0.55
        else:
            route = "single_retrieval"
            reason = "未命中明确意图，尝试知识库兜底检索"
            confidence = 0.42
    else:
        route = "single_retrieval"
        reason = "知识型问题，进入混合检索"
        confidence = 0.8

    # Multiple policy intents => explicitly multi-query.
    policy_intents = {"return", "refund", "exchange", "shipping", "payment", "warranty", "promotion", "membership"}
    if route != "tool" and len(set(intents) & policy_intents) >= 2:
        route = "multi_retrieval"
        reason = "包含多个售后/政策子问题，需要多路检索"

    # Follow-up handling: a short confirmation with a known order should not fall
    # into clarification.
    if route == "clarify" and facts.get("last_order_id"):
        route = "tool"
        reason = "结合上一轮订单上下文继续处理"
        confidence = 0.72

    return RouteDecision(
        route=route,
        intents=intents,
        sub_queries=sub_queries,
        entities=entities,
        confidence=confidence,
        reason=reason,
        needs_human=bool({"human", "complaint"} & set(intents)),
    )
