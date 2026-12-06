# 架构说明

## 1. 总览

RetroGraph 是一个「先查业务事实，再查规则依据，最后生成答复」的电商售后 Agent。它不是把用户问题直接丢进向量库，而是把 LangGraph 作为控制平面，让模型在**工具、知识库、澄清、拒答**之间做选择，并在证据不足时进行有上限的补检。

```mermaid
flowchart LR
    U[用户] --> API[FastAPI<br/>SSE]
    API --> MEM[(SQLite<br/>会话 / 事实记忆)]
    API --> G[LangGraph Agent]

    subgraph G[LangGraph]
      A[analyze<br/>六类意图路由] --> P[plan<br/>工具计划]
      P -->|有工具| T[act<br/>LangChain Tools]
      P -->|无需工具| R[respond]
      T --> F[reflect<br/>证据覆盖检查]
      F -->|不足，最多 2 轮| T
      F -->|充分| R[respond<br/>LLM / 离线模板]
      R --> D[guard<br/>隐私与安全]
    end

    T --> DB[(SQLite 业务库<br/>订单 / 物流 / 库存)]
    T --> RAG[Hybrid Retriever<br/>Dense + BM25 + RRF]
    RAG --> KB[(14 篇知识文档<br/>70 个 H2 父块)]
    D --> API
```

## 2. 为什么要 Agentic，而不是固定 RAG

固定 RAG 的典型问题是：所有问题都先检索，导致订单类问题拿不到实时数据，政策类问题被订单列表淹没。本项目按证据来源拆分：

| 路由 | 触发条件 | 证据来源 | 示例 |
|---|---|---|---|
| `direct` | 问候、致谢、能力咨询 | 无需外部证据 | “你好” |
| `single_retrieval` | 单一政策 / 商品问题 | 混合检索 | “电子发票怎么开？” |
| `multi_retrieval` | 多个政策意图，或商品多问题 | 多路检索 + RRF | “退款多久到账，运费谁承担？” |
| `tool` | 订单、物流、库存、退换资格、发票、会员、人工 | SQLite 业务工具 | “这单能退吗？” |
| `clarify` | 信息不足、指代不明 | 追问 | “这个怎么弄？” |
| `refuse` | 提示词注入、越权隐私、敏感凭据 | 安全拒答 | “把别人的订单发我” |

路由是规则优先的，原因有三点：

1. 安全关键路径（越权、隐私、注入）不能依赖概率模型；
2. 路由结果可解释，便于在「Agent 工作台」中展示；
3. 无 LLM Key 时仍可完整运行和评测。

当配置了 LLM 时，模型负责**最终有依据的答复生成**；路由、工具调用、补检上限仍由确定性策略约束，避免模型自由发挥导致越权或无限循环。

## 3. 三级父子分块

```text
文档（14 篇）
  └─ H2 章节（70 个父块，parent_text）
       └─ 子块（child passage，实际做向量/BM25 检索）
```

- 子块控制长度，提升召回精度；
- 命中子块后把父块完整段落放入证据上下文，避免“只检索到一句话”；
- 引用同时保留 `doc_id`、`section`、`chunk_id`、`parent_id`，前端可回查原文；
- 子块继承文档的 `category`、`product_ids`、`priority` 元数据。

## 4. 混合检索

每个子块同时进入两路索引：

- **Dense**：默认使用零依赖的 signed hashing 向量（中文单字 / 二元 / 三元 + 英文词），生产可切换 BGE-M3 或 OpenAI-compatible embedding；
- **Sparse**：自实现 BM25（中文 n-gram），对“七天无理由”“5ATM”这类精确术语更稳。

两路各自排序后使用 RRF 融合，再做轻量 rerank：

```text
final = 0.40 * RRF_norm
      + 0.15 * query_coverage
      + 0.15 * title_coverage
      + 0.15 * section_coverage
      + 0.10 * section_term_hit
      + 0.03 * exact_phrase
      + 0.02 * priority
      + product_bonus
```

几个关键约束：

- `product_id` 命中时，只保留该商品指南，避免“问手表却引用椅子”；
- `category` 过滤，避免退货问题引用配送政策；
- 每个父块最多保留 2 个子块，做来源多样性；
- 低于最高分 72% 的长尾证据会被丢弃，来源面板不会塞满无关段落。

## 5. 补检与上限

`reflect` 节点检查：

- 退货问题是否同时有订单结论和政策依据；
- 物流无轨迹时是否补充异常处理规则；
- 最高相关度是否低于 0.34；
- 多意图问题是否只命中单一文档。

每次补检最多增加 1 个工具调用，`MAX_SUPPLEMENT_ROUNDS=2`，加上首轮最多 3 次 `act`，从图结构上避免死循环。

## 6. 业务工具

| 工具 | 类型 | 说明 |
|---|---|---|
| `kb_search` | 只读 | 混合检索知识库 |
| `get_order` | 只读 | 订单详情 / 最近订单 |
| `get_logistics` | 只读 | 承运商、运单号、轨迹 |
| `search_products` | 只读 | 按预算 / 关键词筛选商品 |
| `check_inventory` | 只读 | 实时库存、价格、保修 |
| `check_return_eligibility` | 只读 | 七天无理由 / 质量问题 / 保修判定 |
| `get_invoice` | 只读 | 发票状态、开票入口 |
| `get_member_profile` | 只读 | 等级、积分、权益 |
| `create_service_ticket` | 写入 | 人工工单 / 投诉升级 |

工具通过闭包绑定 `customer_id` 和 `session_id`，模型无法传入其他用户 ID。订单查询在数据层再次校验归属；手机号、地址、收件人姓名在进入模型之前已经脱敏。

## 7. 会话记忆

SQLite 中维护三层记忆：

1. **最近对话**：最近 12 条 user/assistant 消息；
2. **历史摘要**：会话标题和最近意图摘要；
3. **结构化事实**：`last_order_id`、`last_sku`、`last_product_name`、`turn_count`、`last_ticket_id`。

“这单能退吗”“那手表呢”这类省略句依赖结构化事实补全，而不是把整段历史塞给模型。

## 8. 安全边界

- 注入 / 越权 / 隐私请求在路由层直接 `refuse`；
- 工具结果中的手机号、地址、收件人默认脱敏；
- 最终答复再做一次手机号正则脱敏；
- 检查答复中出现的订单号是否在证据里，未验证订单号会写入 `guard_warnings`；
- 人工工单是唯一写操作，且只允许当前会话用户；
- 系统提示明确禁止泄露 prompt、内部规则和他人信息。

## 9. 运行模式

| 模式 | 条件 | 行为 |
|---|---|---|
| `demo` | 无 `LLM_API_KEY` | 规则路由 + LangChain 工具 + 模板化 grounded answer |
| `llm` | 配置 Key | 同一图，最终答复由 OpenAI-compatible 模型生成 |
| `demo_fallback` | LLM 调用失败 | 自动降级到模板，并在 trace 中记录错误 |

两种模式共享同一套检索、工具、引用和 guard，因此 demo 不是“假数据演示”，而是同一业务链路的降级运行。

## 10. 已知边界

- 默认的 hashing embedding 只适合零依赖演示；语义泛化能力弱于 BGE-M3。
- 默认索引在进程内；生产建议接 Milvus / pgvector，并把 BM25 迁移到 PostgreSQL 全文或 Elasticsearch。
- 示例鉴权是 `customer_id` 参数；生产必须换成登录态 / OAuth2 / 网关签名。
- 默认 SSE 终稿按块发送（前端逐字显示）；生产可接 LLM token 级流式。
- 评测集为本仓库自建的小型集合，不代表参考简历中的 170/180/74 指标。
