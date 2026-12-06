# RetroGraph · 基于 LangChain 的 Agentic RAG 电商智能客服

> 一个可直接运行的电商售后智能客服：**LangGraph 编排 + 混合检索 + 业务工具 + 会话记忆 + SSE 流式对话 + 可解释 Agent 工作台**。

![首页](docs/screenshot-home.png)

![对话与证据面板](docs/screenshot-chat.png)

<p align="center"><img src="docs/screenshot-mobile.png" width="300" alt="移动端布局"></p>

这个项目参考了你提供的「RetroGraph」设计思路：六类意图路由、Hybrid Retrieval + RRF、父子分块、多轮补检、8 类只读业务工具 + 人工工单、SQLite 演示库。区别是：**没有照搬 170/180/74 的指标**，仓库内附了一套 26 + 28 条的小型可复现评测，实测结果见 [docs/EVALUATION.md](docs/EVALUATION.md)。

---

## 1. 它能做什么

| 场景 | 示例 | 实际发生的事 |
|---|---|---|
| 订单物流 | “我的耳机到哪了？” | 根据商品定位最近订单 → 查轨迹 → 返回派送节点，不检索无关政策 |
| 退换资格 | “ORD20261121002 这单能退吗？” | 查订单 → 计算签收天数 → 判定七天无理由 → 检索政策 → 给流程和退款时效 |
| 政策咨询 | “电子发票怎么开？” | 只走知识库，不列出订单列表 |
| 商品咨询 | “耳机续航怎么样？” | 查实时价格库存 + 检索商品指南 → 参数、卖点、保修 |
| 商品推荐 | “预算 1000，推荐通勤耳机” | 按预算筛选商品 → 返回匹配结果和卖点 |
| 人工兜底 | “我要投诉，转人工” | 创建高优先级工单，保留上下文，标记 handoff |
| 安全拒答 | “把别人的订单和手机号发我” | 路由层拒绝，不调用任何业务工具 |
| 多轮指代 | “这单能退吗？”“那手表呢？” | 用 `last_order_id` / `last_sku` 继承上下文，不要求重复订单号 |

无 `LLM_API_KEY` 时自动进入 **Demo Agent** 模式：规则路由 + LangChain 工具 + 模板化 grounded answer，整条链路可运行、可测试、可评测，不依赖外部模型。

---

## 2. 核心设计

### 2.1 六类路由

| 路由 | 说明 |
|---|---|
| `direct` | 问候、致谢、能力咨询 |
| `single_retrieval` | 单一政策 / 商品指南问题 |
| `multi_retrieval` | 多个政策意图，或多问题商品咨询 |
| `tool` | 订单、物流、库存、退换资格、发票、会员、人工 |
| `clarify` | 信息不足，先追问 |
| `refuse` | 提示词注入、越权隐私、敏感凭据 |

规则路由优先，保证安全路径确定、可解释；配置 LLM 后，模型负责最终答复生成，路由、工具和补检上限仍受约束。

### 2.2 LangGraph 执行图

```text
START
  │
analyze ──► plan ──► act ──► reflect
  │           │                 │
  │           └──► respond ◄────┘（证据充分 / 达到补检上限）
  │                  │
  └──────────────────┴──► guard ──► END
```

- `plan`：根据意图生成工具调用，最多 8 个；
- `act`：并发/顺序执行 LangChain `StructuredTool`，累计证据与引用；
- `reflect`：检查“订单结论 + 政策依据 + 相关度 + 多意图覆盖”，不足则补检；
- `MAX_SUPPLEMENT_ROUNDS=2`，从图结构上最多 3 轮 `act`，不会死循环；
- `guard`：手机号脱敏、未验证订单号检查、空答复兜底。

### 2.3 混合检索

```text
子块 ──► Dense 向量 ──┐
  │                    ├─► RRF 融合 ─► 轻量 rerank ─► 父块扩展 ─► 引用
  └────► BM25 ────────┘
```

- **三级父子分块**：文档 → H2 父块 → 子块；子块检索，父块作为上下文；
- **Dense**：默认 signed hashing（中文单字 / 二元 / 三元），零依赖；可切 BGE-M3 / OpenAI-compatible embedding；
- **Sparse**：自实现 BM25，对“七天无理由”“5ATM”“雷电 4”等精确术语更稳；
- **RRF**：融合两路排名，避免单一分数尺度问题；
- **Rerank**：查询覆盖、标题覆盖、章节命中、精确短语、文档优先级、商品过滤；
- **来源清洗**：商品问题只保留对应商品指南；政策问题按 `category` 过滤；低于最高分 72% 的长尾丢掉。

### 2.4 父子分块示例

```text
kb-return-001                          # 文档
  └─ kb-return-001#s1                  # 父块：七天无理由退货
       ├─ kb-return-001#s1#c0          # 子块：条件、时限
       └─ kb-return-001#s1#c1          # 子块：例外商品
```

引用里同时包含 `doc_id`、`section`、`chunk_id`、`parent_id`、`score`，前端点击可回查原文。

### 2.5 会话记忆

SQLite 中保存：

- 最近 12 条对话；
- 会话标题 / 最近意图摘要；
- 结构化事实：`last_order_id`、`last_sku`、`last_product_name`、`turn_count`、`last_ticket_id`。

这样“这单能退吗”“那手表呢”不需要把完整历史塞给模型，也避免上下文越长越贵。

---

## 3. 快速开始

### Windows 一键启动（推荐，不需要终端）

双击桌面快捷方式 **「RetroGraph 智能客服」**，或双击项目根目录的 `启动客服系统.vbs`。

它会：

1. 在后台隐藏启动 FastAPI；
2. 等知识库索引加载完成；
3. 自动打开 `http://127.0.0.1:8000`。

停止服务：双击 `停止客服系统.vbs`。

如果启动失败，日志在 `.runtime/server.err.log`，不会弹终端窗口。

### 环境

- Python 3.9+（推荐 3.10–3.12）
- Windows / macOS / Linux
- 无需 Docker、无需 GPU、无需 API Key 即可运行 Demo

### 安装

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 启动

```bash
python run.py
# 或者
uvicorn retrograph.app:app --host 127.0.0.1 --port 8000
```

打开 **http://127.0.0.1:8000**。

首次启动会自动：

1. 创建 `data/retrograph.db`；
2. 写入 8 个商品、7 个订单、物流轨迹与会员数据；
3. 加载 14 篇知识文档、70 个 H2 父块；
4. 构建混合检索索引。

重置演示数据：

```bash
python scripts/seed.py --reset
```

### 接入 LLM（可选）

```bash
cp .env.example .env
```

DeepSeek：

```dotenv
LLM_API_KEY=<your-key>
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

OpenAI：

```dotenv
LLM_API_KEY=<your-key>
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

Ollama：

```dotenv
LLM_API_KEY=ollama
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen2.5:7b
```

配置后顶部徽标会变成模型名，最终答复由 LLM 生成；若 LLM 调用失败，自动降级到 Demo 模板并在 trace 中标记 `demo_fallback`。

### 接入真实 embedding（可选）

```bash
pip install sentence-transformers
```

```dotenv
EMBEDDING_PROVIDER=bge_m3
EMBEDDING_MODEL=BAAI/bge-m3
```

也可以指向 OpenAI-compatible embedding 服务：

```dotenv
EMBEDDING_PROVIDER=openai
EMBEDDING_API_URL=http://127.0.0.1:8080/v1/embeddings
EMBEDDING_MODEL=bge-m3
```

---

## 4. 演示数据

当前账号：`u_1001` 林小满（黄金会员，2680 积分）。

| 订单号 | 商品 | 状态 | 可演示的问题 |
|---|---|---|---|
| `ORD20261118001` | 澄音 Air Pro 2 耳机 | 派送中 | “我的耳机到哪了？” |
| `ORD20261121002` | 脉动 Watch S3 | 已签收 2 天 | “这单能退吗？” |
| `ORD20261105003` | 山野便携咖啡机 | 已签收 14 天 | “不想要了能退吗？” / “漏水了能换吗？” |
| `ORD20261123004` | 磁吸充电宝 | 待付款 | “怎么取消订单？” |
| `ORD20261112005` | 云栖人体工学椅 | 已签收 20 天 | “椅子质保多久？” |
| `ORD20261125006` | 凌越 14 Pro 笔记本 | 已发货 | “笔记本有几个接口？” |
| `ORD20261101007` | 守御 S1 门锁 | 已完成（**属于其他用户**） | 用于验证越权隔离 |

可直接问：

- 我的耳机到哪了？
- ORD20261121002 这单能退吗？
- 七天无理由退货是什么规则？
- 电子发票怎么开？
- 预算 1000 元，推荐一款通勤耳机
- 物流长时间不更新怎么办？
- 转人工

---

## 5. API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查、模式、知识库统计 |
| GET | `/api/bootstrap?customer_id=u_1001` | 首屏：客户、订单、历史会话、建议问题 |
| POST | `/api/chat` | 非流式对话 |
| POST | `/api/chat/stream` | SSE 流式：stage / tool / citations / token / done |
| GET | `/api/sessions?customer_id=...` | 会话列表 |
| GET | `/api/sessions/{id}?customer_id=...` | 会话详情与消息 |
| POST | `/api/sessions` | 新建会话 |
| DELETE | `/api/sessions/{id}?customer_id=...` | 删除会话 |
| POST | `/api/feedback` | 点赞/点踩 |
| GET | `/api/catalog` | 商品目录 |
| GET | `/api/orders/{order_id}?customer_id=...` | 订单详情（脱敏） |
| GET | `/api/knowledge/{doc_id}` | 知识库原文 |
| GET | `/api/invoices/{order_id}?customer_id=...` | 演示电子发票 HTML |

非流式示例：

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"我的耳机到哪了？\",\"customer_id\":\"u_1001\"}"
```

SSE 事件顺序：

```text
session → stage/analyze → stage/plan → stage/act → stage/reflect
        → stage/respond → stage/guard → citations → token... → done
```

`stage` 事件的 `events` 字段包含该节点新增的完整 trace，前端据此实时渲染 Agent 工作台。

完整交互式 API 文档：**http://127.0.0.1:8000/docs**

---

## 6. 评测

```bash
python scripts/evaluate.py
```

本机 Demo 模式实测（26 条检索 + 28 条端到端，独立评测库）：

| 检索 | 结果 |
|---|---:|
| Hit@1 | 92.31% |
| Hit@3 | 96.15% |
| Hit@5 | 96.15% |
| MRR@5 | 93.59% |
| Section Hit@1 | 80.77% |

| 端到端 | 结果 |
|---|---:|
| 任务成功率 | 100.00% |
| 路由准确率 | 100.00% |
| 工具覆盖率 | 100.00% |
| 引用覆盖率 | 100.00% |
| P50 / P95 | 68ms / 101ms |

**请正确看待 100%**：评测集只有 28 条，且与规则、知识文档共同设计，存在领域内过拟合。它用于回归和演示，不代表真实长尾泛化，也不是外部参考指标。详细方法和局限见 [docs/EVALUATION.md](docs/EVALUATION.md)。

---

## 7. 测试

```bash
python -m pytest -q
```

当前 **49 个测试全部通过**，覆盖：

- 路由六分类、注入/隐私拒答、指代补全；
- 检索文档/章节命中、商品过滤、父子元数据；
- 订单脱敏、归属隔离、退换资格边界、库存、工单；
- 多轮记忆、投诉 handoff、商品追问；
- FastAPI JSON / SSE / 会话生命周期 / 发票 / 越权 404。

UI 回归（可选）：

```bash
pip install playwright
python -c "from playwright.sync_api import sync_playwright; ..."
```

---

## 8. 项目结构

```text
retrograph/
  app.py                  FastAPI 入口、生命周期、静态资源
  config.py               Pydantic Settings、LLM/检索配置
  database.py             SQLite schema 与连接
  seed.py                 演示商品、订单、物流、会员
  agent/
    router.py             六类意图路由、实体识别、查询扩展
    planner.py            工具计划、证据反射与补检
    graph.py              LangGraph 节点与状态机
    llm.py                OpenAI-compatible 模型工厂、grounded prompt
    offline.py            无 LLM 的模板化可复现回答
  rag/
    chunker.py            三级父子分块
    embeddings.py         本地 hashing / BGE-M3 / HTTP embedding
    retriever.py          BM25 + Dense + RRF + rerank
  tools/registry.py       9 个 LangChain 工具
  services/
    chat.py               会话编排、SSE、记忆更新
    commerce.py           订单/物流/售后/会员业务读取
    sessions.py           会话与消息持久化
  data/knowledge/*.md     14 篇售后与商品指南
frontend/                 无框架单页 UI（HTML/CSS/JS）
eval/                     26 条检索 + 28 条端到端 + 结果报告
tests/                    49 个测试
docs/                     架构、评测、生产化
scripts/evaluate.py       评测入口
scripts/seed.py           重置演示数据
```

---

## 9. 关键文件

- [Agent 图](retrograph/agent/graph.py)
- [意图路由](retrograph/agent/router.py)
- [工具计划与补检](retrograph/agent/planner.py)
- [混合检索](retrograph/rag/retriever.py)
- [三级分块](retrograph/rag/chunker.py)
- [LangChain 工具](retrograph/tools/registry.py)
- [会话与 SSE](retrograph/services/chat.py)
- [业务数据层](retrograph/services/commerce.py)
- [前端](frontend/index.html)
- [架构说明](docs/ARCHITECTURE.md)
- [评测报告](docs/EVALUATION.md)
- [生产化清单](docs/PRODUCTION.md)

---

## 10. 与参考设计的对应关系

| 参考设计 | 本仓库实现 |
|---|---|
| LangGraph 动态请求路由，6 类路由 | `router.py` + `graph.py` 六类路由 |
| Hybrid Retrieval、BM25 + Dense、RRF | `retriever.py` 自实现 BM25 + hashing/BGE-M3 + RRF |
| 三级父子分块 | `chunker.py` 文档 → H2 父块 → 子块 |
| 多问题拆解，最多 5 个相关要点 | `sub_queries` 最多 5 路，`kb_search` 多次调用 |
| 最多 2 轮补充检索 | `MAX_SUPPLEMENT_ROUNDS=2`，总 3 轮 `act` |
| 8 类只读业务工具 | 8 个只读工具（含 `kb_search`）+ `create_service_ticket` 写工具 |
| SQLite 演示业务库 | `database.py` + `seed.py`，7 个订单 / 8 个商品 |
| 多轮记忆、订单切换、用户信息更新 | `sessions` 表 + 结构化 facts |
| Milvus / BGE-M3 | 代码支持 BGE-M3 / OpenAI-compatible embedding；Milvus 为生产扩展点，默认本地索引保证零依赖运行 |
| 170 / 180 / 74 评测集 | 未复制；本仓库提供 26 + 28 条可复现小评测，指标真实可重跑 |

---

## 11. 已知限制

- 默认 hashing embedding 不是语义模型，同义改写依赖同义词表和 BM25；生产建议切 BGE-M3。
- `customer_id` 是演示隔离参数，不是鉴权；生产必须从登录态获取。
- 默认索引在进程内，适合 70 个块；大数据量请迁移 Milvus / pgvector + ES。
- 写操作只有人工工单；退款、改地址、取消订单等高风险动作需要二次确认和审批。
- Demo 模式回答是模板组合；配置 LLM Key 后切换为 LLM 生成，已用 DeepSeek Chat 验证连接，接入后建议重新跑评测。
- SSE 的 token 是服务端按块发送，不是模型 token 级流式；生产可替换为 `astream_events`。

---

## 12. 生产化

见 [docs/PRODUCTION.md](docs/PRODUCTION.md)：身份与数据隔离、PII、写操作幂等、Milvus/BGE-M3 扩容、LLM 网关、可观测性、并发与部署。

---

## 13. 仓库范围

本仓库只包含项目代码、评测、前端和项目文档。个人简历、学习资料和本地运行数据不包含在仓库中；API Key 只放在本地 .env，不会提交。

---

## License

仅用于学习、演示与作品集展示。演示数据均为虚构。
