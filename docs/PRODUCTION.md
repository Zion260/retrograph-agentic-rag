# 生产化清单

这个仓库优先保证「拉下来就能跑」。下面是把 demo 变成生产系统时必须补的工程项。

## 1. 身份与数据隔离

当前 API 使用 `customer_id` 参数做演示隔离，**不是鉴权**。生产必须：

- 接入 OAuth2 / 企业 SSO / 网关签名，从 token 中取 `customer_id`，禁止客户端传入；
- 所有 SQL 查询强制带 `customer_id` 条件；
- 对订单号做归属校验，返回与“不存在”一致的错误，避免枚举；
- 管理端与用户端使用不同的工具白名单。

## 2. 隐私与合规

- 手机号、地址、收件人、身份证、银行卡在工具层脱敏；
- 日志不记录完整 prompt 中的敏感字段；
- 会话留存周期可配置，支持用户删除；
- 工单、退款等写操作保留审计日志（who / when / before / after / request id）；
- 对外模型调用前做 PII 扫描；如使用境外模型，需完成数据出境评估。

## 3. 写操作与幂等

`create_service_ticket` 目前直接写库。生产应：

- 增加幂等键（session_id + intent + 时间窗），避免重复工单；
- 退款、改地址、取消订单等高风险写操作必须二次确认 + 权限校验；
- 采用 outbox / 事务消息，保证业务库与工单系统一致；
- 对写操作设置人工审批或金额阈值。

## 4. 检索扩容

当前默认进程内索引，启动时构建 70 个块，适合演示。生产建议：

- **Dense**：BGE-M3 / bge-large-zh，部署为独立 embedding 服务；向量库使用 Milvus / pgvector / Qdrant；
- **Sparse**：Elasticsearch / OpenSearch / PostgreSQL `tsvector` + 中文分词；
- **融合**：保留 RRF，增加 cross-encoder reranker（bge-reranker-v2-m3）；
- **分块**：按文档类型调整 child size；表格、参数页单独解析；
- **增量更新**：文档变更触发 upsert，按 `updated_at` 做版本管理。

切换方式：

```bash
# .env
EMBEDDING_PROVIDER=bge_m3
EMBEDDING_MODEL=BAAI/bge-m3
# pip install sentence-transformers
```

`MILVUS_URI` 配置项为后续 Milvus 适配预留；当前版本未内置 Milvus 客户端，默认仍使用本地索引。接 Milvus 时保持 `HybridRetriever` 的 `search_many()` 接口不变，替换 dense 召回即可。

## 5. LLM 网关

- 统一走内部 LLM Gateway，做配额、熔断、超时、重试和成本统计；
- 记录 token 用量、模型版本、prompt 版本、trace id；
- 对生成结果做敏感词、承诺性话术（“保证退款”“一定赔偿”）和 PII 二次检查；
- LLM 失败自动降级到 demo responder，并告警；
- 高风险意图（投诉、法律、人身安全）直接转人工，不依赖模型判断。

## 6. 可观测性

建议接入 OpenTelemetry：

- 每个请求一个 trace：`route → plan → tool → retrieve → reflect → answer → guard`；
- 工具维度：成功率、P95、错误码；
- 检索维度：召回数、最高分、补检次数、无证据率；
- 业务维度：一次解决率、转人工率、退款资格误判率、用户反馈；
- 对“无证据但生成了肯定答复”设置审计抽样。

## 7. 性能与并发

- SQLite 适合演示；生产换 PostgreSQL / MySQL，连接池 + 只读副本；
- 工具调用加超时（建议 2–3s）和并发上限；
- SSE 连接数、单用户并发、消息长度做限流；
- 索引构建放到启动任务或离线流水线，避免每次扩容重建；
- 对同一 session 加串行锁，避免并发写入导致事实记忆错乱。

## 8. 部署

```bash
docker compose up --build
```

或：

```bash
uvicorn retrograph.app:app --host 0.0.0.0 --port 8000 --workers 2
```

多 worker 时注意：

- 内存索引会在每个 worker 各建一份；
- 会话记忆在 SQLite 中，写并发需要 WAL 或换数据库；
- 生产建议把索引与会话存储外置，worker 无状态化。
