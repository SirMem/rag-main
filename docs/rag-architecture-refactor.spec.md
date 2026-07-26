# RAG 知识系统架构重构 Spec

## Problem Statement

当前 RAG 知识系统的后端实现集中在单一的 `backend/` 文件夹中。HTTP 路由、Agent 编排、RAG 检索、文档解析、Embedding、Milvus、PostgreSQL、Redis 和认证逻辑之间存在直接耦合，导致以下问题：

- HTTP 路由直接操作数据库、缓存、Milvus、文件系统和文档处理逻辑。
- RAG 流程分散在多个模块，调用方需要了解 Dense/Sparse 检索、RRF、Rerank、Auto-merging 和 trace 的内部细节。
- `ConversationStorage`、`tools.py` 和 `agent.py` 同时承担多个不同职责。
- HTTP DTO、领域模型和 SQLAlchemy ORM 模型没有清晰分离。
- 文档加载、三级分块、Embedding 和入库编排混在一起。
- 请求级 RAG trace、事件队列和工具调用预算使用进程级全局变量，在并发请求下存在状态串扰风险。
- import 时创建基础设施 adapter 和 Agent 全局实例，降低测试性，并使启动、配置和多实例部署更难控制。

本次工作是一次**保持行为兼容的架构重构**，目标是提高 module 的 depth、调用方的 leverage、维护时的 locality，并在真实变化点建立清晰 seam。它不是一次检索策略、模型、数据格式或 HTTP 契约的重写。

## Solution

将后端重构为五个职责明确的顶层包：

```text
src/
├── api/
├── core/
├── infrastructure/
├── models/
└── etl/
```

### `api`

作为 HTTP adapter，负责路由、鉴权依赖、请求响应转换和 SSE 协议适配。它只调用 `core` module，不直接创建或调用数据库、Redis、Milvus、Embedding、Rerank 或文件处理 adapter。

### `core`

承载身份、会话、聊天、知识库和 RAG 核心业务 module。RAG 检索、查询扩展、重排、Auto-merging 和 trace 被封装在一个对外 interface 较小的 RAG module 中。

### `infrastructure`

承载 PostgreSQL、SQLAlchemy ORM、Redis、Milvus、BM25 状态、Rerank HTTP、LLM provider 和具体文件解析 adapter。它们实现 `core` 或 ETL 所需的 ports，不向上泄漏技术类型。

### `models`

承载领域模型、值对象和领域错误。HTTP DTO 放在 `api`，SQLAlchemy ORM 模型放在 `infrastructure`，不把所有类型混入一个 models 包。

### `etl`

承载文档加载、清洗、三级分块、chunk ID 生成、Dense/Sparse embedding 处理和知识库入库管线。它不依赖 FastAPI 或 HTTP 请求对象。

## User Stories

1. 作为系统维护者，我希望按照 `api`、`core`、`infrastructure`、`models`、`etl` 定位代码，以便快速理解后端结构。
2. 作为 API 调用方，我希望现有认证、聊天、会话和文档接口保持不变，以便前端无需因架构重构修改。
3. 作为聊天用户，我希望非流式聊天的回答行为保持兼容，以便已有使用方式不受影响。
4. 作为聊天用户，我希望流式回答继续使用 SSE，以便继续获得逐步内容输出。
5. 作为聊天用户，我希望 `content`、`rag_step`、`trace`、`error` 和 `[DONE]` 事件保持原有格式，以便前端状态机继续工作。
6. 作为聊天用户，我希望检索过程仍能实时展示，以便减少等待时的不确定感。
7. 作为知识库管理员，我希望文档上传接口保持兼容，以便继续上传 PDF、Word 和 Excel 文档。
8. 作为知识库管理员，我希望重复上传同名文档时仍能清理旧数据并写入新数据，以便知识库不会产生重复内容。
9. 作为知识库管理员，我希望删除文档时仍能同步清理 Milvus、父级分块和 BM25 统计，以便不同存储中的知识库状态保持一致。
10. 作为知识库管理员，我希望文档解析仍然生成 L1、L2、L3 三级分块，以便检索行为保持稳定。
11. 作为知识库管理员，我希望 chunk ID 生成规则保持不变，以便已有父子块关系和向量元数据继续有效。
12. 作为知识库用户，我希望检索仍然使用 Dense + BM25 Sparse 双路召回，以便兼顾语义匹配和关键词匹配。
13. 作为知识库用户，我希望两路召回仍通过 Milvus Hybrid Search 和 RRF 融合，以便检索排序行为保持兼容。
14. 作为知识库用户，我希望已有的 Rerank 配置继续生效，以便在启用外部重排服务时继续使用二阶段重排。
15. 作为知识库用户，我希望 Rerank 失败时仍能降级返回召回结果，以便外部重排服务故障不会让问答完全不可用。
16. 作为知识库用户，我希望 Auto-merging 仍能根据 L3 子块召回结果合并到父级上下文，以便回答拥有更完整的上下文。
17. 作为知识库用户，我希望 Step-back 和 HyDE 查询扩展行为保持兼容，以便现有复杂问题处理流程不被改变。
18. 作为系统维护者，我希望 RAG 检索复杂性隐藏在 RAG module 内，以便聊天 module 不需要了解 Milvus、BM25、Rerank 和父块存储的细节。
19. 作为系统维护者，我希望聊天 module 可以通过一个稳定的 RAG interface 调用检索，以便未来离线评估或其他入口复用相同能力。
20. 作为系统维护者，我希望 HTTP routes 不直接调用基础设施 adapter，以便 API 层测试不需要启动 PostgreSQL、Redis 或 Milvus。
21. 作为系统维护者，我希望 HTTP DTO、领域模型和数据库 ORM 模型分开，以便存储结构变化不会直接污染业务 module。
22. 作为系统维护者，我希望文档加载和三级分块分离，以便可以独立测试文件解析和 chunk 层级关系。
23. 作为系统维护者，我希望 Dense embedding、BM25 统计和入库编排职责分开，以便定位检索或数据一致性问题。
24. 作为系统维护者，我希望基础设施 adapter 在 composition root 中统一组装，以便配置和依赖关系集中可见。
25. 作为测试开发者，我希望 RAG module 可以注入 fake vector store、fake parent store 和 fake reranker，以便不依赖外部服务测试检索行为。
26. 作为测试开发者，我希望会话 module 可以注入 fake conversation repository 和 fake cache，以便独立测试消息保存、读取和缓存失效。
27. 作为系统维护者，我希望每个聊天请求拥有独立的 execution context，以便并发请求不会共享 RAG trace、事件队列或工具调用预算。
28. 作为系统维护者，我希望客户端中断时只取消对应请求的 Agent task，以便不会影响其他用户的流式回答。
29. 作为系统维护者，我希望关键基础设施异常保留明确错误上下文，以便故障不会被错误地伪装成“没有召回结果”。
30. 作为部署维护者，我希望应用仍能通过兼容入口启动，以便迁移期间不必一次性改变部署脚本。
31. 作为项目维护者，我希望旧模块可以暂时作为兼容 facade，以便分阶段迁移 import 并降低一次性重构风险。
32. 作为项目维护者，我希望架构重构不修改 PostgreSQL 表结构，以便现有数据无需迁移。
33. 作为项目维护者，我希望架构重构不修改 Milvus collection schema，以便现有向量数据仍可使用。
34. 作为项目维护者，我希望架构重构不修改 Redis key 格式，以便现有缓存可以平滑失效或继续使用。
35. 作为项目维护者，我希望架构重构不修改 BM25 state 文件格式，以便现有稀疏检索统计不会失效。
36. 作为项目维护者，我希望新的依赖规则可以通过静态检查或测试验证，以便未来不会重新出现 API 到基础设施的直接耦合。
37. 作为项目维护者，我希望 README 和启动说明同步新的目录和入口，以便其他开发者能正确运行项目。
38. 作为项目维护者，我希望重构完成后可以删除旧实现，而不是长期维护两套业务逻辑。

## Implementation Decisions

### 1. 顶层 module 组织

系统采用五个顶层包：`api`、`core`、`infrastructure`、`models`、`etl`。顶层包表达职责，而不是简单对应技术名词。

### 2. 依赖方向

允许的依赖方向为：

```text
api → core
core → models / core ports
etl → models / etl
infrastructure → models
composition root → api / core / infrastructure / etl / models
```

`core` 不依赖 FastAPI、UploadFile、StreamingResponse、SQLAlchemy ORM、pymilvus 或 redis.Redis。`api` 不直接操作基础设施 adapter。

### 3. HTTP interface

HTTP routes 按能力拆分为认证、聊天、会话和文档路由。每个 route 只负责请求验证、鉴权依赖、调用 core module、错误映射和响应转换。现有 HTTP 路径、请求字段、响应字段和鉴权边界保持兼容。

### 4. RAG module

建立一个对外 interface 较小的 RAG module，隐藏以下 implementation：

- Dense/Sparse 双路召回
- Milvus Hybrid Search
- RRF 融合
- Rerank 和降级
- L3→L2→L1 Auto-merging
- Step-back 和 HyDE 查询扩展
- 初次召回、相关性判断和二次召回
- RAG trace 构建

RAG module 返回结构化检索结果和 trace，不向聊天 module 暴露 Milvus hit、HTTP Rerank response 或数据库 ORM 类型。

### 5. RAG seam

在 RAG module 内部建立最小 ports：VectorStore、ParentChunkStore、Reranker。它们是用于测试和技术替换的 seam，不改变已有检索参数和存储格式。

### 6. Conversation module

会话 module 负责会话读取、保存、删除、消息转换、摘要和缓存协调。PostgreSQL repository 和 Redis cache 是 infrastructure adapter。聊天 Agent 不再直接承载 ORM 查询和缓存 key 细节。

### 7. Identity module

身份 module 负责注册、登录、密码 hash/verify、JWT token 和角色权限规则。FastAPI dependency 和 HTTPException 属于 api adapter；core 返回领域错误，由 api 完成 HTTP 状态码映射。

### 8. Knowledge base module

知识库 module 负责文档上传、替换上传、删除、文档列表和入库流程的业务编排。文档解析、清洗、分块、Embedding 和向量/父块写入由 ETL 与 infrastructure 实现。

### 9. ETL module

ETL 按以下顺序处理文档：加载、清洗、三级分块、chunk ID 生成、Dense/Sparse embedding、父块和叶子块入库。ETL 不接受 FastAPI UploadFile，也不生成 HTTP response。

### 10. Domain models

`models` 中的 domain model 表达 Document、DocumentChunk、Conversation、RetrievalResult、RagTrace、用户和值对象。HTTP DTO 放在 api schema；SQLAlchemy ORM model 放在 infrastructure database model。

### 11. Request execution context

每个聊天请求创建独立的 ChatExecution/RagExecution，至少包含：用户标识、会话标识、事件 sink、取消状态、工具调用预算和 RAG trace。

请求级状态不得通过进程级全局变量共享。以下现有全局状态必须被替换：

- `_LAST_RAG_CONTEXT`
- `_RAG_STEP_QUEUE`
- `_RAG_STEP_LOOP`
- `_KNOWLEDGE_TOOL_CALLS_THIS_TURN`

同步工具需要通过线程安全 EventSink 将事件发送到当前请求的 SSE 流，而不是读取或覆盖全局队列。

### 12. Composition root

应用启动时统一加载配置并组装 database、cache、vector store、parent store、reranker、LLM provider、ETL pipeline 和 core module。业务 module 不在 import 时创建全局 adapter。

### 13. 兼容 facade

迁移期间允许旧 backend module 作为兼容 facade，将旧 import 转发到新 module。兼容 facade 不得继续承载新的业务逻辑。所有调用方迁移完成并通过验收后，才删除旧实现。

### 14. 数据和协议不变

架构重构不修改：

- API 路径和请求响应字段
- SSE 事件类型和 `[DONE]` 标记
- L1/L2/L3 分块参数
- chunk ID 规则
- BM25 state JSON 结构
- Milvus collection schema
- PostgreSQL 表结构
- Redis key 格式
- Prompt 和 Agent 路由策略
- RRF 参数和检索行为

### 15. 不引入空泛抽象

不创建通用 BaseService、BaseRepository、BaseAdapter，也不为只有一个实现的 module 创建复杂插件系统。只有当 interface 隐藏了实际复杂性，或存在真实替换需求时，才建立 seam。

## Testing Decisions

### 测试原则

测试通过最高且稳定的 seam 验证外部行为，不测试私有函数的调用次数、具体目录位置或内部实现细节。架构迁移期间，测试的主要职责是证明行为兼容、请求隔离和依赖规则成立。

### 需要测试的 module

1. `etl`：文件解析结果、空文档、L1/L2/L3 层级、父子关系、chunk ID 稳定性、Dense/Sparse embedding 输入输出。
2. `core/rag`：Hybrid 检索、RRF 结果、Dense fallback、Rerank fallback、Auto-merging、Step-back、HyDE、trace 完整性。
3. `core/chat`：非流式回答、流式 content、RAG step、trace、error、结束标记、客户端取消。
4. `core/conversation`：会话加载、保存、删除、摘要、消息顺序、用户隔离和缓存失效。
5. `core/identity`：注册、重复用户、密码验证、JWT 有效期、角色权限和错误分类。
6. `core/knowledge_base`：上传、覆盖、删除、入库失败处理和数据协调。
7. `api`：HTTP 路由、请求响应 schema、鉴权边界、状态码、SSE media type 和事件协议。
8. `infrastructure`：PostgreSQL、Redis、Milvus、BM25 状态和 Rerank adapter 的 contract/integration test。

### Test doubles

RAG 和聊天的 unit test 使用 fake VectorStore、fake ParentChunkStore、fake Reranker、fake ChatModel 和 fake EventSink。只有 infrastructure contract/integration test 才连接真实外部依赖。

### 并发隔离测试

至少验证两个并发聊天 execution：

- A 的 RAG step 不会进入 B。
- A 的 trace 不会覆盖 B。
- A 的工具调用预算不影响 B。
- A 被取消时 B 仍能继续生成。

### API 和 SSE 回归测试

使用现有前端协议作为 prior art，验证：

- `content` 事件可逐块解析。
- `rag_step` 事件顺序保持。
- `trace` 在回答完成后发送。
- `error` 可被客户端处理。
- `[DONE]` 最终发送。
- 客户端无需修改即可消费重构后的接口。

### 现有测试基础

当前项目已有 `test_embedding.py` 和 `test_langsmith_eval.py`，但缺少完整的 unit/integration/test fixture 体系。本次应将它们视为现有实验性测试入口，不能作为完整 RAG 质量评估的替代品。新增测试应围绕 module interface 和外部行为建立。

## Out of Scope

以下内容不属于本 spec：

- 修改 RRF 的 `k`、Dense/Sparse 权重或召回参数。
- 更换 BGE-M3、LLM、Rerank provider 或 Prompt。
- 新增多模态 CLIP/ViT 检索。
- 新增 Qwen、Ollama、vLLM、AWQ 或 GPTQ 部署。
- 实现严格的子问题分解或新的检索策略。
- 修改 L1/L2/L3 chunk size、overlap 或 chunk ID。
- 修改 Milvus collection schema 或重建向量库。
- 修改 PostgreSQL 表结构或引入业务数据迁移。
- 修改 Redis key 设计或缓存策略。
- 改变 HTTP 路径、请求字段、响应字段或前端交互协议。
- 将项目改造成微服务或拆分为多个独立进程。
- 建立通用插件市场、通用工作流引擎或大规模依赖注入框架。
- 在本次架构重构中承诺或验证 MRR 提升、延迟降低等新的性能指标。
- 生产级多模态能力、分布式任务队列和完整可观测平台。

## Further Notes

- 本次工作应按阶段迁移，推荐顺序为：行为基线 → src/composition root → infrastructure → models → ETL → 请求级 execution context → core/rag → core/chat/conversation → API routes → 删除旧实现。
- Phase 5 的请求级状态改造是并发正确性的前置条件，应在大规模移动 API 之前完成。
- Phase 6 的 RAG module 是主要 leverage 来源；它应成为聊天、离线评估和未来检索入口共享的深 module。
- 上传流程当前存在旧数据先删除、后处理新文档的风险；本次至少应保留错误上下文并通过测试明确失败行为，但完整的版本化入库和事务性切换可作为后续增强。
- 当前文件上传、Milvus filter、默认密钥、Redis `KEYS` 等安全和运维问题可以在后续专项中处理，不应与本次目录重构混为同一行为变更。
- 现有 `backend/` 目录是迁移源，不应在迁移期间继续增加业务功能。
- 完成标准是新代码路径可运行、旧外部行为兼容、依赖规则成立、并发 execution 隔离测试通过，以及 README/启动说明同步更新。
