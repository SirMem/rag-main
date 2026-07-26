# RAG 项目架构重构计划

## 目标

在保持现有 HTTP 接口、数据库/Milvus 数据格式和核心 RAG 行为兼容的前提下，将当前 `backend/` 单文件夹重构为：

```text
src/
├── api/
├── core/
├── infrastructure/
├── models/
└── etl/
```

重构重点不是机械移动文件，而是建立清晰的 module、interface 和 seam：

- `api`：HTTP adapter、请求响应转换、SSE 协议
- `core`：身份、会话、聊天、知识库和 RAG 核心业务 module
- `infrastructure`：PostgreSQL、Redis、Milvus、LLM、Rerank、文件解析等技术 adapter
- `models`：领域模型和值对象；ORM 模型单独归属 infrastructure
- `etl`：文档解析、清洗、三级分块、Embedding、入库管线

## 非目标

本次架构重构不同时改变以下业务行为：

- RRF 参数和检索策略
- L1/L2/L3 chunk 参数及 chunk ID 规则
- BM25 状态文件格式
- Milvus collection schema
- PostgreSQL 表结构
- Redis key 格式
- Prompt、Agent 路由和 SSE 事件协议
- 对外 HTTP 路径、请求字段和响应字段

## 阶段状态

- [ ] Phase 0：建立行为基线和重构约束
- [ ] Phase 1：创建 `src` 包和 composition root
- [ ] Phase 2：迁移 infrastructure adapter
- [ ] Phase 3：拆分 models
- [ ] Phase 4：迁移 ETL
- [ ] Phase 5：消除请求级全局状态
- [ ] Phase 6：建立 `core/rag` 深 module
- [ ] Phase 7：建立 `core/chat` 和 `core/conversation`
- [ ] Phase 8：拆分 API routes
- [ ] Phase 9：删除旧实现并完成验收

## 关键架构决策

1. 不采用空泛的 `controller/service/repository/utils` 机械分层。
2. `api` 不直接调用数据库、Redis、Milvus、Embedding 或文件加载器。
3. `core` 不依赖 FastAPI、UploadFile、StreamingResponse、SQLAlchemy ORM、pymilvus、redis.Redis。
4. HTTP DTO、领域模型和数据库 ORM 模型必须分离。
5. 请求级状态不得继续使用 `_LAST_RAG_CONTEXT`、`_RAG_STEP_QUEUE`、`_RAG_STEP_LOOP`、`_KNOWLEDGE_TOOL_CALLS_THIS_TURN` 等进程级全局变量。
6. 只在真实变化点建立 port/interface：VectorStore、ParentChunkStore、Reranker、ConversationRepository、EventSink。
7. 一个实现只建立最小必要 seam，不为了形式创建通用 BaseService/BaseRepository。
8. 迁移期间使用旧模块兼容 facade，避免一次性修改所有 import。

## 目标目录

```text
src/
├── api/
│   ├── app.py
│   ├── dependencies.py
│   ├── routes/{auth,chat,sessions,documents}.py
│   ├── schemas/{auth,chat,session,document}.py
│   └── streaming/{sse,events}.py
├── core/
│   ├── chat/{service,agent,execution,events,ports}.py
│   ├── rag/{pipeline,retrieval,query_strategy,reranking,auto_merge,trace,execution,types,ports}.py
│   ├── identity/{service,password,token,permissions,ports}.py
│   ├── conversation/{service,memory,summarizer,ports}.py
│   └── knowledge_base/{service,ingestion,deletion,ports}.py
├── infrastructure/
│   ├── config/settings.py
│   ├── database/{session,base,models,repositories}/
│   ├── cache/redis_cache.py
│   ├── retrieval/{milvus,milvus_writer,bm25,rerank_client}.py
│   ├── llm/{model_factory,openai_compatible}.py
│   └── documents/{pdf_loader,word_loader,excel_loader}.py
├── models/
│   ├── domain/{user,conversation,document,chunk,rag}.py
│   ├── value_objects/{identifiers,pagination,scores}.py
│   └── errors.py
└── etl/
    ├── loaders/{protocol,document_loader}.py
    ├── cleaning/{text_normalizer,metadata}.py
    ├── chunking/{sliding_window,hierarchy,chunk_ids}.py
    ├── embedding/{dense,sparse,batch}.py
    └── ingestion/{pipeline,replace,delete}.py
```

## 文件迁移映射

| 当前文件 | 目标归属 |
|---|---|
| `backend/app.py` | `src/api/app.py` |
| `backend/api.py` 认证/聊天/会话/文档路由 | `src/api/routes/` 分拆 |
| `backend/schemas.py` | `src/api/schemas/` 分拆 |
| `backend/agent.py` | `src/core/chat/`、`src/core/conversation/` |
| `backend/rag_pipeline.py` | `src/core/rag/pipeline.py` |
| `backend/rag_utils.py` | `src/core/rag/` 分拆 |
| `backend/tools.py` | 拆入 `core/chat`、`core/rag`，不整体搬迁 |
| `backend/auth.py` | `src/core/identity/` |
| `backend/database.py` | `src/infrastructure/database/` |
| `backend/models.py` | `src/infrastructure/database/models/` |
| `backend/cache.py` | `src/infrastructure/cache/redis_cache.py` |
| `backend/milvus_client.py` | `src/infrastructure/retrieval/milvus.py` |
| `backend/milvus_writer.py` | `src/infrastructure/retrieval/milvus_writer.py` |
| `backend/parent_chunk_store.py` | `src/infrastructure/database/repositories/parent_chunk_repository.py` |
| `backend/document_loader.py` | `src/etl/loaders`、`src/etl/chunking` |
| `backend/embedding.py` | `src/etl/embedding` 与 `src/infrastructure/retrieval/bm25.py` |

## 关键 interface/seam

### RAG

```python
class VectorStore(Protocol):
    def hybrid_search(self, dense_vector, sparse_vector, *, top_k, filter_expression=None): ...
    def dense_search(self, dense_vector, *, top_k, filter_expression=None): ...
    def delete_by_filename(self, filename: str): ...
```

```python
class Reranker(Protocol):
    def rerank(self, query: str, documents: list, top_k: int): ...
```

```python
class RagEngine(Protocol):
    def retrieve(self, request: RetrievalRequest) -> RetrievalResult: ...
```

### 会话

```python
class ConversationRepository(Protocol):
    def get(self, user_id: str, session_id: str): ...
    def save(self, conversation): ...
    def delete(self, user_id: str, session_id: str) -> bool: ...
```

### 请求级执行上下文

```python
@dataclass
class ChatExecution:
    user_id: str
    session_id: str
    event_sink: EventSink
    cancellation: CancellationToken
    tool_budget: ToolBudget
    rag_trace: RagTrace | None = None
```

每个请求独立拥有 execution、event sink、trace、tool budget 和 cancellation 状态。

## 分阶段执行细节

### Phase 0：基线

- 固定启动命令和 API 清单。
- 固定 SSE 事件类型：`content`、`rag_step`、`trace`、`error`、`[DONE]`。
- 补充最小回归测试：三级分块、Auto-merging、Hybrid 检索、Rerank 降级、会话隔离、RBAC、SSE。
- 记录数据库表、Milvus schema、BM25 state 和 Redis key。

### Phase 1：src 和 composition root

- 创建 `src` 五个包。
- 创建 `src/infrastructure/config/settings.py`。
- 创建 `src/composition_root.py`，集中组装数据库、缓存、Milvus、Rerank、LLM 和 core module。
- 保留 `main.py` 和旧入口作为兼容启动层。

### Phase 2：infrastructure

- 迁移 database、ORM、Redis、Milvus、Milvus writer、parent repository。
- 不改变数据库表、Milvus schema、BM25 state、Redis key。
- 暂时保留旧路径 facade。

### Phase 3：models

- 将 `schemas.py` 拆为 API DTO。
- 将 `models.py` 拆为 infrastructure ORM models。
- 新增 domain models：Document、DocumentChunk、Conversation、RetrievalResult、RagTrace。

### Phase 4：ETL

- 将 PDF/Word/Excel loader 与分块拆开。
- 建立 `sliding_window`、`hierarchy`、`chunk_ids`。
- 将 Dense embedding 和 Sparse/BM25 责任分离。
- 建立独立的 ingestion pipeline。

### Phase 5：请求级状态

- 新增 `ChatExecution`、`RagExecution`、`EventSink`、`ToolBudget`、`CancellationToken`。
- 移除全局 RAG queue、trace 和工具调用计数。
- 用线程安全 event sink 替代 `_RAG_STEP_LOOP.call_soon_threadsafe` 直接访问全局变量。
- 增加两个并发请求互不污染的测试。

### Phase 6：core/rag

- 先迁移纯函数：文档格式化、父块合并、Auto-merging。
- 再迁移 Dense/Sparse/RRF 检索、fallback、Rerank。
- 再迁移 Step-back、HyDE 和 LangGraph pipeline。
- 由 RagEngine 统一返回 RetrievalResult 和 RagTrace。

### Phase 7：core/chat/conversation

- 将 Agent 调用、工具注册、流式生成迁入 `core/chat`。
- 将消息读取、保存、摘要、缓存协调迁入 `core/conversation`。
- Agent 不再直接操作 ORM、Redis 或 HTTP SSE。

### Phase 8：api routes

- 将单一 `api.py` 拆成 auth、chat、sessions、documents routes。
- 路由只做验证、鉴权依赖、调用 core、响应转换和 SSE 协议适配。
- API 中不得出现 MilvusManager、SessionLocal、redis.Redis、embedding_service。

### Phase 9：删除旧实现

- 确认所有 import 已迁移。
- 运行单元、集成、API、SSE 和并发隔离测试。
- 确认数据结构和行为兼容。
- 删除旧 backend 实现，仅保留必要的启动或兼容入口。

## 兼容策略

- 保持所有现有 API 路径和请求响应字段。
- 保持 SSE 事件格式和 `[DONE]` 标记。
- 保持 PostgreSQL 表、Milvus collection、BM25 JSON、Redis key 和 chunk ID。
- 旧 `backend/*.py` 在迁移期间改为 facade，不再新增业务逻辑。

## 测试与验收标准

### 架构

- [ ] api 不直接访问基础设施。
- [ ] core 不依赖 FastAPI、SQLAlchemy ORM、pymilvus、redis.Redis。
- [ ] HTTP DTO、领域 model、ORM model 已分离。
- [ ] 配置和 adapter 创建集中在 composition root。
- [ ] 请求级状态无进程级全局变量。

### 功能

- [ ] 上传、删除、重复上传行为兼容。
- [ ] Dense + Sparse + RRF 行为兼容。
- [ ] Auto-merging 和 Rerank fallback 行为兼容。
- [ ] Step-back、HyDE 和 Agent 行为兼容。
- [ ] SSE 事件顺序和字段兼容。
- [ ] 用户会话隔离和 RBAC 兼容。

### 质量

- [ ] RAG 可使用 fake adapter 测试。
- [ ] 有并发 execution 隔离测试。
- [ ] 关键异常有日志和明确错误类型。
- [ ] 上传失败不会静默破坏旧数据。
- [ ] 新目录和启动方式已同步到 README。

## 不做过度抽象

- 不创建通用 `BaseService`、`BaseRepository`、`BaseAdapter`。
- 不为每个数据库方法创建独立 port。
- 不重新封装所有 LangChain 类型。
- 不为只有一个实现的天气或模型 provider 建立复杂插件系统。
- 不在架构迁移中同时调整检索参数、Prompt、数据库 schema 或 Milvus schema。

## 主要风险

| 风险 | 等级 | 缓解 |
|---|---:|---|
| import 路径大量变化 | 高 | 兼容 facade、分阶段迁移 |
| SSE 行为改变 | 高 | 固定协议并补回归测试 |
| 全局状态改造引入差异 | 高 | 先增加并发隔离测试 |
| Milvus/BM25 数据不一致 | 高 | 不改数据格式，迁移前后校验 |
| 领域模型与 ORM 混淆 | 中 | 明确 models 归属 |
| 抽象过度 | 中 | 仅为真实 seam 建 interface |

## 完成定义

只有以下条件全部满足，架构重构才算完成：

1. 新应用从 `src/api/app.py` 启动。
2. 现有 API 和 SSE 客户端无需修改即可工作。
3. core module 不直接依赖基础设施技术类型。
4. 请求级执行上下文隔离并通过测试证明。
5. ETL、RAG、聊天、身份和会话职责清晰。
6. 所有核心回归测试通过。
7. README、部署入口和目录说明已更新。
