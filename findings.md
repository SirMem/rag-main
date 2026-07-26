# 架构重构发现记录

## 项目事实

- 当前后端代码全部位于 `backend/`，主要文件包括 `api.py`、`agent.py`、`auth.py`、`database.py`、`document_loader.py`、`embedding.py`、`milvus_client.py`、`milvus_writer.py`、`parent_chunk_store.py`、`rag_pipeline.py`、`rag_utils.py`、`schemas.py`、`tools.py`。
- `api.py` 同时承担认证、聊天、会话、文档管理、文件写入、Milvus 删除、BM25 统计扣减和父块清理。
- `agent.py` 同时承担 Agent 创建、会话存储、摘要、流式 SSE 事件生成和消息保存。
- `rag_pipeline.py` 负责 LangGraph 节点、相关性评分、Step-back、HyDE、二次检索和 trace。
- `rag_utils.py` 负责 Dense/Sparse 检索、Milvus fallback、Rerank 和 Auto-merging。
- `tools.py` 同时包含天气工具、知识库工具、RAG trace 全局状态和工具调用计数。

## 关键架构问题

1. 请求级状态存储在进程级全局变量，存在并发请求相互覆盖风险。
2. import 时创建 `MilvusManager`、`ParentChunkStore`、Redis cache、Agent 等全局对象，测试和多实例部署困难。
3. API route 直接操作基础设施，HTTP interface 与业务编排耦合。
4. `schemas.py` 是 HTTP DTO，`models.py` 是 ORM model，但领域模型没有独立位置。
5. `document_loader.py` 混合文件加载和三级分块。
6. `embedding.py` 混合本地 Dense embedding、BM25 统计持久化和稀疏向量生成。
7. `ConversationStorage` 混合数据库、缓存、LangChain message 转换和会话业务。
8. RAG 的纯逻辑、外部 adapter、trace 事件和工具调用混杂。

## 现有优点

- 已有真实的 Dense + Sparse + RRF 检索链路。
- 已有 L1/L2/L3 分块和父块合并。
- 已有 Rerank fallback、PostgreSQL、Redis、JWT/RBAC 和 SSE。
- 因此本次适合做行为保持型重构，而不是重写业务。

## 关键数据和协议兼容点

- API 路径：`/auth/*`、`/chat`、`/chat/stream`、`/sessions*`、`/documents*`。
- SSE 类型：`content`、`rag_step`、`trace`、`error`、`[DONE]`。
- chunk ID 规则：`filename::p{page_number}::l{level}::{index}`。
- Milvus collection schema 和 `chunk_level`、`parent_chunk_id` 等字段不能在架构迁移中改变。
- BM25 状态文件包含 vocab、doc_freq、total_docs 等统计，必须保持兼容。
- PostgreSQL ORM 表和 Redis key 前缀必须保持兼容。

## 设计原则

- 深 module：小 interface 隐藏较多检索、会话或入库复杂性。
- seam：请求执行上下文、VectorStore、ParentChunkStore、Reranker、ConversationRepository、EventSink 是真实变化点。
- locality：同一类变化集中到 `core/rag`、`core/conversation` 或对应 adapter。
- leverage：同一个 RagEngine 可被聊天、离线评估和后续接口复用。
- deletion test：如果删除一个中间 facade 后复杂度只是换个地方出现，则它是 shallow module，不应单独存在。
- 一个 adapter 时只保留最小内部 seam；两个真实 adapter 后再公开扩展点。

## 尚未决定的事项

- 是否保留 `backend/` 兼容 facade 到哪个版本。
- 是否将 LangChain Agent adapter 完全移到 infrastructure，还是暂时留在 core/chat。
- 是否引入 Alembic；本次建议不把数据库迁移体系作为第一阶段强制目标。
- 生产部署下事件 sink 的具体线程安全实现，需要在 Phase 5 设计和测试中确定。
