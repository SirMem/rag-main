# SuperMew (RAG 知识问答系统) 项目配置

作者：wwj

## 项目概述

基于 FastAPI + LangChain + LangGraph 的 RAG 知识问答系统：支持 PDF/Word/Excel 文档上传，L1/L2/L3 三级递归分块（Leaf-only 存储：L3 叶子块入 Milvus，L1/L2 父块入 PostgreSQL），BGE-M3 稠密向量 + BM25 稀疏向量混合检索（RRF 融合），可配置外部 Rerank（带失败降级），LangGraph 编排检索/相关性评估/查询扩展流程，SSE 流式问答与答案溯源，JWT/RBAC 认证。

## 技术栈

| 层级 | 技术 | 版本 |
|------|------|------|
| 后端 | Python + FastAPI | Python ≥3.12，FastAPI ≥0.115 |
| RAG | LangChain / LangGraph / sentence-transformers (BGE-M3) | LangChain ≥0.2.14，LangGraph ≥0.2.31 |
| 向量库 | Milvus (standalone, etcd + MinIO) | v2.5.14 |
| 数据库 | PostgreSQL | 15 |
| 缓存 | Redis | 7 |
| 前端 | 原生 HTML/JS/CSS（计划迁移 Vue 3 + Vite） | - |
| 包管理 | uv (pyproject.toml + uv.lock) | - |

## 目录结构(2026-07 架构重构后)

```
rag-main/
├── src/
│   ├── api/             # 薄路由(routes_auth/sessions/chat/documents)、schemas、deps、errors
│   ├── core/            # config、identity、chat、knowledge_base、agent_tools、execution_context
│   │   └── rag/         # RagEngine 深模块:retriever/merge/expansion/trace/graph
│   ├── etl/             # chunking(三级分块)、loader(解析)、pipeline(摄取)
│   ├── infrastructure/  # database/orm/redis_cache/milvus/embedding/rerank/llm/
│   │                    # conversation_store/user_repository/parent_chunk_store
│   ├── models/          # domain(领域模型)、errors(领域错误)
│   └── composition.py   # Composition root(lifespan 统一装配,测试经 overrides 注入 fake)
├── backend/app.py       # 兼容启动入口(python backend/app.py)
├── tests/               # 行为基线 + 并发隔离 + 单测 + 架构守卫(78 个,uv run pytest)
├── frontend/            # index.html + script.js + style.css
├── docker-compose.yml   # postgres / redis / milvus(etcd+minio) / attu
└── pyproject.toml
```

## 项目定制

### 开发约定

| 约定 | 说明 |
|------|------|
| 基础设施启动 | `docker-compose up -d`（PG 5432、Redis 6379、Milvus 19530、Attu 控制台 8080） |
| 后端启动 | `python backend/app.py`（或 `uvicorn app:app --reload`，工作目录为 `backend/`） |
| 前端访问 | 后端以静态文件形式挂载 `frontend/`，直接访问 `http://localhost:8000` |
| 依赖管理 | uv；新增依赖写入 `pyproject.toml`，不使用 pip 直装 |
| 数据库迁移 | SQLAlchemy `Base.metadata.create_all`（`database.py:init_db`）；引入 Alembic 前不要手动改表结构 |
| 数据一致性 | 文档摄取涉及 PG（父块）与 Milvus（叶子块）双写，改动上传/删除逻辑时必须保证两边同步清理，BM25 统计需同步增减 |

### API 规范

- 路由直接挂在根路径（无 `/api` 前缀）：`/auth/*`、`/chat`、`/chat/stream`、`/sessions/*`、`/documents/*`
- 认证：JWT Bearer；文档管理接口需管理员角色（`require_admin`）
- 流式接口 `/chat/stream` 使用 SSE（`text/event-stream`），事件为 JSON：`{"type": ..., "content": ...}`，错误也通过 `type: "error"` 事件下发
- 错误响应使用 FastAPI `HTTPException`，detail 为中文描述

### 架构约束（重构 spec 已完成,以下为硬性规则）

1. 依赖只朝内:api → core → models;infrastructure 实现 core ports;违反会被 `tests/test_architecture.py` 拦截
2. 请求级状态只存在于 `ChatExecution`,禁止模块级可变全局
3. 配置只经 `src/core/config.py` 读取;禁止散落 os.getenv(有守卫测试)
4. 异常使用 `src/models/errors.py` 领域错误,由 `src/api/errors.py` 统一映射;禁止正则解析错误字符串、禁止 `except: pass`
5. async 端点中的阻塞调用必须经 `anyio.to_thread.run_sync`
6. 任何行为改动前后运行 `uv run pytest`,基线必须全绿

### 一致性机制（一致性 spec 已完成,见 docs/rag-ingestion-consistency.spec.md）

- `documents` 表是文档生命周期唯一事实源;状态机 uploaded→parsing→chunking→indexing→active(+deleting/failed/superseded),转移规则在 `src/models/document_status.py`
- 上传 202 异步 + 状态查询 + 失败重试(幂等);版本化写入、原子切换、检索按 active 版本过滤
- 会话消息追加写入(seq 序号),摘要检查点存会话 metadata,禁止全删全写
- 表结构变更必须走 Alembic 迁移(`alembic/versions/`),禁止手改
- 自建 BM25 仅支持单 worker(启动守卫);稀疏检索经 SparseVectorStrategyPort 可切换

## 与 Claude Code 协作

### 期望你主动做的

- 发现代码中的类型错误和潜在 Bug（尤其是 PG/Milvus 双写不一致、异步端点中的阻塞调用）
- 提示更优雅的写法
- 补充缺失的异常处理（禁止新增 `except Exception: pass` 静默吞错）

### 不希望你做的

- 不要过度重构已经工作的代码（重构按上述演进方向分阶段进行，不要顺手大改）
- 不要添加未要求的功能
- 不要主动创建文档文件
