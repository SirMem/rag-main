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

## 目录结构

```
rag-main/
├── backend/               # 后端（当前为平铺结构，重构中）
│   ├── app.py             # create_app 入口，挂载路由与前端静态文件
│   ├── api.py             # 所有 HTTP 路由（auth/chat/sessions/documents）
│   ├── agent.py           # 对话 Agent 与会话存储
│   ├── rag_pipeline.py    # LangGraph RAG 流程编排
│   ├── document_loader.py # 文档解析与 L1/L2/L3 分块
│   ├── embedding.py       # BGE-M3 稠密向量 + BM25 稀疏向量
│   ├── milvus_client.py / milvus_writer.py  # Milvus 读写
│   ├── parent_chunk_store.py               # PG 父块存储
│   ├── auth.py / models.py / schemas.py / database.py / cache.py
├── frontend/              # index.html + script.js + style.css
├── docker-compose.yml     # postgres / redis / milvus(etcd+minio) / attu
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

### 架构演进方向（重构时遵循）

按已确认的改进规划推进，新代码应符合目标分层：

1. 分层：`api/`（薄路由）→ `services/`（业务编排）→ `rag/`（纯领域逻辑，不依赖 FastAPI）→ `infra/`（Milvus/PG/Redis/LLM 适配）
2. 用 FastAPI lifespan + Depends 管理客户端生命周期，逐步淘汰模块顶层单例
3. 文档摄取引入 `documents` 状态机表（uploaded → parsing → chunking → indexing → active/failed）+ 版本化，解决 PG/Milvus 双写一致性
4. 同步阻塞调用（Milvus/embedding/rerank/DB）在 async 端点中须经 `anyio.to_thread.run_sync` 包裹
5. 配置统一收口到 pydantic-settings；异常使用领域异常体系，禁止正则解析错误字符串

## 与 Claude Code 协作

### 期望你主动做的

- 发现代码中的类型错误和潜在 Bug（尤其是 PG/Milvus 双写不一致、异步端点中的阻塞调用）
- 提示更优雅的写法
- 补充缺失的异常处理（禁止新增 `except Exception: pass` 静默吞错）

### 不希望你做的

- 不要过度重构已经工作的代码（重构按上述演进方向分阶段进行，不要顺手大改）
- 不要添加未要求的功能
- 不要主动创建文档文件
