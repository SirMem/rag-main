# SuperMew 学习计划

> 从零开始开发 RAG Agent 项目的学习路径

---

## 阶段一：Python 基础 + 工具链（1-2周）

**目标：** 能看懂和写 Python 代码，会用包管理

**学什么：**
- Python 基础语法（菜鸟教程/官方文档）
- `uv` 或 `pip` 用法
- 虚拟环境 `.venv`
- 基础数据结构、函数、异步 `async/await`

**AI 协助：** 让 AI 解释你看不懂的代码，别自己硬啃

---

## 阶段二：FastAPI 入门（1周）

**目标：** 能写 REST API 接口

**学什么：**
- 路由 `@app.get/post`
- 请求体 Pydantic Model
- 响应体
- 中间件概念

**练手项目：** 写一个 Todo API（增删改查）

**AI 协助：** 让 AI 根据你的需求生成代码，然后自己读懂它

---

## 阶段三：数据库 + 缓存（1周）

**目标：** 理解数据怎么存和取

**学什么：**
- SQL 基础（SELECT/INSERT/UPDATE/DELETE）
- PostgreSQL 基本操作
- Redis 是什么（简单的 k-v 缓存）
- SQLAlchemy ORM（Python 操作数据库）

**练手项目：** 给 Todo API 加数据库持久化

---

## 阶段四：向量检索基础（1-2周）

**目标：** 理解 Embedding 和向量检索是什么

**学什么：**
- 什么是向量嵌入（用现成 API 体验就行）
- Milvus 或 Qdrant 是什么
- 什么是混合检索

**练手项目：** 上传文档 → 生成向量 → 查询相似文本

**AI 协助：** 这部分概念让 AI 给你解释，代码可以让它生成

---

## 阶段五：LangChain Agent（2周）

**目标：** 理解 Agent + Tool 调用 + RAG 流程

**学什么：**
- LangChain 基本概念（Prompt、LLM、Chain、Agent）
- 什么是 Tool
- RAG 是什么（检索 + 生成）

**练手项目：** 做一个简单的聊天机器人，能调用搜索工具

**AI 协助：** 这是核心，AI 生成代码后一定要读懂每一步在做什么

---

## 阶段六：串联 + 工程化（2-3周）

**目标：** 把所有模块串起来，变成 SuperMew

要做的事：
- [ ] 用户认证（JWT）
- [ ] 文档上传 → 分块 → 向量化
- [ ] 混合检索 + Rerank
- [ ] 流式输出（SSE）
- [ ] 前端界面

---

## 推荐工具

| 用途 | 工具 |
|------|------|
| AI 对话 | **Claude**（解释概念）或 **DeepSeek**（写代码） |
| IDE | **Cursor**（内置 AI，代码库上直接问） |
| 学习 | 视频教程 + AI 解释代码 |
| 管理任务 | GitHub Issues 或本地 Markdown |

---

## AI 协作开发技巧

### 写提示词技巧

**差的提示词：**
> 帮我写一个 RAG 系统

**好的提示词：**
> 用 FastAPI 写一个 RAG 对话接口，接收 `{query: str, session_id: str}`，调用 LangChain Agent，知识库用 Milvus，向量是 BGE-m3，输出流式 SSE

越具体，AI 出来的东西越能用。

### 迭代方式

```
AI 生成代码 → 你 review → 提修改意见 → AI 调整 → 重复
```

不要期望一次生成完美的代码，**小步快走**更有效率。

### 关键点

| 要自己做 | 交给 AI |
|---------|--------|
| 理解整体架构 | CRUD 代码 |
| 技术选型决策 | 工具函数实现 |
| 调试 Bug | 写单元测试 |
| 性能优化 | 写文档注释 |

---

## 下一步

1. 搭好 Python 环境，跑起第一个 FastAPI "Hello World"
2. 用 AI 帮你写 `requirements.txt` 或 `pyproject.toml`
