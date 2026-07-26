# 重构进度日志

## 2026-07-19

### 已完成

- 明确用户选择的目标顶层包：`src/api`、`src/core`、`src/infrastructure`、`src/models`、`src/etl`。
- 完成当前后端文件与目标包的迁移映射设计。
- 明确 API、core、infrastructure、models、etl 的职责和依赖规则。
- 明确 RAG、VectorStore、Reranker、ConversationRepository、EventSink 等关键 seam。
- 明确请求级 `ChatExecution` / `RagExecution` 设计方向。
- 明确分阶段迁移顺序和兼容策略。
- 已将完整重构计划写入 `task_plan.md`。
- 已将项目事实、风险和兼容点写入 `findings.md`。
- 已将架构重构 spec 写入 `docs/rag-architecture-refactor.spec.md`。

### 当前状态

架构重构计划和 spec 已完成，尚未修改生产代码。

### 下一步

等待用户确认 spec 和关键 seam 是否符合预期。确认后从 Phase 0 开始：建立行为基线、固定 API/SSE 协议、补最小回归测试和迁移约束。

### 错误记录

当前暂无执行错误。
