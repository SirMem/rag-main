"""SuperMew 新顶层包(迁移中)。

目标结构(见 docs/rag-architecture-refactor.spec.md):
- api:            HTTP adapter(薄路由、DTO、错误映射)
- core:           业务模块(identity/conversation/chat/knowledge_base/rag)与配置
- infrastructure: PostgreSQL/Redis/Milvus/Embedding/Rerank/LLM 适配层
- models:         领域模型与值对象
- etl:            文档摄取管线

迁移期间旧实现位于 backend/,由 composition root 统一装配。
"""
