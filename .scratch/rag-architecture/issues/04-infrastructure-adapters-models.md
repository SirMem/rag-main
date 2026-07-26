# 04 — infrastructure 适配层与领域模型迁移(migrate)

**What to build:** PostgreSQL/ORM、Redis 缓存、Milvus 读写、BM25 状态、Rerank HTTP、LLM provider 全部收进 infrastructure 适配层,实现 core/ETL 所需的最小 ports(VectorStore、ParentChunkStore、Reranker 等);建立独立的领域模型包(Document、DocumentChunk、RetrievalResult、RagTrace、用户等值对象),HTTP DTO 与数据库 ORM 模型分离,技术类型不再向上泄漏。

同步处理异步边界:所有阻塞调用(embedding 编码、Milvus 查询、rerank HTTP、同步数据库操作)在适配层统一经线程池封装,事件循环内不再出现阻塞调用。

数据格式全部不变:表结构、Milvus schema、Redis key、BM25 state 文件格式保持原样。旧模块转为兼容 facade 转发到新实现。

**Blocked by:** 03 — Composition root + 统一配置 + lifespan 装配

**Status:** ready-for-agent

- [ ] ports 接口就位,调用方只见抽象;每个 port 至少有一个可用的 fake 实现供测试
- [ ] 领域模型 / HTTP DTO / ORM 模型三者分离,互不 import
- [ ] 异步端点调用链中无阻塞调用(阻塞操作全部在适配层封装)
- [ ] 数据格式与协议零变更,基线回归测试全绿
- [ ] infrastructure 适配层有最小 contract/integration 测试
