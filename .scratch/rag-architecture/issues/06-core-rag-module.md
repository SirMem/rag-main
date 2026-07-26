# 06 — core/rag 深模块与检索管线契约化(migrate)

**What to build:** RAG 检索收敛为一个对外接口很小的深模块:Dense/Sparse 双路召回、Milvus Hybrid Search、RRF 融合、Rerank 及其失败降级、L3→L2→L1 Auto-merging、Step-back/HyDE 查询扩展、初次召回→相关性评估→二次召回的图编排,全部隐藏在模块内。

检索结果与 trace 契约化:定义结构化的检索结果与阶段 trace 类型,trace 随管线阶段自动累积,消灭现有的手工 meta 字段搬运与复制粘贴(扩展检索里两段近乎相同的 meta 合并逻辑必须消失)。调用方(聊天模块、未来的离线评估)只依赖这个小接口,不见 Milvus hit、Rerank HTTP 响应或 ORM 类型。

检索参数与行为保持不变:RRF 参数、候选数、降级路径、合并阈值全部原样。

**Blocked by:** 02 — 请求级 ExecutionContext;04 — infrastructure 适配层与领域模型迁移

**Status:** ready-for-agent

- [ ] 用 fake VectorStore/ParentChunkStore/Reranker 单测:混合召回、Dense 降级、Rerank 降级、Auto-merging、查询扩展、trace 完整性
- [ ] trace 由管线阶段结构化累积,无手工逐字段复制;新增阶段无需改动既有阶段
- [ ] RAG 模块对外只暴露小接口与领域类型
- [ ] 检索行为与 trace 内容和基线逐项对齐(基线回归测试全绿)
