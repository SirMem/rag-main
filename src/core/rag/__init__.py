"""RAG 深模块:对外只暴露 RagEngine 这一个小接口。

内部隐藏:Dense/Sparse 双路召回、Milvus Hybrid Search、RRF 融合、
Rerank 及失败降级、L3→L2→L1 Auto-merging、Step-back/HyDE 查询扩展、
初次召回→相关性评估→二次召回的图编排、RAG trace 构建。
"""
from src.core.rag.engine import RagEngine  # noqa: F401
