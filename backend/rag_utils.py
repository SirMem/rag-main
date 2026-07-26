"""兼容 facade:检索/合并/扩展逻辑已迁至 src/core/rag/。"""
from src.core.rag.expansion import QueryExpander  # noqa: F401
from src.core.rag.merge import AutoMerger  # noqa: F401
from src.core.rag.retriever import HybridRetriever  # noqa: F401
