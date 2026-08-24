"""混合检索：Dense/Sparse 双路召回 → Rerank(可降级)→ Auto-merging。

行为契约(不可变更):候选数 = top_k*3,叶子层过滤,混合检索失败降级为
纯稠密检索,再失败返回空结果与 retrieval_mode="failed" 的 meta。
"""
from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypedDict, cast

from src.core.config import Settings, get_settings
from src.core.ports import (
    EmbedderPort,
    RerankerPort,
    SparseVectorStrategyPort,
    VectorStorePort,
)


class RetrievalDocument(TypedDict, total=False):
    """检索链路中传递的文档块字段。

    字段会在 Milvus 召回、Rerank 和 Auto-merging 阶段逐步补充，
    因此全部声明为可选。L3 叶子块和合并后的 L1/L2 父块可能包含不同字段。
    """

    id: Any
    text: str
    filename: str
    file_type: str
    file_path: str
    page_number: int
    chunk_id: str
    parent_chunk_id: str
    root_chunk_id: str
    chunk_level: int
    chunk_idx: int
    doc_version: int
    score: float
    rrf_rank: int
    rerank_score: Any
    merged_from_children: bool
    merged_child_count: int


# Reranker 和 merger 会追加不同元数据，且 RAG trace 还会扩展它，
# 因此这里保留开放字典，而不是假装它是一个封闭结构。
RetrievalMeta = dict[str, Any]


class RetrievalResult(TypedDict):
    """HybridRetriever 对外返回的稳定结构。"""

    docs: list[RetrievalDocument]
    meta: RetrievalMeta


class MergePort(Protocol):
    """把召回文档合并为更完整父级上下文的能力。"""

    def merge(
        self,
        docs: list[dict[str, Any]],
        top_k: int,
    ) -> tuple[list[dict[str, Any]], RetrievalMeta]: ...


class HybridRetriever:
    """Dense + Sparse 混合检索器。

    检索流程：
    1. 生成 Dense 和 Sparse 查询向量；
    2. 在向量存储中召回 L3 叶子块；
    3. 过滤非 active 文档版本；
    4. 调用 reranker 进行二阶段排序；
    5. 将相关 L3 子块合并为 L2/L1 父级上下文。
    """

    def __init__(
        self,
        embedder: EmbedderPort,
        vector_store: VectorStorePort,
        reranker: RerankerPort,
        merger: MergePort,
        settings_provider: Callable[[], Settings] = get_settings,
        active_versions_provider: Callable[[], Mapping[str, int]] | None = None,
        sparse_strategy: SparseVectorStrategyPort | None = None,
    ) -> None:
        """组装混合检索所需的模型、存储和后处理能力。

        Args:
            embedder: 生成 Dense 查询向量；未配置 sparse_strategy 时，
                也负责生成 Sparse 查询向量。
            vector_store: 执行 Hybrid Search 和 Dense-only fallback。
            reranker: 对初次召回候选执行二阶段精排。
            merger: 根据父子块关系，把叶子块合并为父级上下文。
            settings_provider: 返回检索配置的函数，默认使用全局配置提供器。
            active_versions_provider: 返回 filename 到 active version 映射的函数，
                用于过滤旧版本文档。
            sparse_strategy: 可选的稀疏检索策略，当前实现为自建 BM25。
        """
        self._embedder: EmbedderPort = embedder
        self._vector_store: VectorStorePort = vector_store
        self._reranker: RerankerPort = reranker
        self._merger: MergePort = merger
        self._settings: Callable[[], Settings] = settings_provider
        self._active_versions: Callable[[], Mapping[str, int]] | None = (
            active_versions_provider
        )
        self._sparse_strategy: SparseVectorStrategyPort | None = sparse_strategy

    def _gate_active_versions(
        self,
        docs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """只保留处于 active 版本的分块；无版本信息的旧数据放行(兼容)。"""
        if self._active_versions is None:
            return docs

        active_versions = self._active_versions()
        kept: list[dict[str, Any]] = []
        for doc in docs:
            doc_version = doc.get("doc_version")
            if doc_version is None:
                kept.append(doc)  # 迁移前写入的旧数据
            elif active_versions.get(doc.get("filename")) == doc_version:
                kept.append(doc)
        return kept

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """召回并整理与 query 相关的文档块，失败时按策略降级。"""
        settings = self._settings()
        candidate_k = max(top_k * 3, top_k)
        filter_expr = f"chunk_level == {settings.leaf_retrieve_level}"
        try:
            dense_embedding: list[float] = self._embedder.get_embeddings([query])[0]
            if self._sparse_strategy is not None:
                sparse_embedding = self._sparse_strategy.sparse_for_query(query)
            else:
                sparse_embedding = self._embedder.get_sparse_embedding(query)

            retrieved = self._vector_store.hybrid_retrieve(
                dense_embedding=dense_embedding,
                sparse_embedding=sparse_embedding,
                top_k=candidate_k,
                filter_expr=filter_expr,
            )
            retrieved = self._gate_active_versions(retrieved)
            return self._post_process(query, retrieved, top_k, candidate_k, settings, "hybrid")
        except Exception:
            try:
                dense_embedding = self._embedder.get_embeddings([query])[0]
                retrieved = self._vector_store.dense_retrieve(
                    dense_embedding=dense_embedding,
                    top_k=candidate_k,
                    filter_expr=filter_expr,
                )
                retrieved = self._gate_active_versions(retrieved)
                return self._post_process(
                    query,
                    retrieved,
                    top_k,
                    candidate_k,
                    settings,
                    "dense_fallback",
                )
            except Exception:
                return {
                    "docs": [],
                    "meta": {
                        "rerank_enabled": getattr(self._reranker, "enabled", False),
                        "rerank_applied": False,
                        "rerank_model": settings.rerank_model,
                        "rerank_endpoint": getattr(self._reranker, "endpoint", ""),
                        "rerank_error": "retrieve_failed",
                        "retrieval_mode": "failed",
                        "candidate_k": candidate_k,
                        "leaf_retrieve_level": settings.leaf_retrieve_level,
                        "auto_merge_enabled": settings.auto_merge_enabled,
                        "auto_merge_applied": False,
                        "auto_merge_threshold": settings.auto_merge_threshold,
                        "auto_merge_replaced_chunks": 0,
                        "auto_merge_steps": 0,
                        "candidate_count": 0,
                    },
                }

    def _post_process(
        self,
        query: str,
        retrieved: list[dict[str, Any]],
        top_k: int,
        candidate_k: int,
        settings: Settings,
        mode: str,
    ) -> RetrievalResult:
        """执行 Rerank 和 Auto-merging，并补充检索元数据。"""
        reranked, meta = self._reranker.rerank(
            query=query,
            docs=retrieved,
            top_k=top_k,
        )
        merged_docs, merge_meta = self._merger.merge(reranked, top_k)
        meta["retrieval_mode"] = mode
        meta["candidate_k"] = candidate_k
        meta["leaf_retrieve_level"] = settings.leaf_retrieve_level
        meta.update(merge_meta)
        return {
            "docs": cast(list[RetrievalDocument], merged_docs),
            "meta": meta,
        }
