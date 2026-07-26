"""混合检索:Dense/Sparse 双路召回 → Rerank(可降级)→ Auto-merging。

行为契约(不可变更):候选数 = top_k*3,叶子层过滤,混合检索失败降级为
纯稠密检索,再失败返回空结果与 retrieval_mode="failed" 的 meta。
"""
from typing import Any, Dict

from src.core.config import get_settings


class HybridRetriever:
    def __init__(
        self,
        embedder,
        vector_store,
        reranker,
        merger,
        settings_provider=get_settings,
        active_versions_provider=None,
        sparse_strategy=None,
    ):
        self._embedder = embedder
        self._vector_store = vector_store
        self._reranker = reranker
        self._merger = merger
        self._settings = settings_provider
        self._active_versions = active_versions_provider
        self._sparse_strategy = sparse_strategy

    def _gate_active_versions(self, docs):
        """只保留处于 active 版本的分块;无版本信息的旧数据放行(兼容)。"""
        if self._active_versions is None:
            return docs
        active = self._active_versions()
        kept = []
        for doc in docs:
            version = doc.get("doc_version")
            if version is None:
                kept.append(doc)  # 迁移前写入的旧数据
            elif active.get(doc.get("filename")) == version:
                kept.append(doc)
        return kept

    def retrieve(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        s = self._settings()
        candidate_k = max(top_k * 3, top_k)
        filter_expr = f"chunk_level == {s.leaf_retrieve_level}"
        try:
            dense_embedding = self._embedder.get_embeddings([query])[0]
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
            return self._post_process(query, retrieved, top_k, candidate_k, s, "hybrid")
        except Exception:
            try:
                dense_embedding = self._embedder.get_embeddings([query])[0]
                retrieved = self._vector_store.dense_retrieve(
                    dense_embedding=dense_embedding,
                    top_k=candidate_k,
                    filter_expr=filter_expr,
                )
                retrieved = self._gate_active_versions(retrieved)
                return self._post_process(query, retrieved, top_k, candidate_k, s, "dense_fallback")
            except Exception:
                return {
                    "docs": [],
                    "meta": {
                        "rerank_enabled": getattr(self._reranker, "enabled", False),
                        "rerank_applied": False,
                        "rerank_model": s.rerank_model,
                        "rerank_endpoint": getattr(self._reranker, "endpoint", ""),
                        "rerank_error": "retrieve_failed",
                        "retrieval_mode": "failed",
                        "candidate_k": candidate_k,
                        "leaf_retrieve_level": s.leaf_retrieve_level,
                        "auto_merge_enabled": s.auto_merge_enabled,
                        "auto_merge_applied": False,
                        "auto_merge_threshold": s.auto_merge_threshold,
                        "auto_merge_replaced_chunks": 0,
                        "auto_merge_steps": 0,
                        "candidate_count": 0,
                    },
                }

    def _post_process(self, query, retrieved, top_k, candidate_k, settings, mode) -> Dict[str, Any]:
        reranked, meta = self._reranker.rerank(query=query, docs=retrieved, top_k=top_k)
        merged_docs, merge_meta = self._merger.merge(reranked, top_k)
        meta["retrieval_mode"] = mode
        meta["candidate_k"] = candidate_k
        meta["leaf_retrieve_level"] = settings.leaf_retrieve_level
        meta.update(merge_meta)
        return {"docs": merged_docs, "meta": meta}
