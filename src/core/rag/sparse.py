"""稀疏检索策略实现。

EmbedderBackedSparseStrategy:自建 BM25(委托 EmbedderPort,统计状态由
embedding 服务持久化,文件格式不变)。该策略依赖进程内共享统计,
存在单 worker 部署约束(由 composition root 在启动时守卫)。

未来的 Milvus 原生 BM25 Function 实现应放在 infrastructure 层,
实现同一 SparseVectorStrategyPort;统计增减对其为空操作(引擎自管)。
"""


class EmbedderBackedSparseStrategy:
    """自建 BM25 稀疏向量策略(默认)。"""

    name = "self_built_bm25"
    requires_single_process = True

    def __init__(self, embedder):
        self._embedder = embedder

    def sparse_for_query(self, text: str) -> dict:
        return self._embedder.get_sparse_embedding(text)

    def sparse_for_documents(self, texts: list[str]) -> list[dict]:
        return self._embedder.get_sparse_embeddings(texts)

    def on_documents_added(self, texts: list[str]) -> None:
        self._embedder.increment_add_documents(texts)

    def on_documents_removed(self, texts: list[str]) -> None:
        self._embedder.increment_remove_documents(texts)
