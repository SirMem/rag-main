"""文档摄取管线:加载 → 三级分块 → 父块入库 → 叶子块向量化写入。

依赖经 ports 注入(EmbedderPort/VectorStorePort/ParentChunkStorePort),
可用 fake 在无 Docker 环境下测试;不依赖 FastAPI 或 HTTP 请求对象。
"""
from src.models.domain import IngestResult
from src.models.errors import DocumentProcessingError


class IngestionPipeline:
    def __init__(self, loader, embedder, vector_store, parent_store,
                 write_batch_size: int = 50, sparse_strategy=None):
        self._loader = loader
        self._embedder = embedder
        self._vector_store = vector_store
        self._parent_store = parent_store
        self._write_batch_size = write_batch_size
        self._sparse_strategy = sparse_strategy

    def parse_chunks(self, file_path: str, filename: str) -> list[dict]:
        """解析阶段:加载文档并做三级分块。"""
        try:
            chunks = self._loader.load_document(file_path, filename)
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(f"文档处理失败: {exc}") from exc

        if not chunks:
            raise DocumentProcessingError("文档处理失败，未能提取内容")
        return chunks

    def partition(self, chunks: list[dict]) -> tuple[list[dict], list[dict]]:
        """分块整理阶段:拆分父级(L1/L2)与叶子(L3)分块。"""
        parent_docs = [doc for doc in chunks if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
        leaf_docs = [doc for doc in chunks if int(doc.get("chunk_level", 0) or 0) == 3]
        if not leaf_docs:
            raise DocumentProcessingError("文档处理失败，未生成可检索叶子分块")
        return parent_docs, leaf_docs

    def index(self, parent_docs: list[dict], leaf_docs: list[dict]) -> None:
        """入库阶段:父块入父级存储,叶子块向量化写入。"""
        self._parent_store.upsert_documents(parent_docs)
        self.write_leaf_documents(leaf_docs)

    def ingest_file(self, file_path: str, filename: str) -> IngestResult:
        """解析并入库单个文档;Leaf-only 存储(L3 入向量库,L1/L2 入父块存储)。"""
        chunks = self.parse_chunks(file_path, filename)
        parent_docs, leaf_docs = self.partition(chunks)
        self.index(parent_docs, leaf_docs)
        return IngestResult(
            filename=filename, parent_count=len(parent_docs), leaf_count=len(leaf_docs)
        )

    def write_leaf_documents(self, documents: list[dict]) -> None:
        """叶子块批量向量化写入(密集+稀疏),并同步 BM25 语料统计。

        统计在每批成功入库后才递增,保证统计始终与向量库实际内容一致:
        若中途某批失败,统计只包含已成功写入的批次,重试时 _cleanup_version_data
        按库内可查到的行对称扣减,即可精确归零,避免统计被重复累计(双计漂移)。
        """
        if not documents:
            return

        self._vector_store.init_collection()

        total = len(documents)
        for i in range(0, total, self._write_batch_size):
            batch = documents[i : i + self._write_batch_size]
            texts = [doc["text"] for doc in batch]
            dense_embeddings = self._embedder.get_embeddings(texts)
            if self._sparse_strategy is not None:
                sparse_embeddings = self._sparse_strategy.sparse_for_documents(texts)
            else:
                sparse_embeddings = self._embedder.get_sparse_embeddings(texts)

            insert_data = [
                {
                    "dense_embedding": dense_emb,
                    "sparse_embedding": sparse_emb,
                    "text": doc["text"],
                    "filename": doc["filename"],
                    "file_type": doc["file_type"],
                    "file_path": doc.get("file_path", ""),
                    "page_number": doc.get("page_number", 0),
                    "chunk_idx": doc.get("chunk_idx", 0),
                    "chunk_id": doc.get("chunk_id", ""),
                    "parent_chunk_id": doc.get("parent_chunk_id", ""),
                    "root_chunk_id": doc.get("root_chunk_id", ""),
                    "chunk_level": doc.get("chunk_level", 0),
                    "doc_version": doc.get("doc_version", 0),
                }
                for doc, dense_emb, sparse_emb in zip(batch, dense_embeddings, sparse_embeddings)
            ]
            self._vector_store.insert(insert_data)

            # 入库成功后,再递增 BM25 语料统计(与 _cleanup_version_data 的对称扣减配合,保证幂等)。
            if self._sparse_strategy is not None:
                self._sparse_strategy.on_documents_added(texts)
            else:
                self._embedder.increment_add_documents(texts)