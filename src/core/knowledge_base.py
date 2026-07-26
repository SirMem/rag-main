"""知识库模块:文档上传/覆盖/删除/列表的业务编排。

documents 表(经 DocumentRegistry)是文档生命周期的唯一事实源:
摄取按状态机推进 uploaded → parsing → chunking → indexing → active,
任一阶段失败记录 failed(阶段+原因)。抛领域错误,由 api 层映射状态码。
"""
import os
from pathlib import Path

from src.models.document_status import DocumentStatus
from src.models.domain import IngestResult
from src.models.errors import ValidationError

_FILE_TYPES = {
    ".pdf": "PDF",
    ".docx": "Word",
    ".doc": "Word",
    ".xlsx": "Excel",
    ".xls": "Excel",
}
SUPPORTED_SUFFIXES = tuple(_FILE_TYPES.keys())


def file_type_of(filename: str) -> str:
    lower = filename.lower()
    for suffix, file_type in _FILE_TYPES.items():
        if lower.endswith(suffix):
            return file_type
    return ""


class KnowledgeBaseService:
    def __init__(self, vector_store, parent_store, embedder, pipeline, registry, upload_dir: Path):
        self._vector_store = vector_store
        self._parent_store = parent_store
        self._embedder = embedder
        self._pipeline = pipeline
        self._registry = registry
        self.upload_dir = Path(upload_dir)

    def _remove_bm25_stats_for_filename(self, filename: str) -> None:
        """删除该文件对应 chunk 前,先从持久化 BM25 统计中对称扣减。"""
        rows = self._vector_store.query_all(
            filter_expr=f'filename == "{filename}"',
            output_fields=["text"],
        )
        texts = [r.get("text") or "" for r in rows]
        self._embedder.increment_remove_documents(texts)

    def list_documents(self) -> list[dict]:
        """文档列表:直接来自 documents 表(唯一事实源),不再扫描向量库。"""
        return [
            {
                "filename": record["filename"],
                "file_type": record["file_type"],
                "chunk_count": record["leaf_count"],
                "uploaded_at": record["created_at"],
                "status": record["status"],
                "version": record["version"],
                "failed_stage": record["failed_stage"],
                "error_message": record["error_message"],
            }
            for record in self._registry.list_documents()
        ]

    def get_document_status(self, filename: str) -> dict | None:
        return self._registry.get_by_filename(filename)

    @staticmethod
    def validate_filename(filename: str) -> None:
        if not filename:
            raise ValidationError("文件名不能为空")
        if not filename.lower().endswith(SUPPORTED_SUFFIXES):
            raise ValidationError("仅支持 PDF、Word 和 Excel 文档")

    def _cleanup_previous_data(self, filename: str) -> None:
        """清理同名文档旧数据(BM25 统计/向量/父块)。

        迁移期与旧行为一致:清理失败不阻断上传(ticket 12 将纳入状态机)。
        """
        try:
            self._remove_bm25_stats_for_filename(filename)
        except Exception:
            pass
        try:
            self._vector_store.delete(f'filename == "{filename}"')
        except Exception:
            pass
        try:
            self._parent_store.delete_by_filename(filename)
        except Exception:
            pass

    def upload(self, filename: str, content: bytes) -> IngestResult:
        """覆盖式上传:documents 记录先行,摄取按状态机推进。"""
        self.validate_filename(filename)

        os.makedirs(self.upload_dir, exist_ok=True)
        self._vector_store.init_collection()

        record = self._registry.create_or_replace(filename, file_type_of(filename))
        document_id = record["id"]

        stage = "parsing"
        try:
            self._cleanup_previous_data(filename)

            file_path = self.upload_dir / filename
            with open(file_path, "wb") as f:
                f.write(content)

            self._registry.transition(document_id, DocumentStatus.PARSING)
            chunks = self._pipeline.parse_chunks(str(file_path), filename)

            stage = "chunking"
            self._registry.transition(document_id, DocumentStatus.CHUNKING)
            parent_docs, leaf_docs = self._pipeline.partition(chunks)

            stage = "indexing"
            self._registry.transition(document_id, DocumentStatus.INDEXING)
            self._pipeline.index(parent_docs, leaf_docs)

            self._registry.update_counts(document_id, len(parent_docs), len(leaf_docs))
            self._registry.transition(document_id, DocumentStatus.ACTIVE)

            return IngestResult(
                filename=filename, parent_count=len(parent_docs), leaf_count=len(leaf_docs)
            )
        except Exception as exc:
            self._registry.fail(document_id, stage, str(exc))
            raise

    def delete(self, filename: str) -> int:
        """删除文档的向量/父块数据与 documents 记录,返回删除的向量条数。"""
        self._vector_store.init_collection()

        self._remove_bm25_stats_for_filename(filename)
        result = self._vector_store.delete(f'filename == "{filename}"')
        self._parent_store.delete_by_filename(filename)
        self._registry.delete_by_filename(filename)

        return result.get("delete_count", 0) if isinstance(result, dict) else 0
