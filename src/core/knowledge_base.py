"""知识库模块:文档上传/覆盖/删除/列表的业务编排。

解析与入库由 ETL 管线执行;三处存储(向量库/父块/ BM25 统计)的
清理编排集中于此。抛领域错误,由 api 层映射状态码。
"""
import os
from pathlib import Path

from src.models.domain import IngestResult
from src.models.errors import ValidationError

SUPPORTED_SUFFIXES = (".pdf", ".docx", ".doc", ".xlsx", ".xls")


class KnowledgeBaseService:
    def __init__(self, vector_store, parent_store, embedder, pipeline, upload_dir: Path):
        self._vector_store = vector_store
        self._parent_store = parent_store
        self._embedder = embedder
        self._pipeline = pipeline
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
        self._vector_store.init_collection()
        results = self._vector_store.query(output_fields=["filename", "file_type"], limit=10000)

        file_stats: dict[str, dict] = {}
        for item in results:
            filename = item.get("filename", "")
            if filename not in file_stats:
                file_stats[filename] = {
                    "filename": filename,
                    "file_type": item.get("file_type", ""),
                    "chunk_count": 0,
                }
            file_stats[filename]["chunk_count"] += 1
        return list(file_stats.values())

    @staticmethod
    def validate_filename(filename: str) -> None:
        if not filename:
            raise ValidationError("文件名不能为空")
        if not filename.lower().endswith(SUPPORTED_SUFFIXES):
            raise ValidationError("仅支持 PDF、Word 和 Excel 文档")

    def upload(self, filename: str, content: bytes) -> IngestResult:
        """覆盖式上传:清理旧数据(BM25 统计/向量/父块)后解析入库。"""
        self.validate_filename(filename)

        os.makedirs(self.upload_dir, exist_ok=True)
        self._vector_store.init_collection()

        delete_expr = f'filename == "{filename}"'
        try:
            self._remove_bm25_stats_for_filename(filename)
        except Exception:
            pass
        try:
            self._vector_store.delete(delete_expr)
        except Exception:
            pass
        try:
            self._parent_store.delete_by_filename(filename)
        except Exception:
            pass

        file_path = self.upload_dir / filename
        with open(file_path, "wb") as f:
            f.write(content)

        return self._pipeline.ingest_file(str(file_path), filename)

    def delete(self, filename: str) -> int:
        """删除文档的向量与父块数据(保留本地文件),返回删除的向量条数。"""
        self._vector_store.init_collection()

        delete_expr = f'filename == "{filename}"'
        self._remove_bm25_stats_for_filename(filename)
        result = self._vector_store.delete(delete_expr)
        self._parent_store.delete_by_filename(filename)

        return result.get("delete_count", 0) if isinstance(result, dict) else 0
